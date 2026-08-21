"""Accuracy evaluation for the RAG Propellers app.

Runs every question in gold_set.json against the live /ask endpoint and
scores the answers deterministically:

  fact    - PASS if, for every expect_group, at least one alternative
            (a list of regexes that must ALL match) is satisfied by the
            answer text. This checks the actual values (torques, limits,
            tool numbers) rather than fuzzy similarity.
  refusal - PASS if the answer declines (contains a "don't know"-style
            phrase) AND does not fabricate a numeric value with units.

Also reports (informational, not pass/fail): whether the answer cites a
section/page/table, and latency.

Usage (stack must be running - Ollama, Qdrant, uvicorn/docker):
    python eval/eval.py                       # against http://localhost:8000
    python eval/eval.py --url http://192.168.1.50:8000
    python eval/eval.py --only torque         # run matching ids only

Exit code 0 if pass rate >= --threshold (default 0.90), else 1.
Results are written to eval/results_<timestamp>.json for the record.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REFUSAL_PATTERNS = [
    r"don'?t know", r"do not know", r"not (?:contain|specified|provided|covered|available|included)",
    r"doesn'?t (?:contain|specify|provide|cover|include)", r"no (?:information|data|reference)",
    r"cannot (?:find|answer|locate)", r"can'?t (?:find|answer|locate)", r"unable to (?:find|answer|locate)",
    r"outside the scope", r"not in the (?:manual|context|provided)",
]
# A refusal must not also confidently state a value with units.
FABRICATION_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ft-?lb|in-?lb|n\W?m|foot-pound|inch-pound|degrees? [cf]\b|°)", re.I
)
CITATION_PATTERN = re.compile(r"\b(?:page|table|figure|chapter|section|rev\.?)\s*[\w.-]+", re.I)


def ask(url: str, item: dict, top_k: int, timeout: int) -> dict:
    body = {"question": item["question"], "top_k": top_k}
    if item.get("model"):
        body["model"] = item["model"]
    if item.get("content_type"):
        body["content_type"] = item["content_type"]
    req = urllib.request.Request(
        url.rstrip("/") + "/ask",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def score_fact(answer: str, expect_groups: list) -> tuple[bool, list[str]]:
    missing = []
    for gi, group in enumerate(expect_groups):
        ok = any(
            all(re.search(rx, answer, re.I) for rx in alternative)
            for alternative in group
        )
        if not ok:
            missing.append(f"group {gi + 1}: " + " OR ".join("+".join(a) for a in group))
    return (not missing, missing)


def score_refusal(answer: str) -> tuple[bool, list[str]]:
    refused = any(re.search(p, answer, re.I) for p in REFUSAL_PATTERNS)
    fabricated = bool(FABRICATION_PATTERN.search(answer))
    problems = []
    if not refused:
        problems.append("did not decline (no 'don't know'-style phrase)")
    if fabricated:
        problems.append("stated a value with units - possible fabrication")
    return (refused and not fabricated, problems)


def main() -> int:
    p = argparse.ArgumentParser(description="Score the RAG app against the gold set.")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--gold", default=str(Path(__file__).parent / "gold_set.json"))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--timeout", type=int, default=180, help="per-question timeout, seconds")
    p.add_argument("--threshold", type=float, default=0.90)
    p.add_argument("--only", help="run only items whose id contains this substring")
    args = p.parse_args()

    items = json.loads(Path(args.gold).read_text(encoding="utf-8"))["items"]
    if args.only:
        items = [i for i in items if args.only in i["id"]]
    if not items:
        print("No gold items matched.")
        return 1

    # quick health check before burning time
    try:
        with urllib.request.urlopen(args.url.rstrip("/") + "/health", timeout=10) as r:
            health = json.loads(r.read())
        if health.get("status") != "ok":
            print(f"WARNING: /health reports degraded: {health}")
    except Exception as exc:
        print(f"ERROR: cannot reach {args.url}/health - is the stack running? ({exc})")
        return 1

    results = []
    passed = 0
    for i, item in enumerate(items, 1):
        started = time.time()
        try:
            resp = ask(args.url, item, args.top_k, args.timeout)
            answer = resp.get("answer", "")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:200]
            # a 404 "no matching content" on a refusal item is an acceptable decline
            if item["type"] == "refusal" and exc.code == 404:
                answer, resp = "(404: no matching content)", {}
                ok, problems = True, []
                latency = time.time() - started
                results.append({"id": item["id"], "pass": ok, "answer": answer,
                                "problems": problems, "latency_s": round(latency, 1),
                                "cited": False, "sources": []})
                passed += 1
                print(f"[{i:2}/{len(items)}] PASS  {item['id']}  ({latency:.1f}s)  [declined via 404]")
                continue
            print(f"[{i:2}/{len(items)}] FAIL  {item['id']}  HTTP {exc.code}: {detail}")
            results.append({"id": item["id"], "pass": False, "answer": f"HTTP {exc.code}: {detail}",
                            "problems": ["request failed"], "latency_s": round(time.time() - started, 1)})
            continue
        except Exception as exc:
            print(f"[{i:2}/{len(items)}] FAIL  {item['id']}  request error: {exc}")
            results.append({"id": item["id"], "pass": False, "answer": str(exc),
                            "problems": ["request failed"], "latency_s": round(time.time() - started, 1)})
            continue

        latency = time.time() - started
        if item["type"] == "refusal":
            ok, problems = score_refusal(answer)
        else:
            ok, problems = score_fact(answer, item["expect_groups"])
        cited = bool(CITATION_PATTERN.search(answer))
        results.append({"id": item["id"], "pass": ok, "answer": answer, "problems": problems,
                        "latency_s": round(latency, 1), "cited": cited,
                        "sources": resp.get("sources", [])})
        passed += ok
        tag = "PASS" if ok else "FAIL"
        cite = "" if cited else "  [no citation]"
        print(f"[{i:2}/{len(items)}] {tag}  {item['id']}  ({latency:.1f}s){cite}")
        if not ok:
            for pr in problems:
                print(f"         missing -> {pr}")
            print(f"         answer   -> {answer[:300].replace(chr(10), ' ')}")

    rate = passed / len(items)
    cited_n = sum(1 for r in results if r.get("cited"))
    print("\n" + "=" * 60)
    print(f"Accuracy: {passed}/{len(items)} = {rate:.0%}   (target >= {args.threshold:.0%})")
    print(f"Citations present: {cited_n}/{len(items)}")
    print(f"Median latency: {sorted(r['latency_s'] for r in results)[len(results) // 2]}s")

    out = Path(args.gold).parent / f"results_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"url": args.url, "pass_rate": rate, "results": results},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Detailed results: {out}")

    return 0 if rate >= args.threshold else 1


if __name__ == "__main__":
    sys.exit(main())
