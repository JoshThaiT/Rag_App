"""Download all Hartzell service letters into service_letters/.

URL list taken from:
https://hartzellprop.com/services/product-support-library/service-documents/service-letters/
(as of 2026-07-06; re-check the page occasionally for new letters)

Usage:
    uv run python download_service_letters.py

Safe to re-run: existing files are skipped. Delete a file to re-download it.
Note: HC-SL-61-294 has no PDF (replaced by Hartzell Manual 170). The entry
listed as HC-SL-30-304 on the page links to HC-SL-61-304.pdf.
"""

import time
import urllib.request
from pathlib import Path

BASE = "https://hartzellprop.com/SERVICE-DOCUMENTS/SL/"

FILES = [
    "SL-Index.pdf",
    "HC-SL-61-377.pdf", "HC-SL-61-376.pdf", "HC-SL-61-375.pdf", "HC-SL-61-374.pdf",
    "HC-SL-61-373.pdf", "HC-SL-61-372.pdf", "HC-SL-61-371.pdf", "HC-SL-61-370.pdf",
    "HC-SL-30-369.pdf", "HC-SL-61-368.pdf", "HC-SL-61-367.pdf", "HC-SL-61-366.pdf",
    "HC-SL-61-364.pdf", "HC-SL-61-362.pdf", "HC-SL-61-361.pdf", "HC-SL-61-360.pdf",
    "HC-SL-61-359.pdf", "HC-SL-61-358.pdf", "HC-SL-61-354.pdf", "HC-SL-61-353.pdf",
    "HC-SL-61-346.pdf", "HC-SL-61-343.pdf", "HC-SL-30-335.pdf", "HC-SL-61-324.pdf",
    "HC-SL-30-308.pdf", "HC-SL-61-304.pdf", "HC-SL-30-295.pdf", "HC-SL-30-279.pdf",
    "HC-SL-61-277.pdf", "HC-SL-61-265.pdf", "HC-SL-30-260.pdf", "HC-SL-30-259.pdf",
    "HC-SL-61-254.pdf", "HC-SL-30-246.pdf", "HC-SL-61-241.pdf", "HC-SL-61-231.pdf",
    "HC-SL-61-225.pdf", "HC-SL-61-187.pdf", "HC-SL-61-171.pdf", "HC-SL-61-165.pdf",
    "HC-SL-61-61Y.pdf", "HC-SL-61-48A.pdf",
]

OUT_DIR = Path(__file__).parent / "service_letters"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    ok, skipped, failed = 0, 0, []
    for name in FILES:
        dest = OUT_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            skipped += 1
            continue
        url = BASE + name
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("response is not a PDF (got HTML error page?)")
            dest.write_bytes(data)
            print(f"  ok    {name}  ({len(data) // 1024} KB)")
            ok += 1
            time.sleep(0.5)  # be polite to their server
        except Exception as exc:
            print(f"  FAIL  {name}: {exc}")
            failed.append(name)

    print(f"\nDownloaded {ok}, skipped {skipped} existing, failed {len(failed)}.")
    if failed:
        print("Failed files (re-run to retry):", ", ".join(failed))


if __name__ == "__main__":
    main()
