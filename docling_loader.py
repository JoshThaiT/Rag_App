"""Docling-vs-PyMuPDF comparison harness for the Hartzell 113B overhaul manual.

STANDALONE PROOF OF CONCEPT. Does NOT modify, import from, or otherwise touch
data_loader.py / ingest.py / pyproject.toml / requirements.txt. It exists so
you can eyeball Docling's output (text + table structure) against the current
PyMuPDF-based loader on a handful of pages before deciding whether to commit
to Docling as a dependency.

--------------------------------------------------------------------------
INSTALL NOTE (read before running)
--------------------------------------------------------------------------
    pip install docling

This pulls in torch, transformers, docling-ibm-models, and OCR deps -- it is
a heavy install (multiple hundred MB of wheels alone).

PYTHON 3.14 CAVEAT: this project's pyproject.toml pins
`requires-python >= 3.14`. As of this writing, torch does not ship 3.14
wheels, so `pip install docling` will likely fail to resolve inside the
project's own venv. If that happens, create a *separate* virtual environment
pinned to Python 3.11 or 3.12 just to run this script, e.g.:

    py -3.12 -m venv .venv-docling
    .venv-docling\\Scripts\\activate
    pip install docling PyMuPDF

FIRST-RUN WEIGHT DOWNLOAD: the first time `DocumentConverter().convert(...)`
(or `build_converter()` below) actually runs, Docling downloads its layout
and table-structure models (~1-2 GB total) from the Hugging Face Hub into
the local HF cache (`~/.cache/huggingface` by default). This is one-time --
subsequent runs are offline and much faster. Expect the very first
invocation to take several minutes even on a fast connection.

Docling is CPU-bound and slow relative to PyMuPDF's plain text extraction.
That is why --pages is a *required* argument below: always slice the PDF
down to a small page range (a handful of pages) rather than running the
whole 400+ page manual through it.

--------------------------------------------------------------------------
EXAMPLE INVOCATIONS
--------------------------------------------------------------------------
    python docling_loader.py --pages 100-103 --compare
    python docling_loader.py --pdf 113B-0000-A.pdf --pages 148 --tables-only
    python docling_loader.py --pages 60-65 --save-md docling_60_65.md

--------------------------------------------------------------------------
WHAT DOCLING WOULD REPLACE VS WHAT STAYS CUSTOM
--------------------------------------------------------------------------
REPLACES (if we adopt it):
  - Manual header/footer stripping (data_loader._HEADER_PATTERNS et al.)
  - Heading / section-boundary detection (currently driven off TOC bookmarks)
  - Boilerplate / TOC / "list of effective pages" detection
  - TABLE STRUCTURE extraction -- this is the headline win. PyMuPDF gives us
    raw page text with tables flattened into text soup; Docling gives
    row/column structure we can render as markdown tables.

STAYS CUSTOM (regex / logic on top of extracted text, regardless of which
extraction backend we use):
  - Propeller model number extraction (e.g. "HC-B3TN-3D")
  - Tooling references (TExx) and consumables (CMxx) extraction
  - WARNING / CAUTION flag detection
  - Figure/table cross-reference parsing
  - Printed page label ("Page 7-21") and per-page revision ("Rev. 52 Apr/23")
    parsing -- NOTE: this only survives if Docling keeps the header/footer
    lines in its output. Docling's own furniture-removal may strip these,
    in which case we would need to re-derive them from the PDF directly.
  - Manual revision number, service-letter parsing
  - Chunk packing (SentenceSplitter usage) and the downstream chunk dict
    schema that ingest.py consumes (section, content_type, page label, etc.)

--------------------------------------------------------------------------
GOTCHAS (encoded here as comments near the relevant code below too)
--------------------------------------------------------------------------
  1. Sliced-PDF page renumbering: Docling numbers pages of whatever document
     you hand it starting at 1, regardless of where that document sits in
     the original manual. We slice with fitz first, so every Docling
     page_no must be translated back to the original PDF page number via
     `page_offset = first - 1; original = page_offset + docling_page_no`.
  2. Physical PDF page number != printed manual page label. "Physical page
     37" might be printed as "Page 3-12" in the document's own header. We
     print both where we can recover the label.
  3. First run downloads ~1-2 GB of model weights (see above).
  4. Python 3.14 may block `pip install docling` via torch wheel
     availability (see above) -- use a separate 3.11/3.12 venv if needed.
  5. Always read page numbers from `item.prov[0].page_no`, never from
     iteration order -- Docling does not guarantee items are yielded in
     strict page order.
  6. Docling's layout model may drop repeating header/footer "furniture"
     lines (where the printed page label and per-page revision live). If
     the page label doesn't show up in the printed text below, that's why.
  7. There is no stable "convert just these pages" API in Docling, so we
     physically slice the PDF with fitz into a temp file first and convert
     that.
  8. This script is intentionally decoupled from data_loader.py: the
     --compare path uses raw `fitz` only, never llama_index/ollama/qdrant,
     so you can run it without a running Ollama/Qdrant stack.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

# fitz (PyMuPDF) is used for (a) slicing the PDF into a page-range temp file,
# which is required regardless of --compare, and (b) the optional --compare
# side-by-side text dump. Guarded because a docling-only venv may not have
# PyMuPDF installed if the user only followed `pip install docling`.
try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - environment-dependent
    fitz = None  # type: ignore[assignment]

DEFAULT_PDF = Path(__file__).parent / "113B-0000-A.pdf"

# Matches the manual's printed page label in extracted text, e.g. "Page 7-21".
# Used purely for reporting -- see gotcha (6) above about whether Docling
# keeps this text at all.
_PAGE_LABEL_RE = re.compile(r"^Page\s+([\w.-]+)", re.MULTILINE)


def build_converter(do_ocr: bool):
    """Construct a Docling DocumentConverter configured for table extraction.

    Heavy docling imports are deferred to this function (rather than done at
    module import time) so that argument parsing / --help work even if
    docling isn't installed, and so the friendly error message in main()
    has a single choke point to catch the ImportError.
    """
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = do_ocr
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.do_cell_matching = True

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def slice_pdf(src: Path, first: int, last: int) -> Path:
    """Extract pages [first, last] (1-based, inclusive) from `src` into a
    new temporary PDF and return its path.

    Docling has no "convert only these pages" API, so we physically slice
    the manual down to the requested range first (gotcha 7). The caller is
    responsible for deleting the returned temp file (e.g. in a `finally`
    block) since NamedTemporaryFile is created with delete=False -- on
    Windows an open file handle can't be reopened by another process while
    held open, so we close it before Docling/fitz touch it again.

    CRITICAL (gotcha 1): pages in the returned document are renumbered
    starting at 1. To map a page number Docling reports back to the
    original manual's physical page number:

        page_offset = first - 1
        original_page = page_offset + docling_page_no
    """
    if fitz is None:
        raise RuntimeError(
            "PyMuPDF (fitz) is required to slice the PDF but is not installed. "
            "pip install PyMuPDF"
        )

    src_doc = fitz.open(src)
    try:
        sliced_doc = fitz.open()  # new empty PDF
        sliced_doc.insert_pdf(src_doc, from_page=first - 1, to_page=last - 1)

        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        sliced_doc.save(tmp_path)
        sliced_doc.close()
        return tmp_path
    finally:
        src_doc.close()


def _parse_page_range(raw: str, parser: argparse.ArgumentParser) -> tuple[int, int]:
    """Parse '--pages' values like '100-103' or '100' into a 1-based
    inclusive (first, last) tuple, validating first <= last and first >= 1.
    """
    raw = raw.strip()
    if "-" in raw:
        parts = raw.split("-", 1)
        try:
            first, last = int(parts[0]), int(parts[1])
        except ValueError:
            parser.error(f"--pages: could not parse page range {raw!r} (expected e.g. '100-103')")
            raise  # unreachable, parser.error exits, but keeps type-checkers happy
    else:
        try:
            first = last = int(raw)
        except ValueError:
            parser.error(f"--pages: could not parse page number {raw!r} (expected e.g. '148' or '100-103')")
            raise

    if first < 1:
        parser.error(f"--pages: first page must be >= 1, got {first}")
    if first > last:
        parser.error(f"--pages: first page ({first}) must be <= last page ({last})")

    return first, last


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Docling vs PyMuPDF extraction on a page range of the "
            "Hartzell 113B propeller overhaul manual."
        )
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF,
        help=f"Path to the source PDF (default: {DEFAULT_PDF})",
    )
    parser.add_argument(
        "--pages",
        type=str,
        required=True,
        help="Page range to parse, 1-based inclusive, e.g. '100-103' or '148'. "
        "Required -- Docling is CPU-bound and slow, so always scope this down.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable Docling's OCR pass (faster; fine for a text-layer PDF like this manual).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also print the current PyMuPDF (raw fitz, not data_loader.py) text for each page, "
        "side by side with the Docling output.",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Skip printing Docling's extracted text/headings; print only detected tables.",
    )
    parser.add_argument(
        "--save-md",
        type=Path,
        default=None,
        help="Optional path to also dump Docling's full markdown export of the sliced page range.",
    )

    args = parser.parse_args(argv)
    args.first, args.last = _parse_page_range(args.pages, parser)
    return args


def convert_range(
    pdf_path: Path,
    first: int,
    last: int,
    do_ocr: bool,
    save_md_path: Optional[Path] = None,
) -> dict[int, dict[str, list]]:
    """Slice `pdf_path` to [first, last], run it through Docling, and return
    a per-original-page-number breakdown of extracted text/labels/tables.

    Returns:
        {
            original_page_number: {
                "texts": [str, ...],     # extracted text items, in doc order
                "labels": [str, ...],    # docling item labels (parallel to texts)
                "tables": [str, ...],    # each table rendered as markdown
            },
            ...
        }
    """
    sliced_path = slice_pdf(pdf_path, first, last)
    page_offset = first - 1  # gotcha 1: translate sliced-doc page_no -> original

    try:
        converter = build_converter(do_ocr=do_ocr)
        result = converter.convert(sliced_path)
        doc = result.document

        if save_md_path is not None:
            save_md_path.write_text(doc.export_to_markdown(), encoding="utf-8")

        pages: dict[int, dict[str, list]] = {}

        def _page_bucket(original_page: int) -> dict[str, list]:
            return pages.setdefault(original_page, {"texts": [], "labels": [], "tables": []})

        # --- Text / headings -------------------------------------------------
        # Iterate doc.texts (covers section_header/text/list_item/title/caption
        # style items). Defensive: skip items with no/empty provenance rather
        # than crashing, and always read the page number from prov, never from
        # iteration order (gotcha 5).
        try:
            text_items = list(doc.texts)
        except AttributeError:
            text_items = []

        for item in text_items:
            try:
                prov = getattr(item, "prov", None)
                if not prov:
                    continue
                docling_page_no = prov[0].page_no
                original_page = page_offset + docling_page_no
                text = getattr(item, "text", "") or ""
                label = str(getattr(item, "label", "text"))
                bucket = _page_bucket(original_page)
                bucket["texts"].append(text)
                bucket["labels"].append(label)
            except (AttributeError, IndexError, TypeError):
                # Defensive: don't let one malformed item kill the whole run.
                continue

        # --- Tables ------------------------------------------------------------
        try:
            table_items = list(doc.tables)
        except AttributeError:
            table_items = []

        for table in table_items:
            try:
                prov = getattr(table, "prov", None)
                if not prov:
                    continue
                docling_page_no = prov[0].page_no
                original_page = page_offset + docling_page_no
                md = table.export_to_markdown(doc)
                _page_bucket(original_page)["tables"].append(md)
            except (AttributeError, IndexError, TypeError):
                continue

        # Fallback: if nothing was captured per-element (e.g. doc.texts/tables
        # shape changed between docling versions), fall back to dumping the
        # whole sliced range's markdown under a synthetic "unknown page" key
        # so the caller still sees *something* rather than an empty report.
        if not pages:
            try:
                whole_md = doc.export_to_markdown()
            except AttributeError:
                whole_md = "(Docling produced no text/tables and export_to_markdown() failed)"
            pages[first] = {"texts": [whole_md], "labels": ["fallback_whole_doc"], "tables": []}

        return pages
    finally:
        # Clean up the temp sliced PDF regardless of success/failure.
        try:
            sliced_path.unlink(missing_ok=True)
        except OSError:
            pass


def _fitz_page_text(pdf_path: Path, original_page: int) -> str:
    """Raw fitz text extraction for a single 1-based original page number.
    Intentionally standalone -- does not import data_loader.py (gotcha 8),
    so this reflects plain PyMuPDF output, not the current header/footer-
    stripped, section-tagged pipeline.
    """
    if fitz is None:
        return "(fitz not installed -- cannot show --compare output)"
    doc = fitz.open(pdf_path)
    try:
        page = doc[original_page - 1]
        return page.get_text()
    finally:
        doc.close()


def print_report(
    pages: dict[int, dict[str, list]],
    pdf_path: Path,
    compare: bool,
    tables_only: bool,
) -> None:
    """Print the per-page comparison report in ascending page order."""
    for original_page in sorted(pages):
        bucket = pages[original_page]
        combined_text = "\n".join(bucket["texts"])
        label_match = _PAGE_LABEL_RE.search(combined_text)
        printed_label = label_match.group(1) if label_match else "(not found in Docling text -- see gotcha 6)"

        print(f"\n===== PDF page {original_page} (Docling) ===== [printed label: {printed_label}]")

        if compare:
            print(f"----- PDF page {original_page} (PyMuPDF) -----")
            print(_fitz_page_text(pdf_path, original_page))
            print(f"----- end PyMuPDF page {original_page} -----")

        if not tables_only:
            if combined_text.strip():
                for label, text in zip(bucket["labels"], bucket["texts"]):
                    print(f"[{label}] {text}")
            else:
                print("(no text extracted)")

        if bucket["tables"]:
            for i, table_md in enumerate(bucket["tables"], start=1):
                print(f"--- Table {i} (page {original_page}) ---")
                print(table_md)
        else:
            print("(no tables detected)")


def main() -> None:
    args = parse_args()

    if not args.pdf.exists():
        print(f"ERROR: PDF not found at {args.pdf}", file=sys.stderr)
        sys.exit(1)

    try:
        pages = convert_range(
            pdf_path=args.pdf,
            first=args.first,
            last=args.last,
            do_ocr=not args.no_ocr,
            save_md_path=args.save_md,
        )
    except ImportError as exc:
        print(
            "ERROR: could not import docling. Make sure it's installed "
            "(`pip install docling`) in the active environment -- see the "
            "INSTALL NOTE at the top of docling_loader.py for the Python "
            f"3.14 caveat and weight-download note.\n\nOriginal error: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - top-level friendly error for a PoC script
        print(f"ERROR: Docling conversion failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print_report(pages, args.pdf, compare=args.compare, tables_only=args.tables_only)

    if args.save_md:
        print(f"\n(Full sliced-range markdown also saved to {args.save_md})")


if __name__ == "__main__":
    main()
