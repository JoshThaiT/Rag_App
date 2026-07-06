"""Section-aware PDF loader/chunker for the Hartzell 113B overhaul manual.

Designed for RAG over maintenance manuals:
- PyMuPDF extraction with per-page header/footer stripping
- Section tagging from the PDF's TOC bookmarks (CHECK, ASSEMBLY, ...)
- Skips boilerplate pages (TOC, lists of figures, revision records)
- Paragraph-packing chunker that keeps tables/step blocks intact
- Chunk metadata: section, content type, printed page label, page revisions,
  applicable propeller models, figure/table references, warning flag
- Chunk text is prefixed with a context header so both the embedding
  and the LLM know where the instruction comes from
"""

import os
import re
from bisect import bisect_right

import fitz  # PyMuPDF
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import ollama

load_dotenv()

# Use Ollama for embeddings.
# NOTE: 'nomic-embed-text-v2-moe' currently crashes the Ollama runner
# (see ollama/ollama#13426). 'nomic-embed-text' (v1.5) is the same 768 dims
# and is stable. Pull it first: `ollama pull nomic-embed-text`
OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
client = ollama.Client(host=OLLAMA_URL)
EMBED_MODEL = os.getenv('EMBED_MODEL', 'nomic-embed-text')
EMBED_DIM = int(os.getenv('EMBED_DIM', '768'))

# Smaller chunks than before: technician queries are specific ("torque for
# hub bolts"), and tighter chunks embed more distinctly.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
_sentence_splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

# TOC sections that contain no maintenance content worth indexing.
SKIP_SECTIONS = {
    'MAIN MENU',
    'COVER',
    'REVISION HIGHLIGHTS',
    'RECORD OF REVISIONS',
    'RECORD OF TEMPORARY REVISIONS',
    'LIST OF EFFECTIVE PAGES',
    'TABLE OF CONTENTS',
}

# Section -> content type. Lets the retriever filter/downweight parts-list
# chunks (62% of the corpus) unless the question is about part numbers.
_PROCEDURE_SECTIONS = {
    'TESTING AND FAULT ISOLATION',
    'AUTOMATIC TEST REQUIREMENTS',
    'DISASSEMBLY',
    'CLEANING',
    'CHECK',
    'REPAIR',
    'ASSEMBLY',
}


def _content_type(section: str) -> str:
    if section == 'ILLUSTRATED PARTS LIST':
        return 'parts_list'
    if section == 'FITS AND CLEARANCES':
        return 'table'
    if section in _PROCEDURE_SECTIONS:
        return 'procedure'
    return 'description'


# Repeating header/footer lines on every page of the 113B manual.
_HEADER_PATTERNS = [
    re.compile(r'^Page\s+[\w.-]+\s*$'),                    # "Page 7-21"
    re.compile(r'^Rev\.\s*\d+\s+\w{3}/\d{2}\s*$'),         # "Rev. 52 Apr/23"
    re.compile(r'^HARTZELL PROPELLER OVERHAUL MANUAL\s*$'),
    re.compile(r'^113B\s*$'),
    re.compile(r'^[A-Z][A-Z ,/&-]*\s+61-10-13\s*$'),       # "ASSEMBLY  61-10-13"
    re.compile(r'^\s*$'),
]

_PAGE_LABEL_RE = re.compile(r'^Page\s+([\w.-]+)\s*$')
_PAGE_REV_RE = re.compile(r'^Rev\.\s*(\d+\s+\w{3}/\d{2})\s*$')
_DOT_LEADER_RE = re.compile(r'\.{5,}')

# Propeller model designations: concrete ("HC-C2YF-1B(L)") and generic
# placeholder forms ("( )HC-( )2Y( )-1( )").
_MODEL_RE = re.compile(
    r'\(\s?\)HC-[A-Z0-9(),\s]*?Y[A-Z0-9()\s]*?-\(?[0-9](?:,\s?[0-9])*\)?[A-Z]*'
    r'|HC-[A-Z][0-9][A-Z]{1,2}[0-9]?-[0-9][A-Z]*(?:\([A-Z,]+\))?'
)
_REF_RE = re.compile(r'(?:Figure|Table)\s+\d+[A-Z]?-\d+(?:\.\d+)?')
# Special tooling ("clamping tool TE24") and consumable materials ("grease CM12").
# Convention documented in SPECIAL TOOLS, FIXTURES, AND EQUIPMENT (page 9-3);
# tool details are in Hartzell Tool and Equipment Manual 165A.
_TOOL_RE = re.compile(r'\bTE\d+[A-Z]?\b')
_CONSUMABLE_RE = re.compile(r'\bCM\d+[A-Z]?\b')
_WARN_RE = re.compile(r'\b(?:WARNING|CAUTION)\b')
_MANUAL_REV_RE = re.compile(r'Revision\s+(\d+)')


def _build_section_map(doc) -> list[tuple[int, str]]:
    """[(start_page_0idx, title), ...] from top-level TOC bookmarks, sorted."""
    entries = []
    for level, title, page in doc.get_toc():
        if level == 1 and page > 0:
            entries.append((page - 1, title.strip().upper()))
    entries.sort()
    return entries


def _section_for_page(section_map, page_idx: int) -> str:
    starts = [s for s, _ in section_map]
    i = bisect_right(starts, page_idx) - 1
    return section_map[i][1] if i >= 0 else 'FRONT MATTER'


def _clean_page(raw: str) -> tuple[str, str | None, str | None]:
    """Strip repeating headers/footers.

    Returns (cleaned_text, printed_page_label, page_revision).
    """
    label = None
    rev = None
    kept = []
    for line in raw.split('\n'):
        stripped = line.strip()
        m = _PAGE_LABEL_RE.match(stripped)
        if m:
            label = label or m.group(1)
            continue
        m = _PAGE_REV_RE.match(stripped)
        if m:
            rev = rev or m.group(1)
            continue
        if any(p.match(stripped) for p in _HEADER_PATTERNS):
            continue
        kept.append(line.rstrip())
    # collapse runs of blank lines
    text = re.sub(r'\n{3,}', '\n\n', '\n'.join(kept)).strip()
    return text, label, rev


def _is_boilerplate_page(text: str) -> bool:
    """TOC / list-of-figures pages (dot leaders) or near-empty figure pages."""
    if len(text) < 40:
        return True
    leader_lines = sum(1 for ln in text.split('\n') if _DOT_LEADER_RE.search(ln))
    return leader_lines >= 4


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]


def _token_len(text: str) -> int:
    # cheap proxy; SentenceSplitter handles the precise budget for oversized paragraphs
    return max(1, len(text) // 4)


def _pack_paragraphs(paragraphs: list[tuple[str, str]]) -> list[tuple[str, list[str]]]:
    """Pack (paragraph, page_label) into chunks <= CHUNK_SIZE tokens without
    breaking paragraphs (keeps tables and step blocks intact). A paragraph
    that alone exceeds the budget is sentence-split.

    Returns [(chunk_text, [page_labels in order]), ...]
    """
    chunks = []
    buf: list[str] = []
    buf_pages: list[str] = []
    buf_tokens = 0

    def flush():
        nonlocal buf, buf_pages, buf_tokens
        if buf:
            pages = list(dict.fromkeys(buf_pages))  # ordered unique
            chunks.append(('\n\n'.join(buf), pages))
        buf, buf_pages, buf_tokens = [], [], 0

    for para, page in paragraphs:
        n = _token_len(para)
        if n > CHUNK_SIZE:  # oversized paragraph: sentence-split it on its own
            flush()
            for piece in _sentence_splitter.split_text(para):
                chunks.append((piece, [page]))
            continue
        if buf_tokens + n > CHUNK_SIZE:
            flush()
        buf.append(para)
        buf_pages.append(page)
        buf_tokens += n
    flush()
    return chunks


def _extract_models(text: str) -> list[str]:
    return sorted({re.sub(r'\s+', '', m) for m in _MODEL_RE.findall(text)})


def load_and_chunk_pdf(path: str) -> list[dict]:
    """Chunk a manual into metadata-carrying dicts:

    {
        'text':            chunk with '[SECTION | Page X-Y]' context header
                           (embed & prompt with this),
        'section':         e.g. 'ASSEMBLY',
        'content_type':    'procedure' | 'parts_list' | 'table' | 'description',
        'page_label':      printed manual page(s), e.g. '7-21' or '7-21 to 7-23',
        'pdf_pages':       (first, last) 1-based PDF page numbers,
        'page_revisions':  distinct page revisions, e.g. ['52 Apr/23'],
        'models':          propeller models referenced, e.g. ['HC-C2YF-1B(L)'],
        'refs':            figure/table references, e.g. ['Figure 7-12.1'],
        'tools':           special tooling references, e.g. ['TE24'],
        'consumables':     consumable materials, e.g. ['CM12'],
        'has_warning':     True if the chunk contains WARNING/CAUTION text,
        'manual_revision': manual-level revision from the cover, e.g. '55',
    }
    """
    doc = fitz.open(path)
    section_map = _build_section_map(doc)

    # Manual-level revision from the cover pages.
    manual_revision = None
    for i in range(min(5, len(doc))):
        m = _MANUAL_REV_RE.search(doc[i].get_text())
        if m:
            manual_revision = m.group(1)
            break

    # section -> list of (paragraph, page_label, pdf_page)
    per_section: dict[str, list[tuple[str, str, int]]] = {}
    label_to_pdf: dict[str, int] = {}
    label_to_rev: dict[str, str | None] = {}
    for page_idx in range(len(doc)):
        section = _section_for_page(section_map, page_idx)
        if section in SKIP_SECTIONS:
            continue
        cleaned, label, rev = _clean_page(doc[page_idx].get_text())
        if _is_boilerplate_page(cleaned):
            continue
        label = label or str(page_idx + 1)
        label_to_pdf.setdefault(label, page_idx + 1)
        label_to_rev.setdefault(label, rev)
        for para in _split_paragraphs(cleaned):
            per_section.setdefault(section, []).append((para, label, page_idx + 1))

    chunks: list[dict] = []
    for section, paras in per_section.items():
        packed = _pack_paragraphs([(p, lbl) for p, lbl, _ in paras])
        for text, pages in packed:
            page_start, page_end = pages[0], pages[-1]
            page_label = page_start if page_start == page_end else f'{page_start} to {page_end}'
            revisions = sorted({label_to_rev[p] for p in pages if label_to_rev.get(p)})
            chunks.append({
                'text': f'[{section} | Page {page_label}]\n{text}',
                'section': section,
                'content_type': _content_type(section),
                'page_label': page_label,
                'pdf_pages': (label_to_pdf[page_start], label_to_pdf[page_end]),
                'page_revisions': revisions,
                'models': _extract_models(text),
                'refs': sorted(set(_REF_RE.findall(text))),
                'tools': sorted(set(_TOOL_RE.findall(text))),
                'consumables': sorted(set(_CONSUMABLE_RE.findall(text))),
                'has_warning': bool(_WARN_RE.search(text)),
                'manual_revision': manual_revision,
                'doc_type': 'manual',
            })
    return chunks


# ---------------------------------------------------------------------------
# Service letters (HC-SL-*.pdf)
#
# Different layout from the manual: repeating title header on every page,
# optional transmittal sheet(s), 'Page N of M' footers, a standard all-caps
# "DO NOT USE OBSOLETE..." boilerplate block, and numbered sections
# ('1. Planning Information'). Revisions are read from the
# 'Revision N, dated ...' footer lines (cover sheets sometimes typo
# 'Revison', which is tolerated).
# ---------------------------------------------------------------------------

_SL_NUM_RE = re.compile(r'HC-SL-\d+-\w+')
_SL_PAGE_RE = re.compile(r'^Page\s+(\d+)\s+of\s+\d+\s*$')
_SL_DATE_RE = re.compile(r'^\w{3,9}\.?\s+\d{1,2}(?:[,/]\s?|\s)\d{2,4}\s*$')
_SL_REV_RE = re.compile(r'^Revisi?on\s+(\w+),\s+dated\s+(.+?)\s*$')
_SL_COMPANY_RE = re.compile(r'^HARTZELL PROPELLER (?:INC\.|LLC)\s*$')
_SL_OBSOLETE_RE = re.compile(r'DO NOT USE OBSOLETE')
_SL_HEADING_RE = re.compile(r'^(\d+)\.\s+([A-Za-z][^\n]{2,60})')


def _sl_clean_page(raw: str, title_lines: set[str]) -> tuple[str, str | None]:
    """Strip repeating SL headers/footers and the standard obsolete-info
    boilerplate block. Returns (cleaned_text, printed_page_number)."""
    label = None
    kept = []
    dropping_caps = False
    for line in raw.split('\n'):
        s = line.strip()
        m = _SL_PAGE_RE.match(s)
        if m:
            label = label or m.group(1)
            continue
        if dropping_caps:
            letters = [c for c in s if c.isalpha()]
            if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8:
                continue
            dropping_caps = False
        if _SL_OBSOLETE_RE.search(s):
            dropping_caps = True
            if kept and re.match(r'^(WARNING|CAUTION):?\s*$', kept[-1].strip()):
                kept.pop()
            continue
        if (_SL_COMPANY_RE.match(s) or s in ('SERVICE LETTER', 'TRANSMITTAL SHEET', 'TRANSMITTAL PAGE')
                or _SL_NUM_RE.fullmatch(s.rstrip()) or _SL_DATE_RE.match(s)
                or _SL_REV_RE.match(s) or s.lower() in title_lines or not s):
            continue
        kept.append(line.rstrip())
    text = re.sub(r'\n{3,}', '\n\n', '\n'.join(kept)).strip()
    return text, label


def _sl_meta_and_pages(path: str):
    from pathlib import Path as _Path
    doc = fitz.open(path)
    sl_number = _Path(path).stem

    p0_lines = [l.strip() for l in doc[0].get_text().split('\n')]
    # title = lines after the header block (SERVICE LETTER + SL number),
    # until a date / page / transmits / numbered-heading line
    title_parts: list[str] = []
    started = False
    for l in p0_lines:
        if not started:
            if l == 'SERVICE LETTER':
                started = True
            continue
        if l in ('TRANSMITTAL SHEET', 'TRANSMITTAL PAGE') or _SL_NUM_RE.fullmatch(l.rstrip()):
            continue
        if (_SL_DATE_RE.match(l) or l.startswith('This page transmits')
                or _SL_PAGE_RE.match(l) or re.match(r'^\d+\.', l) or len(title_parts) >= 5):
            break
        if l:
            title_parts.append(l)
    title = ' '.join(title_parts).strip()
    title_lines = {l.lower() for l in title_parts}

    sl_revision, sl_date = None, None
    for i in range(min(6, len(doc))):
        for line in doc[i].get_text().split('\n'):
            m = _SL_REV_RE.match(line.strip())
            if m:
                sl_revision, sl_date = m.group(1), m.group(2)
    if sl_date is None:
        for l in p0_lines:
            if _SL_DATE_RE.match(l):
                sl_date = l
                break

    pages = []
    for i in range(len(doc)):
        raw = doc[i].get_text()
        if 'TRANSMITTAL SHEET' in raw or 'TRANSMITTAL PAGE' in raw or 'This page transmits a revision' in raw:
            continue
        text, label = _sl_clean_page(raw, title_lines)
        if len(text) < 40:
            continue
        pages.append((label or str(i + 1), text))
    return sl_number, title, sl_revision, sl_date, pages


def load_and_chunk_service_letter(path: str) -> list[dict]:
    """Chunk a Hartzell service letter into the same dict shape as
    load_and_chunk_pdf, plus: doc_type='service_letter', sl_number,
    sl_title, sl_revision, sl_date."""
    from itertools import groupby

    sl_number, title, sl_revision, sl_date, pages = _sl_meta_and_pages(path)

    # walk paragraphs, tracking the numbered section headings
    items: list[tuple[str, str, str]] = []  # (section, paragraph, page_label)
    section = 'GENERAL'
    for label, text in pages:
        for para in _split_paragraphs(text):
            m = _SL_HEADING_RE.match(para)
            if m:
                section = m.group(2).strip().upper()
            items.append((section, para, label))

    rev_part = f' Rev {sl_revision}' if sl_revision else ''
    chunks: list[dict] = []
    for section, group in groupby(items, key=lambda x: x[0]):
        group = list(group)
        packed = _pack_paragraphs([(p, lbl) for _, p, lbl in group])
        for text, pgs in packed:
            page_start, page_end = pgs[0], pgs[-1]
            page_label = page_start if page_start == page_end else f'{page_start} to {page_end}'
            chunks.append({
                'text': f'[{sl_number}{rev_part}: {title[:80]} | Page {page_label}]\n{text}',
                'section': section,
                'content_type': 'service_letter',
                'page_label': page_label,
                'pdf_pages': (int(page_start), int(page_end)),
                'page_revisions': [f'{sl_revision} {sl_date}'.strip()] if (sl_revision or sl_date) else [],
                'models': _extract_models(text),
                'refs': sorted(set(_REF_RE.findall(text))),
                'tools': sorted(set(_TOOL_RE.findall(text))),
                'consumables': sorted(set(_CONSUMABLE_RE.findall(text))),
                'has_warning': bool(_WARN_RE.search(text)),
                'manual_revision': None,
                'doc_type': 'service_letter',
                'sl_number': sl_number,
                'sl_title': title,
                'sl_revision': sl_revision,
                'sl_date': sl_date,
            })
    return chunks


def embed_texts_ollama(texts: list[str], task: str = 'search_document') -> list[list[float]]:
    """Embed one chunk at a time (batch embed() can overflow the model context
    and crash the Ollama runner). nomic-embed-text is trained with task
    prefixes: 'search_document' for corpus text, 'search_query' for queries.
    """
    vectors: list[list[float]] = []
    for text in texts:
        response = client.embed(
            model=EMBED_MODEL,
            input=f'{task}: {text}',
            truncate=True,
        )
        vectors.extend(response.embeddings)
    return vectors


def embed_query_ollama(query: str) -> list[float]:
    return embed_texts_ollama([query], task='search_query')[0]
