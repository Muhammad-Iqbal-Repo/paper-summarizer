"""Section-aware recursive text chunking for academic papers.

This module replaces naïve fixed-size chunking with a more academic-paper-aware
approach:
1. Preserve page numbers from PDF extraction.
2. Detect section headings in English and Bahasa Indonesia.
3. Group text by detected section.
4. Split each section recursively while preserving paragraph/sentence boundaries.
5. Return chunks with page and section metadata for evidence citation.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass

from .exceptions import ChunkingError
from .models import PageText, PaperChunk


@dataclass(frozen=True)
class SectionBlock:
    """Text block belonging to one detected paper section."""

    section: str
    section_heading: str
    page_start: int
    page_end: int
    text: str


# English + Bahasa Indonesia section aliases commonly found in research papers.
SECTION_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("abstract", ("abstract", "abstrak", "summary", "ringkasan")),
    (
        "introduction",
        (
            "introduction",
            "background",
            "pendahuluan",
            "latar belakang",
            "introduksi",
        ),
    ),
    (
        "literature_review",
        (
            "literature review",
            "review of literature",
            "theoretical framework",
            "related work",
            "kajian pustaka",
            "tinjauan pustaka",
            "landasan teori",
            "kerangka teori",
            "kerangka pemikiran",
        ),
    ),
    (
        "methodology",
        (
            "method",
            "methods",
            "methodology",
            "research method",
            "research methodology",
            "materials and methods",
            "data and methods",
            "empirical strategy",
            "metode",
            "metodologi",
            "metode penelitian",
            "desain penelitian",
            "data dan metode",
        ),
    ),
    (
        "results",
        (
            "result",
            "results",
            "findings",
            "analysis",
            "empirical results",
            "hasil",
            "temuan",
            "hasil penelitian",
            "analisis",
        ),
    ),
    ("discussion", ("discussion", "discussion and conclusion", "pembahasan", "diskusi")),
    (
        "conclusion",
        (
            "conclusion",
            "conclusions",
            "concluding remarks",
            "kesimpulan",
            "simpulan",
            "penutup",
        ),
    ),
    (
        "limitations",
        (
            "limitation",
            "limitations",
            "limitations and future research",
            "keterbatasan",
            "keterbatasan penelitian",
        ),
    ),
    (
        "future_work",
        (
            "future work",
            "future research",
            "agenda penelitian",
            "penelitian selanjutnya",
            "saran",
            "rekomendasi",
        ),
    ),
    ("references", ("references", "bibliography", "daftar pustaka", "referensi")),
    ("appendix", ("appendix", "appendices", "lampiran")),
]

REFERENCES_SECTIONS = {"references", "appendix"}


DEFAULT_CHUNK_SIZE = 2200
DEFAULT_CHUNK_OVERLAP = 350


def _stable_chunk_id(
    paper_hash: str,
    section: str,
    page_start: int,
    page_end: int,
    index: int,
    text: str,
) -> str:
    """Create a stable chunk ID from paper, section, page range, and text."""

    raw = f"{paper_hash}:{section}:{page_start}:{page_end}:{index}:{text[:160]}"
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _normalize_spaces(value: str) -> str:
    return " ".join((value or "").strip().split())


def _normalize_heading_candidate(line: str) -> str:
    """Normalize headings such as '1. Introduction' or 'BAB II METODE'."""

    text = _normalize_spaces(line).strip(" .:-–—").lower()

    # Remove common numeric and roman-number prefixes.
    text = re.sub(r"^\d+(\.\d+)*\.?\s+", "", text)
    text = re.sub(r"^[ivxlcdm]+\.?\s+", "", text, flags=re.I)
    text = re.sub(r"^chapter\s+[ivxlcdm0-9]+\.?\s+", "", text, flags=re.I)
    text = re.sub(r"^bab\s+[ivxlcdm0-9]+\.?\s+", "", text, flags=re.I)

    return text.strip(" .:-–—")


def _detect_section_heading(line: str) -> tuple[str, str] | None:
    """Return (section, heading) if a line looks like an academic heading."""

    raw = _normalize_spaces(line)
    if not raw:
        return None

    # Avoid treating long paragraphs as headings.
    if len(raw) > 140:
        return None

    cleaned = _normalize_heading_candidate(raw)
    if not cleaned:
        return None

    for section, aliases in SECTION_ALIASES:
        for alias in aliases:
            alias_clean = alias.lower().strip()
            if cleaned == alias_clean or cleaned.rstrip(":") == alias_clean:
                return section, raw

    # Generic numbered headings, e.g. "2.1 Data" or "III. Metode Penelitian".
    numbered_heading = re.match(
        r"^\s*(\d+(\.\d+)*|[IVXLCDM]+)\.?\s+[A-ZÁ-ÚA-Za-z][A-Za-zÁ-Úá-ú0-9 ,/&()\-–—]{2,120}$",
        raw,
    )
    if numbered_heading and not raw.endswith("."):
        return "section", raw

    # Short all-caps headings, common in Indonesian academic PDFs.
    letters = re.sub(r"[^A-Za-zÁ-Úá-ú]", "", raw)
    if 4 <= len(letters) <= 80 and letters.upper() == letters and not raw.endswith("."):
        return "section", raw

    return None


def _iter_page_lines(pages: Iterable[PageText]) -> Iterable[tuple[int, str]]:
    """Yield non-empty normalized lines while preserving page numbers."""

    for page in pages:
        for line in page.text.splitlines():
            cleaned = _normalize_spaces(line)
            if cleaned:
                yield page.page, cleaned


def build_section_blocks(
    pages: Iterable[PageText],
    *,
    exclude_references: bool = True,
) -> list[SectionBlock]:
    """Build section blocks from page-level text.

    New detected headings close the current section and start a new one. This
    preserves section boundaries before recursive splitting happens.
    """

    section_blocks: list[SectionBlock] = []
    current_section = "front_matter"
    current_heading = "Front Matter"
    current_lines: list[str] = []
    current_pages: list[int] = []

    def flush_current() -> None:
        nonlocal current_lines, current_pages

        text = "\n".join(current_lines).strip()
        if not text:
            current_lines = []
            current_pages = []
            return

        if exclude_references and current_section in REFERENCES_SECTIONS:
            current_lines = []
            current_pages = []
            return

        section_blocks.append(
            SectionBlock(
                section=current_section,
                section_heading=current_heading,
                page_start=min(current_pages),
                page_end=max(current_pages),
                text=text,
            )
        )
        current_lines = []
        current_pages = []

    for page_number, line in _iter_page_lines(pages):
        detected = _detect_section_heading(line)
        if detected:
            new_section, new_heading = detected
            flush_current()
            current_section = new_section
            current_heading = new_heading
            current_lines = [line]
            current_pages = [page_number]
            continue

        current_lines.append(line)
        current_pages.append(page_number)

    flush_current()

    # Fallback: if no section was detected, use page-level blocks.
    if not section_blocks:
        for page in pages:
            text = page.text.strip()
            if text:
                section_blocks.append(
                    SectionBlock(
                        section="unknown",
                        section_heading="Unknown",
                        page_start=page.page,
                        page_end=page.page,
                        text=text,
                    )
                )

    return section_blocks


def _split_long_text(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split text using increasingly fine separators."""

    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator = separators[0]
    remaining = separators[1:]

    if separator and separator in text:
        parts = text.split(separator)
        chunks: list[str] = []
        current = ""

        for part in parts:
            part = part.strip()
            if not part:
                continue

            candidate = f"{current}{separator}{part}".strip() if current else part
            if len(candidate) <= chunk_size:
                current = candidate
                continue

            if current:
                chunks.extend(_split_long_text(current, chunk_size, remaining))
            current = part

        if current:
            chunks.extend(_split_long_text(current, chunk_size, remaining))

        return chunks

    return _split_long_text(text, chunk_size, remaining)


def _add_overlap(chunks: list[str], overlap: int, chunk_size: int) -> list[str]:
    """Add light overlap from the previous chunk tail."""

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: list[str] = []
    previous_tail = ""

    for chunk in chunks:
        combined = f"{previous_tail}\n\n{chunk}".strip() if previous_tail else chunk
        overlapped.append(combined[-chunk_size:])
        previous_tail = chunk[-overlap:]

    return overlapped


def split_section_block(
    block: SectionBlock,
    *,
    paper_hash: str,
    chunk_size: int,
    overlap: int,
    start_index: int,
) -> list[PaperChunk]:
    """Split one section into recursive chunks with inherited metadata."""

    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ": ", ", ", " ", ""]
    split_texts = _split_long_text(block.text, chunk_size, separators)
    split_texts = _add_overlap(split_texts, overlap, chunk_size)

    chunks: list[PaperChunk] = []
    for offset, text in enumerate(split_texts):
        cleaned = text.strip()
        if not cleaned:
            continue

        index = start_index + len(chunks)
        chunks.append(
            PaperChunk(
                chunk_id=_stable_chunk_id(
                    paper_hash=paper_hash,
                    section=block.section,
                    page_start=block.page_start,
                    page_end=block.page_end,
                    index=index,
                    text=cleaned,
                ),
                page=block.page_start,
                section=block.section,
                text=cleaned,
                char_count=len(cleaned),
                page_start=block.page_start,
                page_end=block.page_end,
                section_heading=block.section_heading,
                chunk_index=index,
            )
        )

    return chunks


def build_chunks(
    pages: Iterable[PageText],
    paper_hash: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    *,
    exclude_references: bool = True,
) -> list[PaperChunk]:
    """Create section-aware, evidence-friendly chunks from extracted pages."""

    if chunk_size <= 0:
        raise ChunkingError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ChunkingError("overlap must be non-negative and smaller than chunk_size.")

    page_list = list(pages)
    if not page_list:
        raise ChunkingError("No pages were provided for chunking.")

    try:
        section_blocks = build_section_blocks(page_list, exclude_references=exclude_references)
        chunks: list[PaperChunk] = []
        for block in section_blocks:
            chunks.extend(
                split_section_block(
                    block,
                    paper_hash=paper_hash,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    start_index=len(chunks),
                )
            )
    except Exception as exc:
        raise ChunkingError(f"Failed to build section-aware chunks. Detail: {exc}") from exc

    if not chunks:
        raise ChunkingError("No text chunks were created from the PDF.")

    return chunks


def format_chunks_for_prompt(chunks: list[PaperChunk], max_chars: int = 16_000) -> str:
    """Convert chunks to a compact, citation-friendly prompt block."""

    parts: list[str] = []
    used_chars = 0

    for chunk in chunks:
        page_start = chunk.page_start if chunk.page_start is not None else chunk.page
        page_end = chunk.page_end if chunk.page_end is not None else chunk.page
        page_label = f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}"
        heading = chunk.section_heading or "not stated"
        header = (
            f"[chunk_id={chunk.chunk_id} | page={page_label} | "
            f"section={chunk.section} | heading={heading}]"
        )
        body = chunk.text.strip()
        block = f"{header}\n{body}"

        if used_chars + len(block) > max_chars:
            break

        parts.append(block)
        used_chars += len(block)

    return "\n\n---\n\n".join(parts)


def select_chunks_by_keywords(
    chunks: list[PaperChunk],
    keywords: list[str],
    max_chunks: int,
    always_include_first_pages: int = 2,
) -> list[PaperChunk]:
    """Select relevant chunks using transparent deterministic keyword scoring."""

    if max_chunks <= 0:
        return []

    keyword_lc = [kw.lower() for kw in keywords if kw.strip()]
    scored: list[tuple[int, int, PaperChunk]] = []

    for position, chunk in enumerate(chunks):
        text_lc = f"{chunk.section}\n{chunk.section_heading}\n{chunk.text}".lower()
        score = 0
        for keyword in keyword_lc:
            if keyword in text_lc:
                score += text_lc.count(keyword)

        page_start = chunk.page_start if chunk.page_start is not None else chunk.page
        if page_start <= always_include_first_pages:
            score += 2

        # Slightly prefer known academic sections over unknown/front matter.
        if chunk.section not in {"unknown", "front_matter", "references", "appendix"}:
            score += 1

        scored.append((score, -position, chunk))

    ranked = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)
    selected = [item[2] for item in ranked[:max_chunks]]

    return sorted(
        selected,
        key=lambda c: (
            c.page_start if c.page_start is not None else c.page,
            c.chunk_index,
            c.chunk_id,
        ),
    )
