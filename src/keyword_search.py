"""Deterministic keyword search for targeted paper extraction.

This module scans every extracted paper chunk before the LLM is called.
The purpose is simple: if explicit terms such as tax, tax authority,
third-party information, third-party data, self-assessment, information
asymmetry, or record linkage exist in the parsed chunks, Python should find them and pass them to
the Targeted Extraction Agent.

Important design note:
- This module does not infer relevance.
- It only returns explicit keyword or synonym matches found in the provided chunks.
- The LLM is then asked to summarize only from these deterministic matches and
  the provided paper chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class KeywordMatch:
    """One explicit keyword match found inside one paper chunk."""

    category_key: str
    category_label: str
    matched_term: str
    page: int | None
    chunk_id: str
    context_excerpt: str


# Categories map directly to the user's recurring targeted questions.
# Patterns include exact terms and close lexical variants, but they remain
# deterministic: the term must appear explicitly in the parsed chunk text.
TARGET_KEYWORD_PATTERNS: dict[str, dict[str, object]] = {
    "tax_authority": {
        "label": "Tax / tax authority",
        "patterns": [
            r"\btax\b",
            r"\btaxes\b",
            r"\btaxation\b",
            r"\btaxpayer\b",
            r"\btaxpayers\b",
            r"\btax authority\b",
            r"\btax authorities\b",
            r"\btax administration\b",
            r"\btax administrations\b",
            r"\btax agency\b",
            r"\btax agencies\b",
            r"\brevenue authority\b",
            r"\brevenue authorities\b",
            r"\brevenue agency\b",
            r"\brevenue agencies\b",
            r"\bfiscal authority\b",
            r"\bfiscal authorities\b",
            r"\bIRS\b",
            r"\bHMRC\b",
        ],
    },
    "third_party_information": {
        "label": "Third-party information / third-party data / data reporting",
        "patterns": [
            r"\bthird-party information\b",
            r"\bthird party information\b",
            r"\bthird-party reporting\b",
            r"\bthird party reporting\b",
            r"\bthird-party report\b",
            r"\bthird party report\b",
            r"\bthird-party data\b",
            r"\bthird party data\b",
            r"\bthird-party dataset\b",
            r"\bthird party dataset\b",
            r"\bthird-party datasets\b",
            r"\bthird party datasets\b",
            r"\bthird-party data reporting\b",
            r"\bthird party data reporting\b",
            r"\bthird-party data report\b",
            r"\bthird party data report\b",
            r"\bthird-party data reports\b",
            r"\bthird party data reports\b",
            r"\bthird-party data source\b",
            r"\bthird party data source\b",
            r"\bthird-party data sources\b",
            r"\bthird party data sources\b",
            r"\bthird-party data provider\b",
            r"\bthird party data provider\b",
            r"\bthird-party data providers\b",
            r"\bthird party data providers\b",
            r"\bthird-party administrative data\b",
            r"\bthird party administrative data\b",
            r"\bdata from third parties\b",
            r"\bdata supplied by third parties\b",
            r"\bdata reported by third parties\b",
            r"\bthird parties data\b",
            r"\binformation reporting\b",
            r"\binformation report\b",
            r"\binformation returns?\b",
            r"\breported by third parties\b",
            r"\breported by employers\b",
            r"\bemployer reporting\b",
            r"\bbank reporting\b",
            r"\bwithholding information\b",
            r"\bwithheld at source\b",
            # Indonesian equivalents and common tax-administration phrases.
            r"\binformasi pihak ketiga\b",
            r"\bdata pihak ketiga\b",
            r"\bdata dari pihak ketiga\b",
            r"\bdata yang dilaporkan pihak ketiga\b",
            r"\bdata dilaporkan oleh pihak ketiga\b",
            r"\bpelaporan pihak ketiga\b",
            r"\bpelaporan oleh pihak ketiga\b",
            r"\bpelaporan data pihak ketiga\b",
            r"\bdata pelaporan pihak ketiga\b",
            r"\bsumber data pihak ketiga\b",
            r"\bpenyedia data pihak ketiga\b",
            r"\bdata administrasi pihak ketiga\b",
            r"\bdata eksternal pihak ketiga\b",
            r"\bdata eksternal\b",
            r"\bdata ILAP\b",
            r"\bInstansi Lembaga Asosiasi dan Pihak Lain\b",
            r"\bbukti potong\b",
            r"\bpemotongan pajak\b",
            r"\bpemungutan pajak\b",
        ],
    },
    "self_assessment_information_asymmetry": {
        "label": "Self-assessment / information asymmetry",
        "patterns": [
            r"\bself-assessment\b",
            r"\bself assessment\b",
            r"\bself-assessed\b",
            r"\bself assessed\b",
            r"\bself-reporting\b",
            r"\bself reporting\b",
            r"\bself-reported\b",
            r"\bself reported\b",
            r"\bvoluntary compliance\b",
            r"\binformation asymmetry\b",
            r"\binformation asymmetries\b",
            r"\basymmetric information\b",
            r"\bprivate information\b",
            r"\bmisreporting\b",
            r"\bunderreporting\b",
            r"\bunder-reporting\b",
            r"\btax evasion\b",
            r"\bcompliance gap\b",
        ],
    },
    "record_linkage": {
        "label": "Record linkage / data matching",
        "patterns": [
            r"\brecord linkage\b",
            r"\brecord linking\b",
            r"\blinked records\b",
            r"\blink records\b",
            r"\bdata linkage\b",
            r"\blinkage\b",
            r"\bentity resolution\b",
            r"\bentity matching\b",
            r"\bdata matching\b",
            r"\bmatched data\b",
            r"\bmatched records\b",
            r"\bmatching records\b",
            r"\bdeduplication\b",
            r"\bde-duplication\b",
            r"\bduplicate detection\b",
        ],
    },
}


def _get_chunk_value(chunk, *names: str, default=None):
    """Read a field from either a dict-like chunk or an object/dataclass chunk."""
    for name in names:
        if isinstance(chunk, dict) and name in chunk:
            return chunk[name]
        if hasattr(chunk, name):
            return getattr(chunk, name)
    return default


def _clean_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def _make_context_excerpt(text: str, start: int, end: int, *, window: int) -> str:
    """Return source text around the matched term.

    A window gives the LLM enough surrounding context to summarize, while still
    keeping the prompt smaller than sending the whole paper multiple times.
    """
    left = max(0, start - window)
    right = min(len(text), end + window)
    return _clean_whitespace(text[left:right])


def find_keyword_matches_in_chunks(
    chunks: Iterable,
    *,
    max_matches_per_category: int = 30,
    context_window: int = 900,
) -> dict[str, list[KeywordMatch]]:
    """Search all chunks for explicit keyword matches.

    This function is deliberately deterministic and case-insensitive. If a term
    exists in the parsed chunk text, the relevant category receives a match. If
    no explicit term exists, the category receives an empty list.
    """
    results: dict[str, list[KeywordMatch]] = {
        category_key: [] for category_key in TARGET_KEYWORD_PATTERNS
    }

    for chunk in chunks:
        chunk_id = str(_get_chunk_value(chunk, "chunk_id", default="") or "")
        page = _get_chunk_value(chunk, "page", "page_start", default=None)
        text = str(_get_chunk_value(chunk, "text", default="") or "")

        if not chunk_id or not text:
            continue

        for category_key, category_config in TARGET_KEYWORD_PATTERNS.items():
            if len(results[category_key]) >= max_matches_per_category:
                continue

            label = str(category_config["label"])
            patterns = list(category_config["patterns"])  # type: ignore[arg-type]

            for pattern in patterns:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if not match:
                    continue

                results[category_key].append(
                    KeywordMatch(
                        category_key=category_key,
                        category_label=label,
                        matched_term=match.group(0),
                        page=page,
                        chunk_id=chunk_id,
                        context_excerpt=_make_context_excerpt(
                            text,
                            match.start(),
                            match.end(),
                            window=context_window,
                        ),
                    )
                )

                # One match per chunk per category is enough for retrieval.
                break

    return results


def keyword_matched_chunk_ids(matches_by_category: dict[str, list[KeywordMatch]]) -> set[str]:
    """Return all unique chunk IDs with deterministic keyword matches."""
    return {
        match.chunk_id
        for matches in matches_by_category.values()
        for match in matches
        if match.chunk_id
    }


def keyword_match_counts(matches_by_category: dict[str, list[KeywordMatch]]) -> dict[str, int]:
    """Return compact match counts for diagnostics/debugging."""
    return {category_key: len(matches) for category_key, matches in matches_by_category.items()}


def keyword_matches_to_prompt_text(matches_by_category: dict[str, list[KeywordMatch]]) -> str:
    """Convert deterministic matches into a prompt section for the LLM.

    The wording is intentionally explicit so the LLM understands that this is
    source text found by code, not a hint to infer relevance.
    """
    sections: list[str] = []

    for category_key, category_config in TARGET_KEYWORD_PATTERNS.items():
        label = str(category_config["label"])
        matches = matches_by_category.get(category_key, [])

        sections.append(f"## {label} [{category_key}]")

        if not matches:
            sections.append(
                "No explicit keyword or listed synonym match was found in the provided chunks for this category."
            )
            continue

        for index, match in enumerate(matches, start=1):
            sections.append(
                f"""
Match {index}
- matched_term: {match.matched_term}
- page: {match.page if match.page is not None else "not stated"}
- chunk_id: {match.chunk_id}
- source_context_excerpt:
{match.context_excerpt}
""".strip()
            )

    return "\n\n".join(sections)


def keyword_matches_to_compact_prompt_text(
    matches_by_category: dict[str, list[KeywordMatch]],
) -> str:
    """Compact keyword match summary that avoids duplicating full chunk text.

    Unlike ``keyword_matches_to_prompt_text``, this emits only the matched term,
    page, and chunk_id.  The LLM already has the full chunk text in the user
    prompt, so repeating the context excerpt wastes tokens.
    """
    sections: list[str] = []

    for category_key, category_config in TARGET_KEYWORD_PATTERNS.items():
        label = str(category_config["label"])
        matches = matches_by_category.get(category_key, [])

        sections.append(f"## {label} [{category_key}]")

        if not matches:
            sections.append("No keyword match found for this category.")
            continue

        for index, match in enumerate(matches, start=1):
            page_label = str(match.page) if match.page is not None else "n/a"
            sections.append(
                f"Match {index}: term=\"{match.matched_term}\" | "
                f"page={page_label} | chunk_id={match.chunk_id}"
            )

    return "\n\n".join(sections)
