"""Helpers for rendering and exporting analysis results."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .models import AnalysisResult, Evidence


def _bullets(items: list[str]) -> str:
    """Convert list items into newline-separated Markdown bullets for table cells."""
    cleaned = [str(item).strip() for item in items if str(item).strip()]
    if not cleaned:
        return "- not stated"
    return "\n".join(f"- {item}" for item in cleaned)


def _evidence_label(evidence_items: list[Evidence]) -> str:
    if not evidence_items:
        return ""
    return "; ".join(f"p. {ev.page}, chunk {ev.chunk_id}" for ev in evidence_items)


def _detailed_source_label(source_evidence_items: list[Any]) -> str:
    """Render detailed source excerpts for dataframe/CSV export.

    Comment: This intentionally uses a multi-line format because long source
    excerpts are easier to review after CSV export than inside a compact table.
    """
    if not source_evidence_items:
        return ""

    rendered: list[str] = []
    for idx, item in enumerate(source_evidence_items, start=1):
        page = getattr(item, "page", "not stated")
        chunk_id = getattr(item, "chunk_id", "not stated")
        excerpt = getattr(item, "source_excerpt", "not stated")
        relevance = getattr(item, "relevance_explanation", "not stated")
        confidence = getattr(item, "confidence", "medium")
        rendered.append(
            f"Evidence {idx}\n"
            f"Page: {page}\n"
            f"Chunk ID: {chunk_id}\n"
            f"Confidence: {confidence}\n"
            f"Source excerpt: {excerpt}\n"
            f"Why relevant: {relevance}"
        )
    return "\n\n".join(rendered)


def flatten_evidence(result: AnalysisResult) -> pd.DataFrame:
    """Create an evidence table for Streamlit display."""
    rows: list[dict[str, Any]] = []

    def add_rows(source: str, evidence_items: list[Evidence]) -> None:
        for item in evidence_items:
            rows.append(
                {
                    "source": source,
                    "page": item.page,
                    "chunk_id": item.chunk_id,
                    "confidence": item.confidence,
                    "quote": item.quote,
                }
            )

    add_rows("metadata", result.metadata.evidence)
    add_rows("methodology", result.methodology.evidence)
    add_rows("findings", result.findings.evidence)
    add_rows("critical_review", result.critical_review.evidence)

    for row_index, row in enumerate(result.targeted_extraction.rows, start=1):
        add_rows(f"targeted_extraction_{row_index}", row.evidence)
        for source_index, source_item in enumerate(row.source_evidence, start=1):
            rows.append(
                {
                    "source": f"targeted_source_evidence_{row_index}_{source_index}",
                    "page": source_item.page,
                    "chunk_id": source_item.chunk_id,
                    "confidence": source_item.confidence,
                    "quote": source_item.source_excerpt,
                }
            )

    for finding_index, finding in enumerate(result.findings.key_findings, start=1):
        add_rows(f"finding_{finding_index}", finding.evidence)

    for item_index, verifier_item in enumerate(result.verification.unsupported_or_overclaimed_items, start=1):
        add_rows(f"verification_{item_index}", verifier_item.evidence)

    if not rows:
        return pd.DataFrame(columns=["source", "page", "chunk_id", "confidence", "quote"])

    return pd.DataFrame(rows).drop_duplicates().sort_values(by=["page", "source"]).reset_index(drop=True)


def targeted_extraction_to_dataframe(result: AnalysisResult) -> pd.DataFrame:
    """Create the user-requested answer/evidence table."""
    rows: list[dict[str, str]] = []
    for row in result.targeted_extraction.rows:
        rows.append(
            {
                "Section / Question": row.section_or_question,
                "Status": row.status,
                "Answer": _bullets(row.answer_bullets),
                "Respective Text from Paper": _bullets(row.respective_text_bullets),
                "Detailed Source Evidence": _detailed_source_label(row.source_evidence),
                "Evidence Location": _evidence_label(row.evidence),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["Section / Question", "Status", "Answer", "Respective Text from Paper", "Detailed Source Evidence", "Evidence Location"]
        )
    return pd.DataFrame(rows)


def targeted_extraction_to_markdown(result: AnalysisResult) -> str:
    """Render the targeted extraction table as readable Markdown sections.

    Comment: A strict Markdown table becomes hard to read with long bullets, so
    this export uses one subsection per row while preserving the same columns.
    """
    if not result.targeted_extraction.rows:
        return "## Targeted Extraction Table\n\nNo targeted extraction rows were returned."

    parts = ["## Targeted Extraction Table"]
    for index, row in enumerate(result.targeted_extraction.rows, start=1):
        evidence = _evidence_label(row.evidence) or "not stated"
        detailed_source = _detailed_source_label(row.source_evidence) or "not stated"
        parts.append(
            f"""
### {index}. {row.section_or_question}

**Status:** `{row.status}`  
**Evidence Location:** {evidence}

**Answer**
{_bullets(row.answer_bullets)}

**Respective Text from Paper**
{_bullets(row.respective_text_bullets)}

**Detailed Source Evidence**

{detailed_source}
""".strip()
        )
    return "\n\n".join(parts)


def result_to_pretty_json(result: AnalysisResult) -> str:
    """Serialize the full result to readable JSON."""
    return json.dumps(result.model_dump(), ensure_ascii=False, indent=2)


def build_markdown_export(result: AnalysisResult) -> str:
    """Build Markdown export with targeted table and diagnostics appended."""
    diagnostics = json.dumps(result.diagnostics, ensure_ascii=False, indent=2)
    return f"""{result.synthesis.final_markdown}

---

{targeted_extraction_to_markdown(result)}

---

## System Diagnostics

```json
{diagnostics}
```
""".strip()
