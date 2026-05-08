"""Application service for the Research Library page.

All SQL stays inside src/storage/research_library_repository.py. This service
contains orchestration, quality scoring, exports, and Ask This Paper context
preparation only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.agents import run_paper_qa_agent
from src.config import RuntimeConfig
from src.llm_client import LLMClient
from src.storage import research_library_repository as repo


# Re-export JSON helpers used by the Streamlit page.
normalize_json_value = repo.normalize_json_value
as_text_list = repo.as_text_list
as_evidence_items = repo.as_evidence_items


@dataclass(frozen=True)
class QualityProfile:
    overall_score: int
    evidence_coverage_pct: float
    status_completion_pct: float
    confidence_score_pct: float
    detail_score_pct: float
    total_answers: int
    found_count: int
    partially_found_count: int
    not_found_count: int
    answers_with_evidence_count: int
    evidence_item_count: int
    high_confidence_count: int
    medium_confidence_count: int
    low_confidence_count: int
    interpretation: str


def ensure_research_library_ready(*, create_indexes: bool = True) -> None:
    repo.ensure_research_library_view(create_indexes=create_indexes)


def load_research_papers(*, search_text: str | None = None, limit_rows: int = 200) -> pd.DataFrame:
    return repo.load_research_papers(search_text=search_text, limit_rows=limit_rows)


def load_category_options(
    paper_id: str | None = None,
    run_id: str | None = None,
) -> list[str]:
    return repo.load_category_options(
        paper_id=paper_id,
        run_id=run_id,
    )


def load_targeted_answers_for_paper(
    *,
    paper_id: str,
    run_id: str | None = None,
    status_filter: str | None = None,
    category_filter: str | None = None,
    answer_search_text: str | None = None,
    only_with_evidence: bool = False,
) -> pd.DataFrame:
    return repo.load_targeted_answers_for_paper(
        paper_id=paper_id,
        run_id=run_id,
        status_filter=status_filter,
        category_filter=category_filter,
        answer_search_text=answer_search_text,
        only_with_evidence=only_with_evidence,
    )


def load_raw_research_library_dataframe(
    *,
    search_text: str | None = None,
    status_filter: str | None = None,
    category_filter: str | None = None,
    limit_rows: int = 1000,
    paper_id: str | None = None,
    run_id: str | None = None,
) -> pd.DataFrame:
    return repo.load_raw_research_library_dataframe(
        search_text=search_text,
        status_filter=status_filter,
        category_filter=category_filter,
        limit_rows=limit_rows,
        paper_id=paper_id,
        run_id=run_id,
    )


def load_evidence_browser_dataframe(
    *,
    paper_id: str | None = None,
    run_id: str | None = None,
    status_filter: str | None = None,
    category_filter: str | None = None,
    confidence_filter: str | None = None,
    search_text: str | None = None,
    limit_rows: int = 500,
) -> pd.DataFrame:
    return repo.load_evidence_browser_dataframe(
        paper_id=paper_id,
        run_id=run_id,
        status_filter=status_filter,
        category_filter=category_filter,
        confidence_filter=confidence_filter,
        search_text=search_text,
        limit_rows=limit_rows,
    )


def _json_cell_to_display(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("[", "{")):
            try:
                return json.dumps(json.loads(stripped), ensure_ascii=False, indent=2)
            except json.JSONDecodeError:
                return value
        return value

    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except TypeError:
        return str(value)


def prepare_raw_dataframe_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Make JSONB-heavy dataframe cells readable inside Streamlit."""

    if df.empty:
        return df

    output = df.copy()
    for column in ("keywords", "answer_bullets", "respective_text_bullets", "evidence_items"):
        if column in output.columns:
            output[column] = output[column].apply(_json_cell_to_display)

    return output


def format_keywords(value: object) -> str:
    keywords = as_text_list(value)
    if not keywords:
        return "Not stated"
    return ", ".join(keywords)


def _format_value(value: object, fallback: str = "Not stated") -> str:
    if value is None:
        return fallback
    if isinstance(value, float) and pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _format_date(value: object) -> str:
    if value is None:
        return "Not stated"
    try:
        parsed = pd.to_datetime(value)
        if pd.isna(parsed):
            return "Not stated"
        return parsed.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(value)


def _sentence_count(text: str) -> int:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return 0
    # This is intentionally simple. It is used only as a quality heuristic.
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return len([item for item in sentences if len(item.strip()) >= 25])


def calculate_quality_profile(answers_df: pd.DataFrame) -> QualityProfile:
    """Calculate a lightweight evidence quality profile from stored extraction rows."""

    if answers_df.empty:
        return QualityProfile(
            overall_score=0,
            evidence_coverage_pct=0.0,
            status_completion_pct=0.0,
            confidence_score_pct=0.0,
            detail_score_pct=0.0,
            total_answers=0,
            found_count=0,
            partially_found_count=0,
            not_found_count=0,
            answers_with_evidence_count=0,
            evidence_item_count=0,
            high_confidence_count=0,
            medium_confidence_count=0,
            low_confidence_count=0,
            interpretation="No stored targeted answers are available for the current filters.",
        )

    total = int(len(answers_df))
    status_series = answers_df.get("status", pd.Series(dtype=str)).fillna("not_found").astype(str).str.lower()
    found = int((status_series == "found").sum())
    partial = int((status_series == "partially_found").sum())
    not_found = int((status_series == "not_found").sum())

    rows_with_evidence = 0
    evidence_count = 0
    high = medium = low = 0
    sentence_counts: list[int] = []

    for _, row in answers_df.iterrows():
        evidence_items = as_evidence_items(row.get("evidence_items"))
        if evidence_items:
            rows_with_evidence += 1
        evidence_count += len(evidence_items)

        for item in evidence_items:
            confidence = str(item.get("confidence", "medium")).lower().strip()
            if confidence == "high":
                high += 1
            elif confidence == "low":
                low += 1
            else:
                medium += 1
            sentence_counts.append(_sentence_count(str(item.get("source_excerpt", ""))))

    evidence_coverage = (rows_with_evidence / total * 100) if total else 0.0
    status_completion = ((found + 0.5 * partial) / total * 100) if total else 0.0

    if evidence_count:
        confidence_score = ((high * 1.0) + (medium * 0.7) + (low * 0.35)) / evidence_count * 100
    else:
        confidence_score = 0.0

    avg_sentences = sum(sentence_counts) / len(sentence_counts) if sentence_counts else 0.0
    # Full detail credit is reached at 7+ sentences on average. This aligns with the Detailed mode target.
    detail_score = min(avg_sentences / 7 * 100, 100.0)

    overall = round(
        (0.35 * status_completion)
        + (0.30 * evidence_coverage)
        + (0.20 * confidence_score)
        + (0.15 * detail_score)
    )

    if overall >= 85:
        interpretation = "Strong evidence profile. Most answers are supported and sufficiently detailed."
    elif overall >= 70:
        interpretation = "Good evidence profile. Review partially found or low-evidence rows before relying on the output."
    elif overall >= 50:
        interpretation = "Moderate evidence profile. Several answers may need manual review or re-analysis with higher detail settings."
    else:
        interpretation = "Weak evidence profile. Treat the stored extraction as preliminary and inspect source evidence carefully."

    return QualityProfile(
        overall_score=int(max(0, min(overall, 100))),
        evidence_coverage_pct=round(evidence_coverage, 1),
        status_completion_pct=round(status_completion, 1),
        confidence_score_pct=round(confidence_score, 1),
        detail_score_pct=round(detail_score, 1),
        total_answers=total,
        found_count=found,
        partially_found_count=partial,
        not_found_count=not_found,
        answers_with_evidence_count=rows_with_evidence,
        evidence_item_count=evidence_count,
        high_confidence_count=high,
        medium_confidence_count=medium,
        low_confidence_count=low,
        interpretation=interpretation,
    )


def build_research_library_markdown_export(paper: pd.Series, answers_df: pd.DataFrame) -> str:
    """Create a reader-friendly Markdown export for one selected paper."""

    lines: list[str] = []
    lines.append(f"# {_format_value(paper.get('title'), _format_value(paper.get('original_filename')))}")
    lines.append("")
    lines.append(f"**File:** {_format_value(paper.get('original_filename'))}")
    lines.append(f"**Authors:** {_format_value(paper.get('authors'), 'Unknown author')}")
    lines.append(f"**Year:** {_format_value(paper.get('publication_year'))}")
    lines.append(f"**Journal/source:** {_format_value(paper.get('journal_or_source'))}")
    lines.append(f"**DOI:** {_format_value(paper.get('doi'))}")
    lines.append(f"**Keywords:** {format_keywords(paper.get('keywords'))}")
    lines.append(f"**Latest run:** {_format_date(paper.get('analysis_finished_at'))}")
    lines.append("")

    quality = calculate_quality_profile(answers_df)
    lines.append("## Quality & Evidence Score")
    lines.append(f"- Overall score: {quality.overall_score}/100")
    lines.append(f"- Evidence coverage: {quality.evidence_coverage_pct}%")
    lines.append(f"- Status completion: {quality.status_completion_pct}%")
    lines.append(f"- Confidence score: {quality.confidence_score_pct}%")
    lines.append(f"- Interpretation: {quality.interpretation}")
    lines.append("")

    for _, answer in answers_df.iterrows():
        lines.append(f"## {_format_value(answer.get('section_or_question'))}")
        lines.append("")
        lines.append(f"**Category:** {_format_value(answer.get('category_key'))}")
        lines.append(f"**Status:** {_format_value(answer.get('status'))}")
        lines.append("")

        lines.append("### Answer")
        answer_bullets = as_text_list(answer.get("answer_bullets"))
        if answer_bullets:
            for bullet in answer_bullets:
                lines.append(f"- {bullet}")
        else:
            lines.append("_No answer bullets stored._")

        lines.append("")
        lines.append("### Respective Text")
        respective_text = as_text_list(answer.get("respective_text_bullets"))
        if respective_text:
            for item in respective_text:
                lines.append(f"- {item}")
        else:
            lines.append("_No respective text stored._")

        evidence_items = as_evidence_items(answer.get("evidence_items"))
        if evidence_items:
            lines.append("")
            lines.append("### Evidence Items")
            for idx, item in enumerate(evidence_items, start=1):
                lines.append(f"**Evidence {idx}**")
                lines.append(f"- Page: {_format_value(item.get('page_number'))}")
                lines.append(f"- Chunk ID: {_format_value(item.get('chunk_id'))}")
                lines.append(f"- Confidence: {_format_value(item.get('confidence'))}")
                lines.append(f"- Source excerpt: {_format_value(item.get('source_excerpt'))}")
                lines.append(f"- Relevance explanation: {_format_value(item.get('relevance_explanation'))}")

        lines.append("")

    return "\n".join(lines)


def build_evidence_markdown_export(evidence_df: pd.DataFrame) -> str:
    if evidence_df.empty:
        return "# Evidence Browser Export\n\nNo evidence rows matched the current filters."

    lines = ["# Evidence Browser Export", ""]
    for _, row in evidence_df.iterrows():
        lines.append(f"## {_format_value(row.get('section_or_question'), 'Evidence item')}")
        lines.append(f"- Category: {_format_value(row.get('category_key'))}")
        lines.append(f"- Status: {_format_value(row.get('status'))}")
        lines.append(f"- Page: {_format_value(row.get('page_number'))}")
        lines.append(f"- Chunk ID: {_format_value(row.get('chunk_id'))}")
        lines.append(f"- Confidence: {_format_value(row.get('confidence'))}")
        lines.append("")
        lines.append("**Source excerpt**")
        lines.append("")
        lines.append(_format_value(row.get("source_excerpt")))
        lines.append("")
        lines.append("**Relevance explanation**")
        lines.append("")
        lines.append(_format_value(row.get("relevance_explanation")))
        lines.append("")
    return "\n".join(lines)


def _format_qa_context(context_df: pd.DataFrame, *, max_chars_per_source: int = 1800) -> str:
    if context_df.empty:
        return "No source context was retrieved."

    lines: list[str] = []
    for index, (_, row) in enumerate(context_df.iterrows(), start=1):
        source_text = _format_value(row.get("source_text"), "")
        if len(source_text) > max_chars_per_source:
            source_text = source_text[:max_chars_per_source].rstrip() + " ... [truncated]"
        lines.append(
            f"""
[Source {index}]
source_type: {_format_value(row.get('source_type'))}
page: {_format_value(row.get('page_number'))}
chunk_id: {_format_value(row.get('chunk_id'))}
category_or_section: {_format_value(row.get('category_key'))}
question_or_section: {_format_value(row.get('section_or_question'))}
confidence: {_format_value(row.get('confidence'))}
score: {_format_value(row.get('score'), '0')}
source_text:
{source_text}
relevance_note:
{_format_value(row.get('relevance_explanation'))}
""".strip()
        )
    return "\n\n".join(lines)


def load_qa_context_dataframe(
    *,
    paper_id: str,
    run_id: str | None,
    question: str,
    evidence_limit: int = 8,
    chunk_limit: int = 8,
) -> pd.DataFrame:
    return repo.load_qa_context_dataframe(
        paper_id=paper_id,
        run_id=run_id,
        question=question,
        evidence_limit=evidence_limit,
        chunk_limit=chunk_limit,
    )


def answer_question_about_paper(
    *,
    config: RuntimeConfig,
    paper_title: str,
    question: str,
    paper_id: str,
    run_id: str | None,
    evidence_limit: int = 8,
    chunk_limit: int = 8,
) -> tuple[str, pd.DataFrame]:
    """Answer a paper-specific question from retrieved evidence only."""

    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question is required.")

    context_df = load_qa_context_dataframe(
        paper_id=paper_id,
        run_id=run_id,
        question=cleaned_question,
        evidence_limit=evidence_limit,
        chunk_limit=chunk_limit,
    )

    context_text = _format_qa_context(context_df)
    llm = LLMClient(config)
    answer = run_paper_qa_agent(
        llm,
        paper_title=paper_title,
        question=cleaned_question,
        context_text=context_text,
    )
    return answer, context_df
