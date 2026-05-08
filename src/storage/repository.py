"""Repository functions for saving analysis results into PostgreSQL."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.exceptions import DatabasePersistenceError
from src.models import AnalysisResult
from src.storage.models import AgentOutput, Author, EvidenceItem, Paper, PaperAuthor, PaperChunk, ProcessingRun, TargetedAnswer

_NOT_STATED = {"", "not stated", "not found", "none", "null", "n/a", "na"}


def _to_plain_json(value: Any) -> Any:
    """Convert Pydantic/dataclass/nested values into JSONB-safe objects."""
    try:
        if hasattr(value, "model_dump"):
            value = value.model_dump()
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError) as exc:
        raise DatabasePersistenceError(f"Failed to convert value to JSON-safe data: {exc}") from exc


def _clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _NOT_STATED else text


def _parse_year(value: Any) -> Optional[int]:
    """Extract a plausible publication year from model output."""
    text = _clean_text(value)
    if not text:
        return None

    match = re.search(r"\b(19\d{2}|20\d{2}|21\d{2})\b", text)
    if not match:
        return None

    year = int(match.group(1))
    current_year = datetime.now(timezone.utc).year + 1
    if 1900 <= year <= current_year:
        return year
    return None


def _normalize_author_name(name: str) -> str:
    return " ".join(name.lower().strip().split())


def _category_key(text: str) -> str:
    normalized = text.lower().replace("&", " and ")
    normalized = "".join(ch if ch.isalnum() else "_" for ch in normalized)
    normalized = "_".join(part for part in normalized.split("_") if part)
    return normalized[:120] or "unknown"


def get_or_create_author(session: Session, full_name: str) -> Author:
    """Return an existing Author or create a new one."""
    cleaned = _clean_text(full_name)
    if not cleaned:
        raise DatabasePersistenceError("Cannot create author from an empty name.")

    normalized = _normalize_author_name(cleaned)
    author = session.execute(select(Author).where(Author.normalized_name == normalized)).scalar_one_or_none()
    if author:
        return author

    author = Author(full_name=cleaned, normalized_name=normalized)
    session.add(author)
    session.flush()
    return author


def upsert_paper(session: Session, *, result: AnalysisResult, original_filename: str, file_path: Optional[str]) -> Paper:
    """Insert or update the main paper row using extracted metadata."""
    try:
        paper = session.execute(select(Paper).where(Paper.paper_hash == result.paper_hash)).scalar_one_or_none()
        metadata = result.metadata

        title = _clean_text(metadata.title)
        year = _parse_year(metadata.year)
        journal = _clean_text(metadata.journal_or_source)
        doi = _clean_text(metadata.doi)
        keywords = [str(item).strip() for item in metadata.keywords if str(item).strip()]

        if paper is None:
            paper = Paper(
                paper_hash=result.paper_hash,
                original_filename=original_filename,
                title=title,
                publication_year=year,
                journal_or_source=journal,
                doi=doi,
                keywords=keywords,
                file_path=file_path,
                page_count=result.page_count,
            )
            session.add(paper)
            session.flush()
        else:
            paper.original_filename = original_filename or paper.original_filename
            paper.title = title or paper.title
            paper.publication_year = year or paper.publication_year
            paper.journal_or_source = journal or paper.journal_or_source
            paper.doi = doi or paper.doi
            paper.keywords = keywords or paper.keywords
            paper.file_path = file_path or paper.file_path
            paper.page_count = result.page_count or paper.page_count
            session.flush()

        sync_authors(session, paper=paper, author_names=metadata.authors)
        return paper
    except SQLAlchemyError as exc:
        raise DatabasePersistenceError(f"Failed to upsert paper metadata: {exc}") from exc


def sync_authors(session: Session, *, paper: Paper, author_names: Iterable[str]) -> None:
    """Replace author links for a paper with the latest extracted authors."""
    cleaned_names = [_clean_text(name) for name in author_names]
    cleaned_names = [name for name in cleaned_names if name]
    if not cleaned_names:
        return

    session.execute(delete(PaperAuthor).where(PaperAuthor.paper_id == paper.id))
    session.flush()

    for index, author_name in enumerate(cleaned_names, start=1):
        author = get_or_create_author(session, author_name)
        session.add(PaperAuthor(paper_id=paper.id, author_id=author.id, author_order=index))


def count_chunks_for_paper(session: Session, *, paper: Paper) -> int:
    """Return the number of stored chunks for a paper."""
    return int(
        session.execute(
            select(func.count(PaperChunk.id)).where(PaperChunk.paper_id == paper.id)
        ).scalar_one()
        or 0
    )


def save_chunks(session: Session, *, paper: Paper, chunks_payload: list[dict[str, Any]]) -> int:
    """Store extracted chunks if they are not already saved."""
    saved = 0
    for chunk in chunks_payload:
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        text = str(chunk.get("text", "")).strip()
        if not chunk_id or not text:
            continue

        exists = session.execute(
            select(PaperChunk.id).where(PaperChunk.paper_id == paper.id, PaperChunk.chunk_id == chunk_id)
        ).scalar_one_or_none()
        if exists:
            continue

        session.add(
            PaperChunk(
                paper_id=paper.id,
                chunk_id=chunk_id,
                page_number=int(chunk.get("page_start") or chunk.get("page") or 0),
                section_label=_clean_text(chunk.get("section")),
                char_count=int(chunk.get("char_count") or len(text)),
                text=text,
                embedding=chunk.get("embedding"),
            )
        )
        saved += 1
    if saved:
        session.flush()
    
    return saved


def create_successful_run(session: Session, *, paper: Paper, result: AnalysisResult, config: Any) -> ProcessingRun:
    """Create a processing run row for a successfully completed analysis."""
    try:
        run = ProcessingRun(
            paper_id=paper.id,
            provider=config.provider,
            model_name=config.model,
            summary_depth=config.summary_depth,
            source_detail_level=config.source_detail_level,
            temperature=float(config.temperature),
            max_chunks_per_agent=int(config.max_chunks_per_agent),
            chunk_size=int(config.chunk_size),
            chunk_overlap=int(config.chunk_overlap),
            max_output_tokens=int(config.max_output_tokens),
            use_json_mode=bool(config.use_json_mode),
            custom_questions=config.custom_questions,
            diagnostics=_to_plain_json(result.diagnostics),
            status="success",
            finished_at=datetime.now(timezone.utc),
        )
        session.add(run)
        session.flush()
        return run
    except SQLAlchemyError as exc:
        raise DatabasePersistenceError(f"Failed to create processing run: {exc}") from exc


def save_agent_outputs(session: Session, *, paper: Paper, run: ProcessingRun, result: AnalysisResult) -> None:
    """Save major agent outputs for audit and later reuse."""
    outputs = [
        ("metadata", result.metadata, None),
        ("methodology", result.methodology, None),
        ("findings", result.findings, None),
        ("critical_review", result.critical_review, None),
        ("targeted_extraction", result.targeted_extraction, None),
        ("verification", result.verification, None),
        ("final_synthesis", {}, result.synthesis.final_markdown),
        ("full_analysis_result", result, None),
    ]

    for agent_name, output_json, output_markdown in outputs:
        session.add(
            AgentOutput(
                paper_id=paper.id,
                run_id=run.id,
                agent_name=agent_name,
                output_json=_to_plain_json(output_json),
                output_markdown=output_markdown,
            )
        )


def save_targeted_answers(session: Session, *, paper: Paper, run: ProcessingRun, result: AnalysisResult) -> int:
    """Save targeted answer rows and their detailed source evidence."""
    saved_rows = 0
    for row_order, row in enumerate(result.targeted_extraction.rows, start=1):
        answer = TargetedAnswer(
            paper_id=paper.id,
            run_id=run.id,
            row_order=row_order,
            category_key=_category_key(row.section_or_question),
            section_or_question=row.section_or_question,
            status=row.status,
            answer_bullets=_to_plain_json(row.answer_bullets),
            respective_text_bullets=_to_plain_json(row.respective_text_bullets),
        )
        session.add(answer)
        session.flush()
        saved_rows += 1

        for evidence_order, source_item in enumerate(row.source_evidence, start=1):
            excerpt = _clean_text(source_item.source_excerpt)
            if not excerpt:
                continue

            session.add(
                EvidenceItem(
                    targeted_answer_id=answer.id,
                    paper_id=paper.id,
                    run_id=run.id,
                    evidence_order=evidence_order,
                    page_number=source_item.page or None,
                    chunk_id=_clean_text(source_item.chunk_id),
                    confidence=_clean_text(source_item.confidence),
                    source_excerpt=excerpt,
                    relevance_explanation=_clean_text(source_item.relevance_explanation),
                )
            )
    return saved_rows


def safe_uuid(value: Any) -> uuid.UUID:
    """Validate values returned to the UI as UUIDs."""
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise DatabasePersistenceError(f"Invalid UUID value returned from database: {value}") from exc
