"""High-level PostgreSQL persistence workflow for completed analyses."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError, StatementError

from src.exceptions import DatabasePersistenceError
from src.models import AnalysisResult, ParsedPaper
from src.storage.database import db_session
from src.storage.models import Paper, ProcessingRun
from src.storage.repository import (
    count_chunks_for_paper,
    create_successful_run,
    save_agent_outputs,
    save_chunks,
    save_targeted_answers,
    upsert_paper,
)


_STORAGE_DIR = Path("data") / "uploaded_papers"


def _safe_filename(filename: str) -> str:
    """Return a filesystem-safe filename."""
    safe = "".join(ch if ch.isalnum() or ch in {".", "-", "_"} else "_" for ch in filename.strip())
    return safe or "uploaded_paper.pdf"


def _save_pdf_file(*, paper_hash: str, original_filename: str, uploaded_bytes: bytes) -> str:
    """Save uploaded PDF bytes to local disk and return the path."""
    try:
        _STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(original_filename).suffix.lower() or ".pdf"
        path = _STORAGE_DIR / f"{paper_hash}_{_safe_filename(Path(original_filename).stem)}{suffix}"
        path.write_bytes(uploaded_bytes)
        return str(path)
    except OSError as exc:
        raise DatabasePersistenceError(f"Failed to save uploaded PDF file: {exc}") from exc


def _load_debug_chunks(result: AnalysisResult) -> tuple[list[dict[str, Any]], str | None]:
    """Load chunk JSON created by the pipeline debug output.

    Supports both fresh results and fully cached analysis results. Cached
    results may not carry the newest debug folder unless pipeline.py injects it,
    so this loader also falls back to outputs/{paper_hash}.
    """
    folders_to_try: list[Path] = []

    debug_folder = result.diagnostics.get("debug_output_folder")
    if debug_folder:
        folders_to_try.append(Path(str(debug_folder)))

    paper_hash = result.diagnostics.get("paper_hash") or result.paper_hash
    if paper_hash:
        fallback_folder = Path("outputs") / str(paper_hash)
        if fallback_folder not in folders_to_try:
            folders_to_try.append(fallback_folder)

    for folder_path in folders_to_try:
        if not folder_path.exists():
            continue

        candidate_paths = [folder_path / "chunks.json", *sorted(folder_path.glob("chunks_*.json"))]
        chunk_path = next((path for path in candidate_paths if path.exists()), None)

        if chunk_path is None:
            continue

        try:
            return json.loads(chunk_path.read_text(encoding="utf-8")), str(chunk_path)
        except (OSError, json.JSONDecodeError) as exc:
            raise DatabasePersistenceError(
                f"Failed to read {chunk_path.name} for database storage: {exc}"
            ) from exc

    return [], None


def _chunks_payload_from_parsed(parsed: ParsedPaper) -> list[dict[str, Any]]:
    """Convert ParsedPaper chunks into the same payload shape used by chunks.json."""
    return [
        {
            "chunk_id": c.chunk_id,
            "page": c.page,
            "page_start": c.page_start or c.page,
            "page_end": c.page_end or c.page,
            "section": c.section,
            "section_heading": getattr(c, "section_heading", "not stated"),
            "chunk_index": getattr(c, "chunk_index", 0),
            "char_count": c.char_count,
            "text": c.text,
            "embedding": c.embedding,
        }
        for c in parsed.chunks
    ]


def persist_parsed_chunks(
    *,
    parsed: ParsedPaper,
    config: Any,
    uploaded_bytes: bytes,
    original_filename: str,
    error_message: str | None = None,
) -> dict[str, str | int]:
    """Persist parsed chunks even when the LLM analysis fails.

    This keeps the Q&A feature usable because it can retrieve from paper_chunks
    as soon as PDF parsing/chunking succeeds, independent of specialist-agent
    success.
    """
    try:
        file_path = _save_pdf_file(
            paper_hash=parsed.paper_hash,
            original_filename=original_filename,
            uploaded_bytes=uploaded_bytes,
        )
        chunks_payload = _chunks_payload_from_parsed(parsed)

        with db_session() as session:
            paper = session.query(Paper).filter(Paper.paper_hash == parsed.paper_hash).one_or_none()
            if paper is None:
                paper = Paper(
                    paper_hash=parsed.paper_hash,
                    original_filename=original_filename,
                    title=Path(original_filename).stem,
                    keywords=[],
                    file_path=file_path,
                    page_count=parsed.page_count,
                )
                session.add(paper)
                session.flush()
            else:
                paper.original_filename = original_filename or paper.original_filename
                paper.file_path = file_path or paper.file_path
                paper.page_count = parsed.page_count or paper.page_count
                if not paper.title:
                    paper.title = Path(original_filename).stem
                session.flush()

            chunks_found = len(chunks_payload)
            chunks_saved = save_chunks(session, paper=paper, chunks_payload=chunks_payload)
            chunks_total_for_paper = count_chunks_for_paper(session, paper=paper)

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
                diagnostics={
                    "chunk_count": len(parsed.chunks),
                    "debug_output_folder": str(Path("outputs") / parsed.paper_hash),
                    "partial_chunk_persistence": True,
                },
                status="failed_after_chunking" if error_message else "chunks_only",
                error_message=(error_message or "")[:5000] or None,
            )
            session.add(run)
            session.flush()

            return {
                "paper_id": str(paper.id),
                "run_id": str(run.id),
                "chunks_found": chunks_found,
                "chunks_saved": chunks_saved,
                "chunks_total_for_paper": chunks_total_for_paper,
                "chunks_source_path": "parsed_pdf_memory",
            }

    except DatabasePersistenceError:
        raise
    except OperationalError as exc:
        raise DatabasePersistenceError(f"Database connection failed while saving parsed chunks: {exc}") from exc
    except IntegrityError as exc:
        raise DatabasePersistenceError(f"Database integrity error while saving parsed chunks: {exc}") from exc
    except StatementError as exc:
        raise DatabasePersistenceError(f"Database statement error while saving parsed chunks: {exc}") from exc
    except SQLAlchemyError as exc:
        raise DatabasePersistenceError(f"SQLAlchemy error while saving parsed chunks: {exc}") from exc
    except Exception as exc:
        raise DatabasePersistenceError(f"Unexpected error while saving parsed chunks: {exc}") from exc


def persist_analysis_result(
    *,
    result: AnalysisResult,
    config: Any,
    uploaded_bytes: bytes,
    original_filename: str,
) -> dict[str, str | int]:
    """Persist a completed analysis result into PostgreSQL.

    The function is intentionally called after the analysis succeeds. If database
    persistence fails, the Streamlit UI can still show the completed analysis and
    report the database error separately.
    """
    try:
        file_path = _save_pdf_file(
            paper_hash=result.paper_hash,
            original_filename=original_filename,
            uploaded_bytes=uploaded_bytes,
        )
        chunks_payload, chunks_source_path = _load_debug_chunks(result)

        with db_session() as session:
            paper = upsert_paper(
                session,
                result=result,
                original_filename=original_filename,
                file_path=file_path,
            )
            chunks_found = len(chunks_payload)
            chunks_saved = save_chunks(session, paper=paper, chunks_payload=chunks_payload)
            chunks_total_for_paper = count_chunks_for_paper(session, paper=paper)
            run = create_successful_run(session, paper=paper, result=result, config=config)
            save_agent_outputs(session, paper=paper, run=run, result=result)
            targeted_rows_saved = save_targeted_answers(session, paper=paper, run=run, result=result)

            return {
                "paper_id": str(paper.id),
                "run_id": str(run.id),
                "chunks_found": chunks_found,
                "chunks_saved": chunks_saved,
                "chunks_total_for_paper": chunks_total_for_paper,
                "chunks_source_path": chunks_source_path or "",
                "targeted_rows_saved": targeted_rows_saved,
            }

    except DatabasePersistenceError:
        raise
    except OperationalError as exc:
        raise DatabasePersistenceError(f"Database connection failed while saving analysis: {exc}") from exc
    except IntegrityError as exc:
        raise DatabasePersistenceError(f"Database integrity error while saving analysis: {exc}") from exc
    except StatementError as exc:
        raise DatabasePersistenceError(f"Database statement error while saving analysis: {exc}") from exc
    except SQLAlchemyError as exc:
        raise DatabasePersistenceError(f"SQLAlchemy error while saving analysis: {exc}") from exc
    except Exception as exc:
        raise DatabasePersistenceError(f"Unexpected error while saving analysis to PostgreSQL: {exc}") from exc
