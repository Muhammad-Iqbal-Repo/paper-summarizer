"""Sequential batch-processing service for uploaded PDF files.

This module owns orchestration for single/multiple/folder PDF processing.
It deliberately contains no Streamlit UI code. The UI passes callbacks for
status/progress messages.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable
from typing import Any

from src.exceptions import AppError, DatabasePersistenceError
from src.pdf_parser import compute_sha256
from src.pipeline import analyze_paper
from src.runtime_constants import PIPELINE_PROMPT_VERSION

StatusCallback = Callable[[str], None]
OverallProgressCallback = Callable[[int, int], None]


def _get_uploaded_filename(uploaded_file: Any, index: int) -> str:
    return str(getattr(uploaded_file, "name", f"paper_{index}.pdf"))


def _get_uploaded_bytes(uploaded_file: Any) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()

    if hasattr(uploaded_file, "read"):
        return uploaded_file.read()

    raise ValueError("Uploaded file object does not provide getvalue() or read().")


def _new_batch_record(filename: str) -> dict[str, Any]:
    return {
        "filename": filename,
        "status": "failed",
        "result": None,
        "error": "",
        "persistence_summary": None,
        "persistence_error": None,
        "from_cache": False,
    }


def run_sequential_batch(
    *,
    uploaded_files: Iterable[Any],
    config: Any,
    status_callback: StatusCallback | None = None,
    overall_progress_callback: OverallProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Process uploaded PDFs sequentially using the same RuntimeConfig.

    If one file fails, the function records the error and continues with the
    next file. This keeps batch processing safe for API rate limits and easier
    to debug than parallel execution.
    """

    files = list(uploaded_files or [])
    total_files = len(files)
    batch_records: list[dict[str, Any]] = []

    def emit(message: str) -> None:
        if status_callback:
            status_callback(message)

    for index, uploaded_file in enumerate(files, start=1):
        filename = _get_uploaded_filename(uploaded_file, index)
        emit(f"[{index}/{total_files}] Starting: {filename}")

        record = _new_batch_record(filename)

        try:
            pdf_bytes = _get_uploaded_bytes(uploaded_file)

            use_database_cache = bool(getattr(config, "use_database_cache", True))
            persist_to_database = bool(getattr(config, "persist_to_database", False))

            if persist_to_database and use_database_cache:
                try:
                    from src.storage.analysis_cache_repository import load_cached_analysis_result

                    paper_hash = compute_sha256(pdf_bytes)
                    cached = load_cached_analysis_result(
                        paper_hash=paper_hash,
                        config=config,
                        prompt_version=PIPELINE_PROMPT_VERSION,
                    )
                    if cached is not None:
                        cached_result, cache_summary = cached
                        record["result"] = cached_result
                        record["status"] = "success"
                        record["from_cache"] = True
                        record["persistence_summary"] = cache_summary
                        emit(
                            f"[{index}/{total_files}] Cache hit: reused stored result for {filename} "
                            f"(run_id={cache_summary.get('run_id')})."
                        )
                        batch_records.append(record)
                        if overall_progress_callback:
                            overall_progress_callback(index, total_files)
                        continue
                except Exception as cache_exc:
                    # Cache lookup is an optimization. Continue with a normal run if it fails.
                    emit(f"[{index}/{total_files}] Cache lookup skipped for {filename}: {cache_exc}")

            def progress_callback(message: str, *, _filename: str = filename, _index: int = index) -> None:
                emit(f"[{_index}/{total_files}] {_filename}: {message}")

            result = analyze_paper(
                uploaded_bytes=pdf_bytes,
                filename=filename,
                config=config,
                progress_callback=progress_callback,
            )

            record["result"] = result
            record["status"] = "success"
            emit(f"[{index}/{total_files}] Analysis complete: {filename}")

            if persist_to_database:
                emit(f"[{index}/{total_files}] Saving to PostgreSQL: {filename}")
                try:
                    from src.storage.persistence import persist_analysis_result

                    persistence_summary = persist_analysis_result(
                        result=result,
                        config=config,
                        uploaded_bytes=pdf_bytes,
                        original_filename=filename,
                    )
                    record["persistence_summary"] = persistence_summary
                    emit(
                        f"[{index}/{total_files}] DB chunk check: "
                        f"found {persistence_summary.get('chunks_found', 0)} chunk(s) in pipeline output; "
                        f"inserted {persistence_summary.get('chunks_saved', 0)} new chunk(s); "
                        f"database now has {persistence_summary.get('chunks_total_for_paper', 0)} chunk(s) for this paper."
                    )
                    if int(persistence_summary.get("chunks_total_for_paper", 0) or 0) > 0:
                        emit(f"[{index}/{total_files}] Chunks are stored and ready for Q&A retrieval.")
                    else:
                        emit(f"[{index}/{total_files}] No chunks were stored. Q&A will not have chunk context for this paper.")
                    emit(
                        f"[{index}/{total_files}] Saved to PostgreSQL "
                        f"(paper_id={persistence_summary['paper_id']}, run_id={persistence_summary['run_id']})."
                    )
                except DatabasePersistenceError as db_exc:
                    record["persistence_error"] = str(db_exc)
                    emit(f"[{index}/{total_files}] Database save failed for {filename}: {db_exc}")

        except AppError as exc:
            record["error"] = str(exc)
            emit(f"[{index}/{total_files}] Failed: {filename} — {exc}")
        except Exception as exc:  # Keep batch running even if a single PDF has an unexpected failure.
            record["error"] = f"Unexpected error: {exc}\n\n{traceback.format_exc()}"
            emit(f"[{index}/{total_files}] Unexpected failure: {filename} — {exc}")

        batch_records.append(record)

        if overall_progress_callback:
            overall_progress_callback(index, total_files)

    return batch_records
