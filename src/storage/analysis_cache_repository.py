"""Database-backed cache helpers for completed paper analyses.

This module contains SQL-only cache lookup logic. It reads previously saved
`full_analysis_result` agent outputs so the Streamlit UI can avoid duplicate API
calls when the same paper is processed again with the same configuration.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.models import AnalysisResult
from src.runtime_constants import PIPELINE_PROMPT_VERSION
from src.storage.database import engine


LOAD_CACHED_ANALYSIS_QUERY = text(
    """
    SELECT
        ao.output_json AS output_json,
        pr.id AS run_id,
        p.id AS paper_id,
        pr.finished_at AS finished_at
    FROM papers p
    JOIN processing_runs pr
        ON pr.paper_id = p.id
    JOIN agent_outputs ao
        ON ao.run_id = pr.id
       AND ao.agent_name = 'full_analysis_result'
    WHERE
        p.paper_hash = CAST(:paper_hash AS TEXT)
        AND pr.status = 'success'
        AND pr.provider = CAST(:provider AS TEXT)
        AND pr.model_name = CAST(:model_name AS TEXT)
        AND pr.summary_depth = CAST(:summary_depth AS TEXT)
        AND pr.source_detail_level = CAST(:source_detail_level AS TEXT)
        AND ABS(pr.temperature - CAST(:temperature AS FLOAT)) < 0.000001
        AND pr.max_chunks_per_agent = CAST(:max_chunks_per_agent AS INTEGER)
        AND pr.chunk_size = CAST(:chunk_size AS INTEGER)
        AND pr.chunk_overlap = CAST(:chunk_overlap AS INTEGER)
        AND pr.max_output_tokens = CAST(:max_output_tokens AS INTEGER)
        AND pr.use_json_mode = CAST(:use_json_mode AS BOOLEAN)
        AND COALESCE(pr.custom_questions, '') = CAST(:custom_questions AS TEXT)
        AND COALESCE(pr.diagnostics->>'prompt_version', '') = CAST(:prompt_version AS TEXT)
    ORDER BY pr.finished_at DESC NULLS LAST, pr.started_at DESC NULLS LAST, pr.id DESC
    LIMIT 1
    """
)


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    return getattr(config, name, default)


def load_cached_analysis_result(
    *,
    paper_hash: str,
    config: Any,
    prompt_version: str = PIPELINE_PROMPT_VERSION,
) -> tuple[AnalysisResult, dict[str, str]] | None:
    """Return a cached AnalysisResult when an identical successful run exists.

    Returns None when no cache hit exists or when the saved payload cannot be
    validated against the current AnalysisResult schema.
    """

    params = {
        "paper_hash": paper_hash,
        "provider": _config_value(config, "provider", ""),
        "model_name": _config_value(config, "model", ""),
        "summary_depth": _config_value(config, "summary_depth", ""),
        "source_detail_level": _config_value(config, "source_detail_level", ""),
        "temperature": float(_config_value(config, "temperature", 0.1)),
        "max_chunks_per_agent": int(_config_value(config, "max_chunks_per_agent", 0)),
        "chunk_size": int(_config_value(config, "chunk_size", 0)),
        "chunk_overlap": int(_config_value(config, "chunk_overlap", 0)),
        "max_output_tokens": int(_config_value(config, "max_output_tokens", 0)),
        "use_json_mode": bool(_config_value(config, "use_json_mode", True)),
        "custom_questions": str(_config_value(config, "custom_questions", "") or ""),
        "prompt_version": prompt_version,
    }

    try:
        with engine.connect() as connection:
            row = connection.execute(LOAD_CACHED_ANALYSIS_QUERY, params).mappings().first()
    except SQLAlchemyError:
        # Cache lookup should never prevent a normal analysis run.
        return None

    if not row:
        return None

    payload = row.get("output_json")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return None

    if not isinstance(payload, dict):
        return None

    try:
        result = AnalysisResult.model_validate(payload)
    except Exception:
        return None

    result.diagnostics["from_database_cache"] = True
    result.diagnostics["cached_run_id"] = str(row.get("run_id"))
    result.diagnostics["cached_paper_id"] = str(row.get("paper_id"))
    result.diagnostics["cache_prompt_version"] = prompt_version

    return result, {
        "paper_id": str(row.get("paper_id")),
        "run_id": str(row.get("run_id")),
        "finished_at": str(row.get("finished_at")),
    }
