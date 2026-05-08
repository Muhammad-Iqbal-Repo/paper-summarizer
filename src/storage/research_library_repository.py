from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.storage.database import engine


DROP_RESEARCH_LIBRARY_VIEW_SQL = text("DROP VIEW IF EXISTS vw_paper_targeted_answers;")

CREATE_RESEARCH_LIBRARY_VIEW_SQL = text(
    """
    CREATE VIEW vw_paper_targeted_answers AS
    WITH author_agg AS (
        SELECT
            pa.paper_id,
            string_agg(a.full_name, '; ' ORDER BY pa.author_order) AS authors
        FROM paper_authors pa
        LEFT JOIN authors a
            ON a.id = pa.author_id
        GROUP BY pa.paper_id
    ),

    latest_success_run AS (
        SELECT DISTINCT ON (pr.paper_id)
            pr.id AS run_id,
            pr.paper_id,
            pr.provider,
            pr.model_name,
            pr.summary_depth,
            pr.source_detail_level,
            pr.temperature,
            pr.max_chunks_per_agent,
            pr.chunk_size,
            pr.chunk_overlap,
            pr.max_output_tokens,
            pr.use_json_mode,
            pr.custom_questions,
            pr.diagnostics,
            pr.status AS run_status,
            pr.started_at,
            pr.finished_at
        FROM processing_runs pr
        WHERE pr.status = 'success'
        ORDER BY pr.paper_id, pr.started_at DESC NULLS LAST, pr.id DESC
    ),

    evidence_agg AS (
        SELECT
            ei.targeted_answer_id,
            jsonb_agg(
                jsonb_build_object(
                    'evidence_order', ei.evidence_order,
                    'page_number', ei.page_number,
                    'chunk_id', ei.chunk_id,
                    'confidence', ei.confidence,
                    'source_excerpt', ei.source_excerpt,
                    'relevance_explanation', ei.relevance_explanation
                )
                ORDER BY ei.evidence_order NULLS LAST, ei.created_at
            ) AS evidence_items
        FROM evidence_items ei
        GROUP BY ei.targeted_answer_id
    )

    SELECT
        p.id AS paper_id,
        p.paper_hash,
        p.original_filename,
        p.title,
        COALESCE(aa.authors, 'Unknown author') AS authors,
        p.publication_year,
        p.journal_or_source,
        p.doi,
        p.keywords,
        p.file_path,
        p.page_count,
        p.created_at AS paper_created_at,
        p.updated_at AS paper_updated_at,

        lsr.run_id,
        lsr.provider,
        lsr.model_name,
        lsr.summary_depth,
        lsr.source_detail_level,
        lsr.temperature,
        lsr.max_chunks_per_agent,
        lsr.chunk_size,
        lsr.chunk_overlap,
        lsr.max_output_tokens,
        lsr.use_json_mode,
        lsr.custom_questions,
        lsr.diagnostics,
        lsr.run_status,
        lsr.started_at AS analysis_started_at,
        lsr.finished_at AS analysis_finished_at,

        ta.id AS targeted_answer_id,
        ta.row_order,
        ta.category_key,
        ta.section_or_question,
        ta.status,
        ta.answer_bullets,
        ta.respective_text_bullets,
        ta.created_at AS targeted_answer_created_at,

        COALESCE(ea.evidence_items, '[]'::jsonb) AS evidence_items

    FROM papers p

    LEFT JOIN author_agg aa
        ON aa.paper_id = p.id

    LEFT JOIN latest_success_run lsr
        ON lsr.paper_id = p.id

    LEFT JOIN targeted_answers ta
        ON ta.paper_id = p.id
       AND ta.run_id = lsr.run_id

    LEFT JOIN evidence_agg ea
        ON ea.targeted_answer_id = ta.id;
    """
)


CREATE_RESEARCH_LIBRARY_INDEXES_SQL = [
    text("CREATE INDEX IF NOT EXISTS idx_paper_authors_paper_order ON paper_authors (paper_id, author_order);"),
    text("CREATE INDEX IF NOT EXISTS idx_processing_runs_paper_status_started ON processing_runs (paper_id, status, started_at DESC);"),
    text("CREATE INDEX IF NOT EXISTS idx_targeted_answers_paper_run_order ON targeted_answers (paper_id, run_id, row_order);"),
    text("CREATE INDEX IF NOT EXISTS idx_targeted_answers_status ON targeted_answers (status);"),
    text("CREATE INDEX IF NOT EXISTS idx_targeted_answers_category_key ON targeted_answers (category_key);"),
    text("CREATE INDEX IF NOT EXISTS idx_evidence_items_targeted_order ON evidence_items (targeted_answer_id, evidence_order);"),
    text("CREATE INDEX IF NOT EXISTS idx_evidence_items_paper_run ON evidence_items (paper_id, run_id);"),
    text("CREATE INDEX IF NOT EXISTS idx_paper_chunks_paper_chunk ON paper_chunks (paper_id, chunk_id);"),
    text("CREATE INDEX IF NOT EXISTS idx_paper_chunks_paper_page ON paper_chunks (paper_id, page_number);"),
    text("CREATE INDEX IF NOT EXISTS idx_paper_chunks_text_fts ON paper_chunks USING GIN (to_tsvector('simple', COALESCE(text, '')));"),
    text("CREATE INDEX IF NOT EXISTS idx_evidence_items_excerpt_fts ON evidence_items USING GIN (to_tsvector('simple', COALESCE(source_excerpt, '')));"),
]


RESEARCH_PAPERS_QUERY = text(
    """
    SELECT
        paper_id,
        paper_hash,
        original_filename,
        COALESCE(title, original_filename) AS title,
        COALESCE(authors, 'Unknown author') AS authors,
        publication_year,
        journal_or_source,
        doi,
        keywords,
        page_count,
        run_id,
        provider,
        model_name,
        summary_depth,
        source_detail_level,
        max_output_tokens,
        analysis_started_at,
        analysis_finished_at,
        COUNT(targeted_answer_id) AS targeted_answer_count,
        COUNT(*) FILTER (WHERE status = 'found') AS found_count,
        COUNT(*) FILTER (WHERE status = 'partially_found') AS partially_found_count,
        COUNT(*) FILTER (WHERE status = 'not_found') AS not_found_count,
        COUNT(*) FILTER (WHERE jsonb_array_length(COALESCE(evidence_items, '[]'::jsonb)) > 0) AS answers_with_evidence_count,
        COALESCE(SUM(jsonb_array_length(COALESCE(evidence_items, '[]'::jsonb))), 0)::int AS evidence_item_count
    FROM vw_paper_targeted_answers
    WHERE
        (
            CAST(:search_text AS TEXT) IS NULL
            OR COALESCE(original_filename, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(title, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(authors, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(journal_or_source, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(doi, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(keywords::text, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
        )
    GROUP BY
        paper_id,
        paper_hash,
        original_filename,
        title,
        authors,
        publication_year,
        journal_or_source,
        doi,
        keywords,
        page_count,
        run_id,
        provider,
        model_name,
        summary_depth,
        source_detail_level,
        max_output_tokens,
        analysis_started_at,
        analysis_finished_at
    ORDER BY
        analysis_finished_at DESC NULLS LAST,
        original_filename
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


TARGETED_ANSWERS_QUERY = text(
    """
    SELECT
        paper_id,
        run_id,
        targeted_answer_id,
        row_order,
        category_key,
        section_or_question,
        status,
        answer_bullets,
        respective_text_bullets,
        evidence_items,
        targeted_answer_created_at
    FROM vw_paper_targeted_answers
    WHERE
        paper_id = CAST(:paper_id AS UUID)
        AND (
            CAST(:run_id AS UUID) IS NULL
            OR run_id = CAST(:run_id AS UUID)
        )
        AND targeted_answer_id IS NOT NULL
        AND (
            CAST(:status_filter AS TEXT) IS NULL
            OR status = CAST(:status_filter AS TEXT)
        )
        AND (
            CAST(:category_filter AS TEXT) IS NULL
            OR category_key = CAST(:category_filter AS TEXT)
        )
        AND (
            CAST(:answer_search_text AS TEXT) IS NULL
            OR COALESCE(section_or_question, '') ILIKE '%' || CAST(:answer_search_text AS TEXT) || '%'
            OR COALESCE(category_key, '') ILIKE '%' || CAST(:answer_search_text AS TEXT) || '%'
            OR COALESCE(status, '') ILIKE '%' || CAST(:answer_search_text AS TEXT) || '%'
            OR COALESCE(answer_bullets::text, '') ILIKE '%' || CAST(:answer_search_text AS TEXT) || '%'
            OR COALESCE(respective_text_bullets::text, '') ILIKE '%' || CAST(:answer_search_text AS TEXT) || '%'
            OR COALESCE(evidence_items::text, '') ILIKE '%' || CAST(:answer_search_text AS TEXT) || '%'
        )
        AND (
            CAST(:only_with_evidence AS BOOLEAN) IS FALSE
            OR jsonb_array_length(COALESCE(evidence_items, '[]'::jsonb)) > 0
        )
    ORDER BY
        row_order NULLS LAST,
        category_key NULLS LAST,
        targeted_answer_created_at NULLS LAST;
    """
)


RAW_RESEARCH_LIBRARY_QUERY = text(
    """
    SELECT
        original_filename,
        title,
        authors,
        publication_year,
        journal_or_source,
        doi,
        keywords,
        page_count,
        provider,
        model_name,
        source_detail_level,
        max_output_tokens,
        analysis_started_at,
        analysis_finished_at,
        category_key,
        section_or_question,
        status,
        answer_bullets,
        respective_text_bullets,
        evidence_items
    FROM vw_paper_targeted_answers
    WHERE
        (
            CAST(:paper_id AS UUID) IS NULL
            OR paper_id = CAST(:paper_id AS UUID)
        )
        AND (
            CAST(:run_id AS UUID) IS NULL
            OR run_id = CAST(:run_id AS UUID)
        )
        AND (
            CAST(:search_text AS TEXT) IS NULL
            OR COALESCE(original_filename, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(title, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(authors, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(category_key, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(section_or_question, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(answer_bullets::text, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(respective_text_bullets::text, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(evidence_items::text, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
        )
        AND (
            CAST(:status_filter AS TEXT) IS NULL
            OR status = CAST(:status_filter AS TEXT)
        )
        AND (
            CAST(:category_filter AS TEXT) IS NULL
            OR category_key = CAST(:category_filter AS TEXT)
        )
    ORDER BY
        original_filename,
        row_order NULLS LAST,
        category_key NULLS LAST
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


CATEGORY_LIST_QUERY = text(
    """
    SELECT DISTINCT category_key
    FROM targeted_answers
    WHERE category_key IS NOT NULL
      AND (CAST(:paper_id AS UUID) IS NULL OR paper_id = CAST(:paper_id AS UUID))
      AND (CAST(:run_id AS UUID) IS NULL OR run_id = CAST(:run_id AS UUID))
    ORDER BY category_key;
    """
)


EVIDENCE_BROWSER_QUERY = text(
    """
    SELECT
        p.id AS paper_id,
        p.original_filename,
        COALESCE(p.title, p.original_filename) AS title,
        ta.run_id,
        ta.id AS targeted_answer_id,
        ta.row_order,
        ta.category_key,
        ta.section_or_question,
        ta.status,
        ei.evidence_order,
        ei.page_number,
        ei.chunk_id,
        ei.confidence,
        ei.source_excerpt,
        ei.relevance_explanation,
        pc.section_label,
        pc.char_count,
        ei.created_at AS evidence_created_at
    FROM evidence_items ei
    JOIN papers p
        ON p.id = ei.paper_id
    LEFT JOIN targeted_answers ta
        ON ta.id = ei.targeted_answer_id
    LEFT JOIN paper_chunks pc
        ON pc.paper_id = ei.paper_id
       AND pc.chunk_id = ei.chunk_id
    WHERE
        (
            CAST(:paper_id AS UUID) IS NULL
            OR ei.paper_id = CAST(:paper_id AS UUID)
        )
        AND (
            CAST(:run_id AS UUID) IS NULL
            OR ei.run_id = CAST(:run_id AS UUID)
        )
        AND (
            CAST(:status_filter AS TEXT) IS NULL
            OR ta.status = CAST(:status_filter AS TEXT)
        )
        AND (
            CAST(:category_filter AS TEXT) IS NULL
            OR ta.category_key = CAST(:category_filter AS TEXT)
        )
        AND (
            CAST(:confidence_filter AS TEXT) IS NULL
            OR ei.confidence = CAST(:confidence_filter AS TEXT)
        )
        AND (
            CAST(:search_text AS TEXT) IS NULL
            OR COALESCE(ei.source_excerpt, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(ei.relevance_explanation, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(ta.category_key, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(ta.section_or_question, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
            OR COALESCE(pc.section_label, '') ILIKE '%' || CAST(:search_text AS TEXT) || '%'
        )
    ORDER BY
        p.original_filename,
        ta.row_order NULLS LAST,
        ei.evidence_order NULLS LAST,
        ei.page_number NULLS LAST
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


QA_EVIDENCE_CONTEXT_QUERY = text(
    """
    SELECT
        'evidence' AS source_type,
        ei.page_number,
        ei.chunk_id,
        COALESCE(ta.category_key, '') AS category_key,
        COALESCE(ta.section_or_question, '') AS section_or_question,
        COALESCE(ei.confidence, 'medium') AS confidence,
        COALESCE(ei.source_excerpt, '') AS source_text,
        COALESCE(ei.relevance_explanation, '') AS relevance_explanation,
        ts_rank_cd(
            to_tsvector('simple', COALESCE(ei.source_excerpt, '') || ' ' || COALESCE(ei.relevance_explanation, '') || ' ' || COALESCE(ta.section_or_question, '') || ' ' || COALESCE(ta.category_key, '')),
            websearch_to_tsquery('simple', CAST(:question AS TEXT))
        ) AS score
    FROM evidence_items ei
    LEFT JOIN targeted_answers ta
        ON ta.id = ei.targeted_answer_id
    WHERE
        ei.paper_id = CAST(:paper_id AS UUID)
        AND (
            CAST(:run_id AS UUID) IS NULL
            OR ei.run_id = CAST(:run_id AS UUID)
        )
        AND (
            to_tsvector('simple', COALESCE(ei.source_excerpt, '') || ' ' || COALESCE(ei.relevance_explanation, '') || ' ' || COALESCE(ta.section_or_question, '') || ' ' || COALESCE(ta.category_key, ''))
            @@ websearch_to_tsquery('simple', CAST(:question AS TEXT))
            OR COALESCE(ei.source_excerpt, '') ILIKE '%' || CAST(:question AS TEXT) || '%'
            OR COALESCE(ei.relevance_explanation, '') ILIKE '%' || CAST(:question AS TEXT) || '%'
            OR COALESCE(ta.section_or_question, '') ILIKE '%' || CAST(:question AS TEXT) || '%'
            OR COALESCE(ta.category_key, '') ILIKE '%' || CAST(:question AS TEXT) || '%'
        )
    ORDER BY
        score DESC,
        ei.evidence_order NULLS LAST,
        ei.page_number NULLS LAST
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


QA_CHUNK_CONTEXT_QUERY = text(
    """
    SELECT
        'chunk' AS source_type,
        pc.page_number,
        pc.chunk_id,
        COALESCE(pc.section_label, '') AS category_key,
        COALESCE(pc.section_label, '') AS section_or_question,
        'medium' AS confidence,
        COALESCE(pc.text, '') AS source_text,
        'Retrieved from the original paper chunk text.' AS relevance_explanation,
        ts_rank_cd(
            to_tsvector('simple', COALESCE(pc.section_label, '') || ' ' || COALESCE(pc.text, '')),
            websearch_to_tsquery('simple', CAST(:question AS TEXT))
        ) AS score
    FROM paper_chunks pc
    WHERE
        pc.paper_id = CAST(:paper_id AS UUID)
        AND (
            to_tsvector('simple', COALESCE(pc.section_label, '') || ' ' || COALESCE(pc.text, ''))
            @@ websearch_to_tsquery('simple', CAST(:question AS TEXT))
            OR COALESCE(pc.text, '') ILIKE '%' || CAST(:question AS TEXT) || '%'
            OR COALESCE(pc.section_label, '') ILIKE '%' || CAST(:question AS TEXT) || '%'
        )
    ORDER BY
        score DESC,
        pc.page_number NULLS LAST,
        pc.chunk_id
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


PAPER_CHUNKS_FOR_PAPER_QUERY = text(
    """
    SELECT
        'chunk' AS source_type,
        pc.page_number,
        pc.chunk_id,
        COALESCE(pc.section_label, '') AS category_key,
        COALESCE(pc.section_label, '') AS section_or_question,
        'medium' AS confidence,
        COALESCE(pc.text, '') AS source_text,
        'Fallback context from original paper chunks.' AS relevance_explanation,
        0.0 AS score
    FROM paper_chunks pc
    WHERE pc.paper_id = CAST(:paper_id AS UUID)
    ORDER BY pc.page_number NULLS LAST, pc.chunk_id
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


def ensure_research_library_view(*, create_indexes: bool = True) -> None:
    """Create or refresh the reporting view used by the Research Library page."""

    try:
        with engine.begin() as connection:
            connection.execute(DROP_RESEARCH_LIBRARY_VIEW_SQL)
            connection.execute(CREATE_RESEARCH_LIBRARY_VIEW_SQL)

            if create_indexes:
                for stmt in CREATE_RESEARCH_LIBRARY_INDEXES_SQL:
                    connection.execute(stmt)

    except SQLAlchemyError as exc:
        raise RuntimeError(f"Failed to create or refresh research library view: {exc}") from exc


def _read_sql(query, params: dict[str, Any] | None = None) -> pd.DataFrame:
    try:
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
            return pd.read_sql_query(query, connection, params=params or {})
    except Exception as exc:
        engine.dispose()
        raise RuntimeError(f"Database query failed: {exc}") from exc


def load_research_papers(
    *,
    search_text: str | None = None,
    limit_rows: int = 200,
) -> pd.DataFrame:
    """Return one row per paper using the latest successful processing run."""

    cleaned_search = search_text.strip() if search_text else None
    return _read_sql(
        RESEARCH_PAPERS_QUERY,
        {
            "search_text": cleaned_search or None,
            "limit_rows": int(limit_rows),
        },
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
    """Return filtered targeted-answer rows for a selected paper and processing run."""

    cleaned_status = status_filter.strip() if status_filter else None
    cleaned_category = category_filter.strip() if category_filter else None
    cleaned_answer_search = answer_search_text.strip() if answer_search_text else None

    return _read_sql(
        TARGETED_ANSWERS_QUERY,
        {
            "paper_id": str(paper_id),
            "run_id": str(run_id) if run_id else None,
            "status_filter": cleaned_status or None,
            "category_filter": cleaned_category or None,
            "answer_search_text": cleaned_answer_search or None,
            "only_with_evidence": bool(only_with_evidence),
        },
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
    """Return the raw joined reporting view for audit/checking."""

    cleaned_search = search_text.strip() if search_text else None
    cleaned_status = status_filter.strip() if status_filter else None
    cleaned_category = category_filter.strip() if category_filter else None

    return _read_sql(
        RAW_RESEARCH_LIBRARY_QUERY,
        {
            "search_text": cleaned_search or None,
            "status_filter": cleaned_status or None,
            "category_filter": cleaned_category or None,
            "limit_rows": int(limit_rows),
            "paper_id": str(paper_id) if paper_id else None,
            "run_id": str(run_id) if run_id else None,
        },
    )


def load_category_options(
    paper_id: str | None = None,
    run_id: str | None = None,
) -> list[str]:
    """Return existing category_key values for UI filtering.

    Use the lightweight targeted_answers table instead of the reporting view so
    Streamlit Cloud does not time out while rendering the page. If the database
    cancels the query, return an empty filter list rather than crashing the app.
    """

    try:
        df = _read_sql(
            CATEGORY_LIST_QUERY,
            {
                "paper_id": str(paper_id) if paper_id else None,
                "run_id": str(run_id) if run_id else None,
            },
        )
    except RuntimeError:
        return []

    if df.empty or "category_key" not in df.columns:
        return []

    return (
        df["category_key"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
        .tolist()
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
    """Return evidence-item rows for a selected paper or the entire library."""

    return _read_sql(
        EVIDENCE_BROWSER_QUERY,
        {
            "paper_id": str(paper_id) if paper_id else None,
            "run_id": str(run_id) if run_id else None,
            "status_filter": status_filter.strip() if status_filter else None,
            "category_filter": category_filter.strip() if category_filter else None,
            "confidence_filter": confidence_filter.strip() if confidence_filter else None,
            "search_text": search_text.strip() if search_text else None,
            "limit_rows": int(limit_rows),
        },
    )


def load_qa_context_dataframe(
    *,
    paper_id: str,
    run_id: str | None,
    question: str,
    evidence_limit: int = 8,
    chunk_limit: int = 8,
    fallback_chunk_limit: int = 6,
) -> pd.DataFrame:
    """Return evidence/chunk context rows for Ask This Paper.

    The query is lexical and evidence-first. It uses PostgreSQL full-text search
    when possible and ILIKE fallbacks for exact phrase matching.
    """

    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return pd.DataFrame()

    evidence_df = _read_sql(
        QA_EVIDENCE_CONTEXT_QUERY,
        {
            "paper_id": str(paper_id),
            "run_id": str(run_id) if run_id else None,
            "question": cleaned_question,
            "limit_rows": int(evidence_limit),
        },
    )

    chunk_df = _read_sql(
        QA_CHUNK_CONTEXT_QUERY,
        {
            "paper_id": str(paper_id),
            "question": cleaned_question,
            "limit_rows": int(chunk_limit),
        },
    )

    frames = [df for df in (evidence_df, chunk_df) if not df.empty]

    if not frames:
        # Safe fallback: give the model only early chunks, not the whole paper.
        return _read_sql(
            PAPER_CHUNKS_FOR_PAPER_QUERY,
            {
                "paper_id": str(paper_id),
                "limit_rows": int(fallback_chunk_limit),
            },
        )

    combined = pd.concat(frames, ignore_index=True)
    if "score" in combined.columns:
        combined = combined.sort_values(
            by=["score", "source_type", "page_number"],
            ascending=[False, True, True],
            na_position="last",
        )
    return combined.reset_index(drop=True)


def normalize_json_value(value: Any) -> Any:
    """Normalize JSON/JSONB values that may arrive as Python objects or strings."""

    if value is None:
        return None

    if isinstance(value, (list, dict)):
        return value

    if isinstance(value, str):
        stripped = value.strip()

        if not stripped:
            return None

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value

    return value


def as_text_list(value: Any) -> list[str]:
    """Convert JSON/list/string values into a clean list of displayable strings."""

    normalized = normalize_json_value(value)

    if normalized is None:
        return []

    if isinstance(normalized, list):
        items: list[str] = []

        for item in normalized:
            if item is None:
                continue

            if isinstance(item, dict):
                text = (
                    item.get("source_excerpt")
                    or item.get("quote")
                    or item.get("text")
                    or item.get("answer")
                    or item.get("value")
                )

                if text:
                    items.append(str(text).strip())

            else:
                item_text = str(item).strip()
                if item_text:
                    items.append(item_text)

        return items

    if isinstance(normalized, dict):
        return [
            str(value).strip()
            for value in normalized.values()
            if value is not None and str(value).strip()
        ]

    text_value = str(normalized).strip()

    if not text_value:
        return []

    return [text_value]


def as_evidence_items(value: Any) -> list[dict[str, Any]]:
    """Convert evidence JSONB into a list of evidence dictionaries."""

    normalized = normalize_json_value(value)

    if not normalized:
        return []

    if isinstance(normalized, dict):
        normalized = [normalized]

    if not isinstance(normalized, list):
        return []

    output: list[dict[str, Any]] = []

    for item in normalized:
        if isinstance(item, dict):
            output.append(item)
        elif item:
            output.append({"source_excerpt": str(item)})

    return output
