"""Storage queries for cross-paper Q&A over the stored research corpus.

All SQL for the "Ask All Papers" feature lives here so Streamlit pages and
services never need to embed raw SQL.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.storage.database import engine


CREATE_CORPUS_QA_INDEXES_SQL = [
    text("CREATE INDEX IF NOT EXISTS idx_papers_title_trgm ON papers USING GIN (title gin_trgm_ops);"),
    text("CREATE INDEX IF NOT EXISTS idx_papers_filename_trgm ON papers USING GIN (original_filename gin_trgm_ops);"),
    text("CREATE INDEX IF NOT EXISTS idx_paper_chunks_text_fts ON paper_chunks USING GIN (to_tsvector('simple', COALESCE(text, '')));"),
    text("CREATE INDEX IF NOT EXISTS idx_paper_chunks_section_fts ON paper_chunks USING GIN (to_tsvector('simple', COALESCE(section_label, '')));"),
    text("CREATE INDEX IF NOT EXISTS idx_evidence_items_excerpt_fts ON evidence_items USING GIN (to_tsvector('simple', COALESCE(source_excerpt, '')));"),
    text("CREATE INDEX IF NOT EXISTS idx_evidence_items_relevance_fts ON evidence_items USING GIN (to_tsvector('simple', COALESCE(relevance_explanation, '')));"),
    text("CREATE INDEX IF NOT EXISTS idx_evidence_items_paper_run ON evidence_items (paper_id, run_id);"),
    text("CREATE INDEX IF NOT EXISTS idx_targeted_answers_paper_run_order ON targeted_answers (paper_id, run_id, row_order);"),
]

# pg_trgm is optional but useful for title/filename fuzzy search.
CREATE_TRGM_EXTENSION_SQL = text("CREATE EXTENSION IF NOT EXISTS pg_trgm;")


CORPUS_CATEGORY_OPTIONS_QUERY = text(
    """
    SELECT DISTINCT category_key
    FROM targeted_answers
    WHERE category_key IS NOT NULL
    ORDER BY category_key;
    """
)


CORPUS_EVIDENCE_CONTEXT_QUERY = text(
    """
    WITH author_agg AS (
        SELECT
            pa.paper_id,
            string_agg(a.full_name, '; ' ORDER BY pa.author_order) AS authors
        FROM paper_authors pa
        LEFT JOIN authors a ON a.id = pa.author_id
        GROUP BY pa.paper_id
    ),
    latest_success_run AS (
        SELECT DISTINCT ON (pr.paper_id)
            pr.id AS run_id,
            pr.paper_id,
            pr.provider,
            pr.model_name,
            pr.started_at,
            pr.finished_at
        FROM processing_runs pr
        WHERE pr.status = 'success'
        ORDER BY pr.paper_id, pr.started_at DESC NULLS LAST, pr.id DESC
    ),
    evidence_base AS (
        SELECT
            'evidence' AS source_type,
            p.id AS paper_id,
            p.original_filename,
            COALESCE(p.title, p.original_filename) AS title,
            COALESCE(aa.authors, 'Unknown author') AS authors,
            p.publication_year,
            p.journal_or_source,
            p.doi,
            lsr.run_id,
            lsr.provider,
            lsr.model_name,
            ta.id AS targeted_answer_id,
            ta.row_order,
            COALESCE(ta.category_key, '') AS category_key,
            COALESCE(ta.section_or_question, '') AS section_or_question,
            COALESCE(ta.status, '') AS status,
            ei.evidence_order,
            ei.page_number,
            ei.chunk_id,
            COALESCE(ei.confidence, 'medium') AS confidence,
            COALESCE(ei.source_excerpt, '') AS source_text,
            COALESCE(ei.relevance_explanation, '') AS relevance_explanation,
            (
                COALESCE(p.title, '') || ' ' ||
                COALESCE(aa.authors, '') || ' ' ||
                COALESCE(p.keywords::text, '') || ' ' ||
                COALESCE(ta.category_key, '') || ' ' ||
                COALESCE(ta.section_or_question, '') || ' ' ||
                COALESCE(ta.answer_bullets::text, '') || ' ' ||
                COALESCE(ta.respective_text_bullets::text, '') || ' ' ||
                COALESCE(ei.source_excerpt, '') || ' ' ||
                COALESCE(ei.relevance_explanation, '')
            ) AS search_blob
        FROM evidence_items ei
        JOIN papers p ON p.id = ei.paper_id
        LEFT JOIN author_agg aa ON aa.paper_id = p.id
        JOIN latest_success_run lsr ON lsr.paper_id = p.id AND lsr.run_id = ei.run_id
        LEFT JOIN targeted_answers ta ON ta.id = ei.targeted_answer_id
    )
    SELECT
        source_type,
        paper_id,
        original_filename,
        title,
        authors,
        publication_year,
        journal_or_source,
        doi,
        run_id,
        provider,
        model_name,
        targeted_answer_id,
        row_order,
        category_key,
        section_or_question,
        status,
        evidence_order,
        page_number,
        chunk_id,
        confidence,
        source_text,
        relevance_explanation,
        (
            CASE
                WHEN to_tsvector('simple', search_blob) @@ websearch_to_tsquery('simple', CAST(:retrieval_query AS TEXT))
                    THEN ts_rank_cd(to_tsvector('simple', search_blob), websearch_to_tsquery('simple', CAST(:retrieval_query AS TEXT)))
                ELSE 0
            END
            + CASE
                WHEN CAST(:regex_pattern AS TEXT) IS NOT NULL AND search_blob ~* CAST(:regex_pattern AS TEXT)
                    THEN 0.50
                ELSE 0
              END
            + CASE
                WHEN source_text ILIKE '%' || CAST(:fallback_phrase AS TEXT) || '%'
                    THEN 0.25
                ELSE 0
              END
        ) AS score
    FROM evidence_base
    WHERE
        (
            to_tsvector('simple', search_blob) @@ websearch_to_tsquery('simple', CAST(:retrieval_query AS TEXT))
            OR (
                CAST(:regex_pattern AS TEXT) IS NOT NULL
                AND search_blob ~* CAST(:regex_pattern AS TEXT)
            )
            OR source_text ILIKE '%' || CAST(:fallback_phrase AS TEXT) || '%'
            OR relevance_explanation ILIKE '%' || CAST(:fallback_phrase AS TEXT) || '%'
        )
        AND (
            CAST(:paper_search AS TEXT) IS NULL
            OR COALESCE(original_filename, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(title, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(authors, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(journal_or_source, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
        )
        AND (
            CAST(:year_from AS INTEGER) IS NULL
            OR publication_year >= CAST(:year_from AS INTEGER)
        )
        AND (
            CAST(:year_to AS INTEGER) IS NULL
            OR publication_year <= CAST(:year_to AS INTEGER)
        )
        AND (
            CAST(:category_filter AS TEXT) IS NULL
            OR category_key = CAST(:category_filter AS TEXT)
        )
        AND (
            CAST(:status_filter AS TEXT) IS NULL
            OR status = CAST(:status_filter AS TEXT)
        )
    ORDER BY
        score DESC,
        publication_year DESC NULLS LAST,
        title NULLS LAST,
        row_order NULLS LAST,
        evidence_order NULLS LAST
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


CORPUS_CHUNK_CONTEXT_QUERY = text(
    """
    WITH author_agg AS (
        SELECT
            pa.paper_id,
            string_agg(a.full_name, '; ' ORDER BY pa.author_order) AS authors
        FROM paper_authors pa
        LEFT JOIN authors a ON a.id = pa.author_id
        GROUP BY pa.paper_id
    ),
    chunk_base AS (
        SELECT
            'chunk' AS source_type,
            p.id AS paper_id,
            p.original_filename,
            COALESCE(p.title, p.original_filename) AS title,
            COALESCE(aa.authors, 'Unknown author') AS authors,
            p.publication_year,
            p.journal_or_source,
            p.doi,
            NULL::uuid AS run_id,
            NULL::text AS provider,
            NULL::text AS model_name,
            NULL::uuid AS targeted_answer_id,
            NULL::integer AS row_order,
            COALESCE(pc.section_label, '') AS category_key,
            COALESCE(pc.section_label, '') AS section_or_question,
            '' AS status,
            NULL::integer AS evidence_order,
            pc.page_number,
            pc.chunk_id,
            'medium' AS confidence,
            COALESCE(pc.text, '') AS source_text,
            'Retrieved from stored original paper chunk text.' AS relevance_explanation,
            (
                COALESCE(p.title, '') || ' ' ||
                COALESCE(aa.authors, '') || ' ' ||
                COALESCE(p.keywords::text, '') || ' ' ||
                COALESCE(pc.section_label, '') || ' ' ||
                COALESCE(pc.text, '')
            ) AS search_blob
        FROM paper_chunks pc
        JOIN papers p ON p.id = pc.paper_id
        LEFT JOIN author_agg aa ON aa.paper_id = p.id
    )
    SELECT
        source_type,
        paper_id,
        original_filename,
        title,
        authors,
        publication_year,
        journal_or_source,
        doi,
        run_id,
        provider,
        model_name,
        targeted_answer_id,
        row_order,
        category_key,
        section_or_question,
        status,
        evidence_order,
        page_number,
        chunk_id,
        confidence,
        source_text,
        relevance_explanation,
        (
            CASE
                WHEN to_tsvector('simple', search_blob) @@ websearch_to_tsquery('simple', CAST(:retrieval_query AS TEXT))
                    THEN ts_rank_cd(to_tsvector('simple', search_blob), websearch_to_tsquery('simple', CAST(:retrieval_query AS TEXT)))
                ELSE 0
            END
            + CASE
                WHEN CAST(:regex_pattern AS TEXT) IS NOT NULL AND search_blob ~* CAST(:regex_pattern AS TEXT)
                    THEN 0.50
                ELSE 0
              END
            + CASE
                WHEN source_text ILIKE '%' || CAST(:fallback_phrase AS TEXT) || '%'
                    THEN 0.25
                ELSE 0
              END
        ) AS score
    FROM chunk_base
    WHERE
        (
            to_tsvector('simple', search_blob) @@ websearch_to_tsquery('simple', CAST(:retrieval_query AS TEXT))
            OR (
                CAST(:regex_pattern AS TEXT) IS NOT NULL
                AND search_blob ~* CAST(:regex_pattern AS TEXT)
            )
            OR source_text ILIKE '%' || CAST(:fallback_phrase AS TEXT) || '%'
            OR section_or_question ILIKE '%' || CAST(:fallback_phrase AS TEXT) || '%'
        )
        AND (
            CAST(:paper_search AS TEXT) IS NULL
            OR COALESCE(original_filename, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(title, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(authors, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(journal_or_source, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
        )
        AND (
            CAST(:year_from AS INTEGER) IS NULL
            OR publication_year >= CAST(:year_from AS INTEGER)
        )
        AND (
            CAST(:year_to AS INTEGER) IS NULL
            OR publication_year <= CAST(:year_to AS INTEGER)
        )
        AND (
            CAST(:category_filter AS TEXT) IS NULL
            OR category_key = CAST(:category_filter AS TEXT)
        )
    ORDER BY
        score DESC,
        publication_year DESC NULLS LAST,
        title NULLS LAST,
        page_number NULLS LAST,
        chunk_id
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


CORPUS_TABLE_COUNTS_QUERY = text(
    """
    SELECT
        (SELECT COUNT(*) FROM papers) AS paper_count,
        (SELECT COUNT(*) FROM paper_chunks) AS chunk_count,
        (SELECT COUNT(*) FROM evidence_items) AS evidence_count,
        (SELECT COUNT(*) FROM targeted_answers) AS targeted_answer_count;
    """
)


# Semantic vector search across ALL paper_chunks using pgvector cosine similarity.
# :query_embedding must be passed as a string like '[0.1, 0.2, ...]'.
CORPUS_SEMANTIC_CHUNK_QUERY = text(
    """
    WITH author_agg AS (
        SELECT
            pa.paper_id,
            string_agg(a.full_name, '; ' ORDER BY pa.author_order) AS authors
        FROM paper_authors pa
        LEFT JOIN authors a ON a.id = pa.author_id
        GROUP BY pa.paper_id
    )
    SELECT
        'semantic' AS source_type,
        p.id AS paper_id,
        p.original_filename,
        COALESCE(p.title, p.original_filename) AS title,
        COALESCE(aa.authors, 'Unknown author') AS authors,
        p.publication_year,
        p.journal_or_source,
        p.doi,
        NULL::uuid AS run_id,
        NULL::text AS provider,
        NULL::text AS model_name,
        NULL::uuid AS targeted_answer_id,
        NULL::integer AS row_order,
        COALESCE(pc.section_label, '') AS category_key,
        COALESCE(pc.section_label, '') AS section_or_question,
        '' AS status,
        NULL::integer AS evidence_order,
        pc.page_number,
        pc.chunk_id,
        'medium' AS confidence,
        COALESCE(pc.text, '') AS source_text,
        'Retrieved via semantic vector similarity.' AS relevance_explanation,
        (1.0 - (pc.embedding <=> CAST(:query_embedding AS vector))) AS score
    FROM paper_chunks pc
    JOIN papers p ON p.id = pc.paper_id
    LEFT JOIN author_agg aa ON aa.paper_id = p.id
    WHERE
        pc.embedding IS NOT NULL
        AND (
            CAST(:paper_search AS TEXT) IS NULL
            OR COALESCE(p.original_filename, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(p.title, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(aa.authors, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
            OR COALESCE(p.journal_or_source, '') ILIKE '%' || CAST(:paper_search AS TEXT) || '%'
        )
        AND (
            CAST(:year_from AS INTEGER) IS NULL
            OR p.publication_year >= CAST(:year_from AS INTEGER)
        )
        AND (
            CAST(:year_to AS INTEGER) IS NULL
            OR p.publication_year <= CAST(:year_to AS INTEGER)
        )
    ORDER BY
        pc.embedding <=> CAST(:query_embedding AS vector)
    LIMIT CAST(:limit_rows AS INTEGER);
    """
)


def ensure_corpus_qa_indexes() -> None:
    """Create optional indexes/extensions for faster corpus Q&A retrieval."""

    try:
        with engine.begin() as connection:
            # pg_trgm may not be available on every managed PostgreSQL plan. If it
            # fails, the feature can still work with full-text and normal indexes.
            try:
                connection.execute(CREATE_TRGM_EXTENSION_SQL)
            except Exception:
                pass

            for statement in CREATE_CORPUS_QA_INDEXES_SQL:
                try:
                    connection.execute(statement)
                except Exception:
                    # Individual optional indexes should not disable the app.
                    pass
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Failed to prepare corpus Q&A indexes: {exc}") from exc


def _read_sql(query, params: dict[str, Any] | None = None) -> pd.DataFrame:
    try:
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
            return pd.read_sql_query(query, connection, params=params or {})
    except Exception as exc:
        engine.dispose()
        raise RuntimeError(f"Corpus Q&A database query failed: {exc}") from exc


def load_corpus_table_counts() -> dict[str, int]:
    df = _read_sql(CORPUS_TABLE_COUNTS_QUERY)
    if df.empty:
        return {"paper_count": 0, "chunk_count": 0, "evidence_count": 0, "targeted_answer_count": 0}
    row = df.iloc[0].to_dict()
    return {key: int(row.get(key) or 0) for key in row}


def load_corpus_category_options() -> list[str]:
    try:
        df = _read_sql(CORPUS_CATEGORY_OPTIONS_QUERY)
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


def load_corpus_qa_context(
    *,
    question: str,
    retrieval_query: str,
    regex_pattern: str | None,
    fallback_phrase: str | None,
    paper_search: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    category_filter: str | None = None,
    status_filter: str | None = None,
    evidence_limit: int = 24,
    chunk_limit: int = 24,
) -> pd.DataFrame:
    """Retrieve evidence and chunk context across all stored papers.

    `question` remains the original user question for diagnostics. Retrieval uses
    `retrieval_query` and `regex_pattern`, which are cleaned/expanded by the service
    layer so natural questions like "Which papers discuss third-party data?" do not
    require every filler word to appear in the source text.
    """

    cleaned_question = (question or "").strip()
    cleaned_retrieval_query = (retrieval_query or "").strip() or "__unlikely_no_match_term__"
    cleaned_fallback = (fallback_phrase or cleaned_question or "").strip() or "__unlikely_no_match_phrase__"
    cleaned_regex = (regex_pattern or "").strip() or None

    if not cleaned_question:
        return pd.DataFrame()

    base_params: dict[str, Any] = {
        "question": cleaned_question,
        "retrieval_query": cleaned_retrieval_query,
        "regex_pattern": cleaned_regex,
        "fallback_phrase": cleaned_fallback,
        "paper_search": (paper_search or "").strip() or None,
        "year_from": year_from,
        "year_to": year_to,
        "category_filter": (category_filter or "").strip() or None,
        "status_filter": (status_filter or "").strip() or None,
    }

    evidence_df = _read_sql(
        CORPUS_EVIDENCE_CONTEXT_QUERY,
        {**base_params, "limit_rows": int(evidence_limit)},
    )
    chunk_df = _read_sql(
        CORPUS_CHUNK_CONTEXT_QUERY,
        {**base_params, "limit_rows": int(chunk_limit)},
    )

    if evidence_df.empty and chunk_df.empty:
        return pd.DataFrame()

    combined = pd.concat([evidence_df, chunk_df], ignore_index=True)

    if "score" in combined.columns:
        combined["score"] = pd.to_numeric(combined["score"], errors="coerce").fillna(0.0)
        combined = combined.sort_values(
            by=["score", "source_type", "publication_year", "title"],
            ascending=[False, True, False, True],
            na_position="last",
        )

    # Avoid overwhelming the answer generator with many near-duplicate rows.
    dedupe_columns = ["paper_id", "source_type", "chunk_id", "source_text"]
    existing_columns = [column for column in dedupe_columns if column in combined.columns]
    if existing_columns:
        combined = combined.drop_duplicates(subset=existing_columns)

    return combined.reset_index(drop=True)


def load_corpus_semantic_chunks(
    *,
    query_embedding: list[float],
    paper_search: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    limit_rows: int = 20,
) -> pd.DataFrame:
    """Retrieve the most semantically similar chunks across all papers using pgvector."""
    # Convert the embedding list to a pgvector-compatible string: '[0.1, 0.2, ...]'
    emb_str = "[" + ",".join(str(v) for v in query_embedding) + "]"

    return _read_sql(
        CORPUS_SEMANTIC_CHUNK_QUERY,
        {
            "query_embedding": emb_str,
            "paper_search": (paper_search or "").strip() or None,
            "year_from": year_from,
            "year_to": year_to,
            "limit_rows": int(limit_rows),
        },
    )
