from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from src.storage.database import engine


PAPER_TARGETED_ANSWERS_QUERY = text(
    """
    SELECT
        original_filename,
        title,
        authors,
        publication_year,
        journal_or_source,
        keywords,
        category_key,
        section_or_question,
        status,
        answer_bullets,
        respective_text_bullets,
        evidence_items
    FROM vw_paper_targeted_answers
    WHERE
        (:search_text IS NULL OR
            original_filename ILIKE '%' || :search_text || '%' OR
            title ILIKE '%' || :search_text || '%' OR
            authors ILIKE '%' || :search_text || '%' OR
            category_key ILIKE '%' || :search_text || '%' OR
            section_or_question ILIKE '%' || :search_text || '%'
        )
        AND (:status_filter IS NULL OR status = :status_filter)
        AND (:category_filter IS NULL OR category_key = :category_filter)
    ORDER BY
        original_filename,
        category_key
    LIMIT :limit_rows
    """
)


def load_paper_targeted_answers(
    *,
    search_text: str | None = None,
    status_filter: str | None = None,
    category_filter: str | None = None,
    limit_rows: int = 1000,
) -> pd.DataFrame:
    cleaned_search = search_text.strip() if search_text else None
    cleaned_status = status_filter.strip() if status_filter else None
    cleaned_category = category_filter.strip() if category_filter else None

    with engine.connect() as connection:
        return pd.read_sql_query(
            PAPER_TARGETED_ANSWERS_QUERY,
            connection,
            params={
                "search_text": cleaned_search or None,
                "status_filter": cleaned_status or None,
                "category_filter": cleaned_category or None,
                "limit_rows": int(limit_rows),
            },
        )