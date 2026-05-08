"""Service layer for cross-paper Q&A over all stored papers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.agents import run_corpus_qa_agent, run_query_router_agent
from src.config import RuntimeConfig
from src.llm_client import LLMClient
from src.models import QueryRouterResult
from src.storage import corpus_qa_repository as repo


@dataclass(frozen=True)
class CorpusRetrievalPlan:
    retrieval_query: str
    fallback_phrase: str
    regex_pattern: str | None
    search_terms: list[str]


@dataclass(frozen=True)
class CorpusQAResult:
    answer_markdown: str
    context_df: pd.DataFrame
    paper_count: int
    evidence_count: int
    chunk_count: int
    retrieval_debug: dict[str, Any] = field(default_factory=dict)


def ensure_corpus_qa_ready() -> None:
    repo.ensure_corpus_qa_indexes()


def load_corpus_category_options() -> list[str]:
    return repo.load_corpus_category_options()


def load_corpus_table_counts() -> dict[str, int]:
    return repo.load_corpus_table_counts()


def _safe_text(value: Any, fallback: str = "Not stated") -> str:
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except Exception:
        pass
    text = str(value).strip()
    return text if text else fallback


def build_corpus_retrieval_plan(router_result: QueryRouterResult, original_question: str) -> CorpusRetrievalPlan:
    """Convert the LLM router's chosen search terms into a database query plan.

    PostgreSQL full-text search requires a query string. We join the LLM's terms with OR.
    We also build a regex fallback from the terms.
    """
    terms = [term.strip() for term in router_result.search_terms if term.strip()]
    if not terms:
        terms = [original_question]

    fts_terms = terms[:14]
    retrieval_query = " OR ".join(f'"{term}"' if " " in term else term for term in fts_terms)
    if not retrieval_query:
        retrieval_query = "__unlikely_no_match_term__"

    regex_terms = terms[:28]
    regex_pattern = None
    if regex_terms:
        regex_fragments: list[str] = []
        for term in regex_terms:
            escaped = re.escape(term)
            escaped = escaped.replace(r"\ ", r"[\s\-]+")
            escaped = escaped.replace(r"\-", r"[\s\-]+")
            regex_fragments.append(escaped)
        regex_pattern = "(" + "|".join(regex_fragments) + ")"

    fallback_phrase = terms[0] if terms else original_question

    return CorpusRetrievalPlan(
        retrieval_query=retrieval_query,
        fallback_phrase=fallback_phrase,
        regex_pattern=regex_pattern,
        search_terms=terms,
    )


def build_corpus_summary(context_df: pd.DataFrame) -> str:
    if context_df.empty:
        return "No retrieved source context."

    paper_count = context_df["paper_id"].nunique() if "paper_id" in context_df.columns else 0
    evidence_count = int((context_df.get("source_type") == "evidence").sum()) if "source_type" in context_df.columns else 0
    chunk_count = int((context_df.get("source_type") == "chunk").sum()) if "source_type" in context_df.columns else 0

    titles: list[str] = []
    for _, row in context_df.drop_duplicates(subset=["paper_id"]).head(12).iterrows():
        title = _safe_text(row.get("title"), _safe_text(row.get("original_filename")))
        authors = _safe_text(row.get("authors"), "Unknown author")
        year = _safe_text(row.get("publication_year"), "n.d.")
        titles.append(f"- {title} — {authors} ({year})")

    return "\n".join(
        [
            f"Retrieved sources from {paper_count} paper(s).",
            f"Evidence rows: {evidence_count}.",
            f"Chunk rows: {chunk_count}.",
            "Papers represented:",
            *titles,
        ]
    )


def format_context_for_corpus_qa(
    context_df: pd.DataFrame,
    *,
    max_sources: int = 36,
    max_chars_per_source: int = 1600,
) -> str:
    if context_df.empty:
        return "No source context was retrieved."

    lines: list[str] = []
    limited = context_df.head(max_sources)

    for source_index, (_, row) in enumerate(limited.iterrows(), start=1):
        source_text = _safe_text(row.get("source_text"), "")
        if len(source_text) > max_chars_per_source:
            source_text = source_text[:max_chars_per_source].rstrip() + " ... [truncated]"

        lines.append(
            f"""
[Source {source_index}]
source_type: {_safe_text(row.get('source_type'))}
paper_title: {_safe_text(row.get('title'), _safe_text(row.get('original_filename')))}
authors: {_safe_text(row.get('authors'), 'Unknown author')}
year: {_safe_text(row.get('publication_year'), 'n.d.')}
journal_or_source: {_safe_text(row.get('journal_or_source'))}
category_or_section: {_safe_text(row.get('category_key'))}
question_or_section: {_safe_text(row.get('section_or_question'))}
status: {_safe_text(row.get('status'), '')}
page: {_safe_text(row.get('page_number'))}
chunk_id: {_safe_text(row.get('chunk_id'))}
confidence: {_safe_text(row.get('confidence'))}
retrieval_score: {_safe_text(row.get('score'), '0')}
source_text:
{source_text}
relevance_note:
{_safe_text(row.get('relevance_explanation'), '')}
""".strip()
        )

    return "\n\n".join(lines)


def answer_question_across_corpus(
    *,
    config: RuntimeConfig,
    question: str,
    paper_search: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    category_filter: str | None = None,
    status_filter: str | None = None,
    evidence_limit: int = 24,
    chunk_limit: int = 24,
    max_sources_for_answer: int = 36,
    embedding_config: RuntimeConfig | None = None,
    **_: Any,
) -> CorpusQAResult:
    """Answer a question across all stored papers using retrieved context only."""

    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question is required.")

    llm = LLMClient(config)
    
    # 1. Ask the Query Router Agent for the best retrieval strategy and keywords
    router_result = run_query_router_agent(llm, cleaned_question)
    
    # 2. Adjust limits based on the router's chosen strategy
    effective_evidence_limit = evidence_limit if router_result.search_strategy in ("evidence_only", "both") else 0
    # Always retrieve stored chunks when a chunk limit is provided.
    # The router can still reduce evidence retrieval, but Q&A should remain grounded
    # in the raw chunked document text stored in paper_chunks.
    effective_chunk_limit = chunk_limit

    # 3. Build SQL plan using the LLM's chosen terms
    plan = build_corpus_retrieval_plan(router_result, cleaned_question)

    table_counts = repo.load_corpus_table_counts()

    context_df = repo.load_corpus_qa_context(
        question=cleaned_question,
        retrieval_query=plan.retrieval_query,
        regex_pattern=plan.regex_pattern,
        fallback_phrase=plan.fallback_phrase,
        paper_search=paper_search,
        year_from=year_from,
        year_to=year_to,
        category_filter=category_filter,
        status_filter=status_filter,
        evidence_limit=effective_evidence_limit,
        chunk_limit=effective_chunk_limit,
    )

    paper_count = context_df["paper_id"].nunique() if not context_df.empty and "paper_id" in context_df.columns else 0
    evidence_count = int((context_df.get("source_type") == "evidence").sum()) if not context_df.empty and "source_type" in context_df.columns else 0
    chunk_count = int((context_df.get("source_type") == "chunk").sum()) if not context_df.empty and "source_type" in context_df.columns else 0

    retrieval_debug = {
        "router_strategy": router_result.search_strategy,
        "router_terms": router_result.search_terms,
        "router_reasoning": router_result.reasoning,
        "sql_query": plan.retrieval_query,
        "sql_fallback": plan.fallback_phrase,
        "database_papers": table_counts.get("paper_count", 0),
        "database_chunks_total": table_counts.get("chunk_count", 0),
        "database_evidence_total": table_counts.get("evidence_count", 0),
        "chunk_retrieval_limit": effective_chunk_limit,
        "evidence_retrieval_limit": effective_evidence_limit,
        "chunk_source_table": "paper_chunks",
    }

    if context_df.empty:
        counts = table_counts
        empty_result = CorpusQAResult(
            answer_markdown=(
                "### Direct answer\n"
                "I could not find enough stored evidence or paper chunks to answer this question across the current library.\n\n"
                "### Retrieval diagnostics\n"
                f"- Papers in database: {counts.get('paper_count', 0)}\n"
                f"- Stored chunks: {counts.get('chunk_count', 0)}\n"
                f"- Stored evidence rows: {counts.get('evidence_count', 0)}\n"
                f"- Retrieval query used: `{plan.retrieval_query}`\n"
                f"- Search terms used: {', '.join(plan.search_terms[:12]) if plan.search_terms else 'none'}\n\n"
                "### What to try next\n"
                "- Use a shorter concept query, e.g. `third-party data`, `tax authority`, `record linkage`, or `asimetri informasi`.\n"
                "- Remove restrictive filters such as category/status/year.\n"
                "- Make sure the papers were processed with `Save analysis to PostgreSQL` enabled.\n"
                "- Open Research Library and confirm that chunks/evidence exist for the papers."
            ),
            context_df=context_df,
            paper_count=0,
            evidence_count=0,
            chunk_count=0,
            retrieval_debug=retrieval_debug,
        )
    else:
        empty_result = None

    # ── Semantic vector search (pgvector) ──────────────────────────────────
    semantic_df = pd.DataFrame()
    if embedding_config:
        try:
            emb_llm = LLMClient(embedding_config)
            question_vectors = emb_llm.embed_texts([cleaned_question])
            if question_vectors and question_vectors[0]:
                semantic_df = repo.load_corpus_semantic_chunks(
                    query_embedding=question_vectors[0],
                    paper_search=paper_search,
                    year_from=year_from,
                    year_to=year_to,
                    limit_rows=chunk_limit or 20,
                )
                retrieval_debug["semantic_chunks_found"] = len(semantic_df)
        except Exception as sem_exc:
            retrieval_debug["semantic_error"] = str(sem_exc)

    # Merge FTS + semantic results
    if not semantic_df.empty:
        context_df = pd.concat([context_df, semantic_df], ignore_index=True)
        # Re-deduplicate after merge
        dedupe_cols = ["paper_id", "source_type", "chunk_id", "source_text"]
        existing_cols = [c for c in dedupe_cols if c in context_df.columns]
        if existing_cols:
            context_df = context_df.drop_duplicates(subset=existing_cols)
        if "score" in context_df.columns:
            context_df["score"] = pd.to_numeric(context_df["score"], errors="coerce").fillna(0.0)
            context_df = context_df.sort_values(by="score", ascending=False).reset_index(drop=True)

    # Recount after merge
    paper_count = context_df["paper_id"].nunique() if not context_df.empty and "paper_id" in context_df.columns else 0
    evidence_count = int((context_df.get("source_type") == "evidence").sum()) if not context_df.empty and "source_type" in context_df.columns else 0
    chunk_count = int(((context_df.get("source_type") == "chunk") | (context_df.get("source_type") == "semantic")).sum()) if not context_df.empty and "source_type" in context_df.columns else 0

    if context_df.empty and empty_result is not None:
        return empty_result

    context_text = format_context_for_corpus_qa(
        context_df,
        max_sources=max_sources_for_answer,
    )
    corpus_summary = build_corpus_summary(context_df)

    answer = run_corpus_qa_agent(
        llm,
        question=cleaned_question,
        corpus_summary=corpus_summary,
        context_text=context_text,
    )

    return CorpusQAResult(
        answer_markdown=answer,
        context_df=context_df,
        paper_count=paper_count,
        evidence_count=evidence_count,
        chunk_count=chunk_count,
        retrieval_debug=retrieval_debug,
    )
