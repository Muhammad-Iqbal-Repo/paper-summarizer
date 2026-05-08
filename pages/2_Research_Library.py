from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import RuntimeConfig
from src.services.research_library_service import (
    answer_question_about_paper,
    as_evidence_items,
    as_text_list,
    build_evidence_markdown_export,
    build_research_library_markdown_export,
    calculate_quality_profile,
    ensure_research_library_ready,
    format_keywords,
    load_category_options,
    load_evidence_browser_dataframe,
    load_raw_research_library_dataframe,
    load_research_papers,
    load_targeted_answers_for_paper,
    prepare_raw_dataframe_for_display,
)
from src.ui.theme import apply_professional_theme


st.set_page_config(
    page_title="Research Library",
    page_icon="📚",
    layout="wide",
)

apply_professional_theme()


def _format_value(value: Any, fallback: str = "Not stated") -> str:
    if value is None:
        return fallback
    if isinstance(value, float) and pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _format_date(value: Any) -> str:
    if value is None:
        return "Not stated"
    if isinstance(value, float) and pd.isna(value):
        return "Not stated"
    try:
        parsed = pd.to_datetime(value)
        if pd.isna(parsed):
            return "Not stated"
        return parsed.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(value)


def _safe_secret(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:
        return ""
    return str(value or "")


def _status_badge(status: str | None) -> str:
    normalized = (status or "not_found").strip().lower()
    if normalized == "found":
        return '<span class="status-found">found</span>'
    if normalized == "partially_found":
        return '<span class="status-partial">partially found</span>'
    if normalized == "not_found":
        return '<span class="status-notfound">not found</span>'
    return f'<span class="status-neutral">{normalized}</span>'


def _confidence_badge(confidence: str | None) -> str:
    normalized = (confidence or "medium").strip().lower()
    if normalized == "high":
        return '<span class="status-found">high</span>'
    if normalized == "low":
        return '<span class="status-notfound">low</span>'
    return '<span class="status-partial">medium</span>'


def _paper_label(row: pd.Series) -> str:
    title = _format_value(row.get("title"), fallback=_format_value(row.get("original_filename")))
    year = _format_value(row.get("publication_year"), fallback="n.d.")
    authors = _format_value(row.get("authors"), fallback="Unknown author")
    return f"{title} — {authors} ({year})"


def _display_bullets(items: list[str], *, empty_message: str) -> None:
    if not items:
        st.caption(empty_message)
        return
    for item in items:
        st.markdown(f"- {item}")


def _render_metric_card(label: str, value: str, note: str | None = None) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="muted-small">{note or ''}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_evidence_items(evidence_items: list[dict[str, Any]]) -> None:
    if not evidence_items:
        st.caption("No detailed evidence item was stored for this answer.")
        return

    for index, item in enumerate(evidence_items, start=1):
        page = _format_value(item.get("page_number"))
        chunk_id = _format_value(item.get("chunk_id"))
        confidence = _format_value(item.get("confidence"))
        excerpt = _format_value(item.get("source_excerpt"))
        explanation = _format_value(item.get("relevance_explanation"))

        st.markdown(
            f"""
            <div class="evidence-box">
                <strong>Evidence {index}</strong><br>
                <span class="muted-small">Page: {page} · Chunk: {chunk_id} · Confidence: {_confidence_badge(confidence)}</span>
                <blockquote>{excerpt}</blockquote>
                <span class="muted-small"><strong>Why relevant:</strong> {explanation}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False, ttl=60)
def _cached_load_papers(search_text: str | None, limit_rows: int) -> pd.DataFrame:
    return load_research_papers(search_text=search_text, limit_rows=limit_rows)


@st.cache_data(show_spinner=False, ttl=300)
def _cached_load_categories(
    paper_id: str | None = None,
    run_id: str | None = None,
) -> list[str]:
    return load_category_options(
        paper_id=paper_id,
        run_id=run_id,
    )


@st.cache_data(show_spinner=False, ttl=60)
def _cached_load_answers(
    paper_id: str,
    run_id: str | None,
    status_filter: str | None,
    category_filter: str | None,
    answer_search_text: str | None,
    only_with_evidence: bool,
) -> pd.DataFrame:
    return load_targeted_answers_for_paper(
        paper_id=paper_id,
        run_id=run_id,
        status_filter=status_filter,
        category_filter=category_filter,
        answer_search_text=answer_search_text,
        only_with_evidence=only_with_evidence,
    )


@st.cache_data(show_spinner=False, ttl=60)
def _cached_load_evidence(
    paper_id: str | None,
    run_id: str | None,
    status_filter: str | None,
    category_filter: str | None,
    confidence_filter: str | None,
    search_text: str | None,
    limit_rows: int,
) -> pd.DataFrame:
    return load_evidence_browser_dataframe(
        paper_id=paper_id,
        run_id=run_id,
        status_filter=status_filter,
        category_filter=category_filter,
        confidence_filter=confidence_filter,
        search_text=search_text,
        limit_rows=limit_rows,
    )


@st.cache_data(show_spinner=False, ttl=60)
def _cached_load_raw_table(
    search_text: str | None,
    status_filter: str | None,
    category_filter: str | None,
    limit_rows: int,
    paper_id: str | None,
    run_id: str | None,
) -> pd.DataFrame:
    return load_raw_research_library_dataframe(
        search_text=search_text,
        status_filter=status_filter,
        category_filter=category_filter,
        limit_rows=limit_rows,
        paper_id=paper_id,
        run_id=run_id,
    )


def _clear_library_cache() -> None:
    _cached_load_papers.clear()
    _cached_load_categories.clear()
    _cached_load_answers.clear()
    _cached_load_evidence.clear()
    _cached_load_raw_table.clear()


def _render_quality_score(answers_df: pd.DataFrame) -> None:
    quality = calculate_quality_profile(answers_df)

    st.markdown("### Quality & Evidence Score")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _render_metric_card("Overall score", f"{quality.overall_score}/100", quality.interpretation)
    with col2:
        _render_metric_card("Evidence coverage", f"{quality.evidence_coverage_pct}%", f"{quality.answers_with_evidence_count}/{quality.total_answers} answer rows")
    with col3:
        _render_metric_card("Status completion", f"{quality.status_completion_pct}%", f"Found {quality.found_count}, partial {quality.partially_found_count}")
    with col4:
        _render_metric_card("Evidence items", str(quality.evidence_item_count), f"High {quality.high_confidence_count}, medium {quality.medium_confidence_count}, low {quality.low_confidence_count}")

    with st.expander("How this quality score is calculated"):
        st.markdown(
            """
            The score is a heuristic for research review, not a statistical guarantee. It combines:
            - **Status completion:** found and partially found answers.
            - **Evidence coverage:** how many answer rows have stored evidence.
            - **Confidence score:** confidence labels from evidence items.
            - **Detail score:** approximate source-sentence density inside evidence excerpts.
            """
        )


def _render_reader_friendly_answers(answers_df: pd.DataFrame) -> None:
    if answers_df.empty:
        st.info("No targeted answers match the current filters.")
        return

    for _, answer in answers_df.iterrows():
        st.markdown(
            f"""
            <div class="answer-card">
                <h3>{_format_value(answer.get('section_or_question'))}</h3>
                <p class="muted-small">
                    Category: <strong>{_format_value(answer.get('category_key'))}</strong>
                    &nbsp;·&nbsp;
                    Status: {_status_badge(answer.get('status'))}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Answer bullets", expanded=True):
            _display_bullets(
                as_text_list(answer.get("answer_bullets")),
                empty_message="No answer bullets were stored.",
            )

        with st.expander("Respective text from paper", expanded=False):
            _display_bullets(
                as_text_list(answer.get("respective_text_bullets")),
                empty_message="No respective text was stored.",
            )

        with st.expander("Detailed evidence items", expanded=False):
            _render_evidence_items(as_evidence_items(answer.get("evidence_items")))

        st.divider()


def _render_evidence_browser(evidence_df: pd.DataFrame) -> None:
    if evidence_df.empty:
        st.info("No evidence items match the current filters.")
        return

    st.caption(f"Showing {len(evidence_df)} evidence item(s).")

    for _, row in evidence_df.iterrows():
        st.markdown(
            f"""
            <div class="evidence-box">
                <span class="source-chip">{_format_value(row.get('category_key'), 'category')}</span>
                <span class="source-chip">page {_format_value(row.get('page_number'))}</span>
                <span class="source-chip">chunk {_format_value(row.get('chunk_id'))}</span>
                <span class="source-chip">confidence {_format_value(row.get('confidence'))}</span>
                <h4 style="margin-bottom:0.25rem;">{_format_value(row.get('section_or_question'))}</h4>
                <p class="muted-small">Status: {_status_badge(row.get('status'))} · Section: {_format_value(row.get('section_label'))}</p>
                <blockquote>{_format_value(row.get('source_excerpt'))}</blockquote>
                <p class="muted-small"><strong>Why relevant:</strong> {_format_value(row.get('relevance_explanation'))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _build_qa_config() -> RuntimeConfig | None:
    provider = st.selectbox("Provider", ["DeepSeek", "OpenRouter"], index=0)
    default_key = _safe_secret("DEEPSEEK_API_KEY") if provider == "DeepSeek" else _safe_secret("OPENROUTER_API_KEY")

    api_key = st.text_input(
        "API key",
        value=default_key,
        type="password",
        help="Used only for Ask This Paper. Prefer Streamlit secrets for deployment.",
    )
    model = st.text_input(
        "Model",
        value="deepseek-chat" if provider == "DeepSeek" else "",
        placeholder="Example: deepseek-chat or openrouter/model-id",
    )

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    with col2:
        max_output_tokens = st.slider("Max output tokens", 1024, 64000, 8000, 1024)

    if not api_key.strip() or not model.strip():
        st.warning("Enter API key and model to enable Ask This Paper.")
        return None

    return RuntimeConfig(
        provider=provider,  # type: ignore[arg-type]
        api_key=api_key.strip(),
        model=model.strip(),
        summary_depth="Detailed",
        use_json_mode=False,
        max_chunks_per_agent=12,
        chunk_size=2200,
        chunk_overlap=400,
        temperature=float(temperature),
        max_output_tokens=int(max_output_tokens),
        custom_questions="",
        source_detail_level="Detailed",
        persist_to_database=False,
        use_database_cache=False,
    )


def render_page() -> None:
    st.markdown(
        """
        <div class="library-hero">
            <h1>📚 Research Library</h1>
            <p>
                Explore stored paper analyses, inspect evidence, score extraction quality,
                and ask paper-specific questions from grounded source excerpts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Library controls")

        if st.button("Create / refresh reporting view", width="stretch"):
            try:
                ensure_research_library_ready(create_indexes=True)
                st.success("Reporting view refreshed.")
                _clear_library_cache()
            except Exception as exc:
                st.error(f"Failed to refresh reporting view: {exc}")

        search_text = st.text_input(
            "Search papers",
            placeholder="Title, filename, author, journal, DOI, keyword...",
        )

        paper_limit = st.number_input(
            "Paper list limit",
            min_value=10,
            max_value=2000,
            value=300,
            step=10,
        )

    try:
        papers_df = _cached_load_papers(search_text or None, int(paper_limit))
    except Exception as exc:
        st.error(f"Failed to load papers: {exc}")
        st.stop()

    if papers_df.empty:
        st.info("No stored paper results found. Process and save at least one paper first.")
        st.stop()

    paper_options = {_paper_label(row): index for index, row in papers_df.iterrows()}
    selected_label = st.selectbox("Select paper", list(paper_options.keys()), index=0)
    selected_paper = papers_df.loc[paper_options[selected_label]]

    paper_id = str(selected_paper.get("paper_id"))
    run_id_raw = selected_paper.get("run_id")
    run_id = None if pd.isna(run_id_raw) else str(run_id_raw)

    st.markdown(
        f"""
        <div class="paper-card">
            <h2>{_format_value(selected_paper.get('title'), _format_value(selected_paper.get('original_filename')))}</h2>
            <p class="muted-small">
                <strong>File:</strong> {_format_value(selected_paper.get('original_filename'))}<br>
                <strong>Authors:</strong> {_format_value(selected_paper.get('authors'), 'Unknown author')}<br>
                <strong>Year:</strong> {_format_value(selected_paper.get('publication_year'))} ·
                <strong>Journal/source:</strong> {_format_value(selected_paper.get('journal_or_source'))}<br>
                <strong>DOI:</strong> {_format_value(selected_paper.get('doi'))}<br>
                <strong>Keywords:</strong> {format_keywords(selected_paper.get('keywords'))}<br>
                <strong>Latest run:</strong> {_format_date(selected_paper.get('analysis_finished_at'))} ·
                <strong>Model:</strong> {_format_value(selected_paper.get('model_name'))}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    categories = _cached_load_categories(
        str(paper_id) if paper_id else None,
        str(run_id) if run_id else None,
    )

    tab_overview, tab_reader, tab_evidence, tab_ask, tab_raw, tab_export = st.tabs(
        [
            "Overview",
            "Reader-friendly view",
            "Evidence Browser",
            "Ask this paper",
            "Raw database",
            "Export",
        ]
    )

    with tab_overview:
        st.markdown("### Paper Overview")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_metric_card("Targeted answers", str(int(selected_paper.get("targeted_answer_count") or 0)))
        with c2:
            _render_metric_card("Found", str(int(selected_paper.get("found_count") or 0)))
        with c3:
            _render_metric_card("Partially found", str(int(selected_paper.get("partially_found_count") or 0)))
        with c4:
            _render_metric_card("Evidence items", str(int(selected_paper.get("evidence_item_count") or 0)))

        overview_answers = _cached_load_answers(
            paper_id,
            run_id,
            None,
            None,
            None,
            False,
        )
        _render_quality_score(overview_answers)

    with tab_reader:
        st.markdown("### Reader-friendly Extraction View")
        col1, col2, col3, col4 = st.columns([1, 1, 2, 1])
        with col1:
            status_filter = st.selectbox(
                "Answer status",
                ["All", "found", "partially_found", "not_found"],
                index=0,
                key="reader_status",
            )
        with col2:
            category_filter = st.selectbox(
                "Category",
                ["All"] + categories,
                index=0,
                key="reader_category",
            )
        with col3:
            answer_search = st.text_input(
                "Search inside answers/evidence",
                placeholder="third-party data, record linkage, methodology...",
                key="reader_search",
            )
        with col4:
            only_with_evidence = st.checkbox("Only with evidence", value=False, key="reader_only_evidence")

        answers_df = _cached_load_answers(
            paper_id,
            run_id,
            None if status_filter == "All" else status_filter,
            None if category_filter == "All" else category_filter,
            answer_search or None,
            bool(only_with_evidence),
        )
        _render_quality_score(answers_df)
        _render_reader_friendly_answers(answers_df)

    with tab_evidence:
        st.markdown("### Evidence Browser")
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        with col1:
            evidence_search = st.text_input(
                "Search evidence",
                placeholder="Search source excerpts, relevance notes, category, section...",
                key="evidence_search",
            )
        with col2:
            evidence_category = st.selectbox("Evidence category", ["All"] + categories, index=0, key="evidence_category")
        with col3:
            evidence_confidence = st.selectbox("Confidence", ["All", "high", "medium", "low"], index=0)
        with col4:
            evidence_status = st.selectbox("Answer status", ["All", "found", "partially_found", "not_found"], index=0, key="evidence_status")

        evidence_limit = st.slider("Evidence rows to load", 25, 1000, 250, 25)
        evidence_df = _cached_load_evidence(
            paper_id,
            run_id,
            None if evidence_status == "All" else evidence_status,
            None if evidence_category == "All" else evidence_category,
            None if evidence_confidence == "All" else evidence_confidence,
            evidence_search or None,
            int(evidence_limit),
        )
        _render_evidence_browser(evidence_df)

        with st.expander("Evidence table", expanded=False):
            st.dataframe(evidence_df, width="stretch", hide_index=True, height=420)

    with tab_ask:
        st.markdown("### Ask this paper")
        st.caption("The answer uses retrieved evidence and paper chunks from the selected paper only.")

        with st.expander("Model settings for Ask This Paper", expanded=False):
            qa_config = _build_qa_config()

        question = st.text_area(
            "Question",
            placeholder="Example: Does this paper discuss third-party data? What evidence supports it?",
            height=110,
        )
        col1, col2 = st.columns(2)
        with col1:
            evidence_limit = st.slider("Evidence context limit", 3, 20, 8, 1)
        with col2:
            chunk_limit = st.slider("Chunk context limit", 3, 20, 8, 1)

        if st.button("Ask selected paper", type="primary", width="stretch"):
            if qa_config is None:
                st.error("Complete the model settings first.")
            elif not question.strip():
                st.error("Write a question first.")
            else:
                with st.status("Retrieving evidence and generating grounded answer...", expanded=True) as status:
                    try:
                        answer, context_df = answer_question_about_paper(
                            config=qa_config,
                            paper_title=_format_value(selected_paper.get("title"), _format_value(selected_paper.get("original_filename"))),
                            question=question,
                            paper_id=paper_id,
                            run_id=run_id,
                            evidence_limit=int(evidence_limit),
                            chunk_limit=int(chunk_limit),
                        )
                        status.update(label="Answer generated.", state="complete")
                    except Exception as exc:
                        status.update(label="Ask This Paper failed.", state="error")
                        st.error(f"Failed to answer question: {exc}")
                    else:
                        st.markdown("#### Answer")
                        st.markdown(answer)
                        with st.expander("Retrieved context used for the answer", expanded=False):
                            st.dataframe(context_df, width="stretch", hide_index=True, height=420)

    with tab_raw:
        st.markdown("### Raw database table")
        st.caption("Use this for audit and debugging. The reader-friendly tabs are better for normal reading.")
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        with col1:
            raw_search = st.text_input("Search raw table", placeholder="Title, author, answer, evidence...", key="raw_search")
        with col2:
            raw_status = st.selectbox("Raw status", ["All", "found", "partially_found", "not_found"], index=0, key="raw_status")
        with col3:
            raw_category = st.selectbox("Raw category", ["All"] + categories, index=0, key="raw_category")
        with col4:
            raw_scope = st.selectbox("Scope", ["Selected paper", "All stored results"], index=0)

        raw_limit = st.slider("Raw rows", 50, 10000, 1000, 50)
        raw_df = _cached_load_raw_table(
            raw_search or None,
            None if raw_status == "All" else raw_status,
            None if raw_category == "All" else raw_category,
            int(raw_limit),
            paper_id if raw_scope == "Selected paper" else None,
            run_id if raw_scope == "Selected paper" else None,
        )
        display_df = prepare_raw_dataframe_for_display(raw_df)
        st.dataframe(display_df, width="stretch", hide_index=True, height=560)

        st.download_button(
            "Download raw table CSV",
            data=display_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="research_library_raw_database.csv",
            mime="text/csv",
        )

    with tab_export:
        st.markdown("### Export")
        export_answers_df = _cached_load_answers(paper_id, run_id, None, None, None, False)
        markdown_export = build_research_library_markdown_export(selected_paper, export_answers_df)
        st.download_button(
            "Download selected paper as Markdown",
            data=markdown_export.encode("utf-8"),
            file_name="selected_paper_research_library.md",
            mime="text/markdown",
        )
        st.download_button(
            "Download selected paper answer rows as CSV",
            data=export_answers_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="selected_paper_targeted_answers.csv",
            mime="text/csv",
        )

        latest_evidence_df = _cached_load_evidence(paper_id, run_id, None, None, None, None, 1000)
        evidence_markdown = build_evidence_markdown_export(latest_evidence_df)
        st.download_button(
            "Download evidence as Markdown",
            data=evidence_markdown.encode("utf-8"),
            file_name="selected_paper_evidence_browser.md",
            mime="text/markdown",
        )


if __name__ == "__main__":
    render_page()
else:
    render_page()
