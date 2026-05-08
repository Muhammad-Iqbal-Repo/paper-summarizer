from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import RuntimeConfig
from src.services.corpus_qa_service import (
    answer_question_across_corpus,
    ensure_corpus_qa_ready,
    load_corpus_category_options,
)
from src.ui.theme import apply_professional_theme


st.set_page_config(
    page_title="Ask All Papers",
    page_icon="💬",
    layout="wide",
)

apply_professional_theme()


def _safe_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:
        return ""


def _format_value(value: Any, fallback: str = "Not stated") -> str:
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except Exception:
        pass
    text = str(value).strip()
    return text if text else fallback


@st.cache_data(show_spinner=False, ttl=120)
def _cached_categories() -> list[str]:
    return load_corpus_category_options()


def _clear_cache() -> None:
    _cached_categories.clear()


def _build_qa_config() -> tuple[RuntimeConfig | None, RuntimeConfig | None]:
    """Build chat config and optional embedding config from sidebar inputs."""
    provider = st.selectbox("Provider", ["DeepSeek", "OpenRouter"], index=0)
    default_key = _safe_secret("DEEPSEEK_API_KEY") if provider == "DeepSeek" else _safe_secret("OPENROUTER_API_KEY")

    api_key = st.text_input(
        "API key",
        value=default_key,
        type="password",
        help="Prefer Streamlit secrets for deployment.",
    )
    model = st.text_input(
        "Model",
        value="deepseek-v4-flash" if provider == "DeepSeek" else "deepseek/deepseek-v4-flash",
        placeholder="Example: deepseek-chat or openrouter/model-id",
    )

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    with col2:
        max_output_tokens = st.slider("Max output tokens", 1024, 64000, 12000, 1024)

    # ── Embedding (Semantic Search) ───────────────────────
    st.subheader("Semantic search")
    emb_source = st.selectbox(
        "Embedding source",
        ["Disabled", "Same as chat provider", "OpenRouter", "Gemini"],
        index=2,
        key="corpus_emb_source",
        help="Enable vector search for conceptually relevant chunks. OpenRouter embeddings can be configured independently.",
    )

    embedding_config: RuntimeConfig | None = None
    if emb_source == "Same as chat provider":
        _default_emb = {
            "OpenRouter": "openai/text-embedding-3-small",
            "DeepSeek": "",
            "Gemini": "",
        }.get(provider, "")
        emb_model = st.text_input("Embedding model", value=_default_emb, key="corpus_emb_model")
        if api_key.strip() and emb_model.strip():
            embedding_config = RuntimeConfig(
                provider=provider,  # type: ignore[arg-type]
                api_key=api_key.strip(),
                model=emb_model.strip(),
                summary_depth="Detailed",
                use_json_mode=False,
            )
    elif emb_source == "OpenRouter":
        emb_model = st.text_input(
            "OpenRouter embedding model",
            value="openai/text-embedding-3-small",
            key="corpus_emb_model_openrouter",
            help="Use an embeddings-capable OpenRouter model slug.",
        )
        openrouter_key = st.text_input(
            "OpenRouter API key",
            value=_safe_secret("OPENROUTER_API_KEY"),
            type="password",
            key="corpus_openrouter_embedding_key",
        )
        if openrouter_key.strip() and emb_model.strip():
            embedding_config = RuntimeConfig(
                provider="OpenRouter",
                api_key=openrouter_key.strip(),
                model=emb_model.strip(),
                summary_depth="Detailed",
                use_json_mode=False,
            )
    elif emb_source == "Gemini":
        emb_model = st.text_input("Gemini embedding model", value="text-embedding-004", key="corpus_emb_model_gemini")
        gemini_key = st.text_input(
            "Gemini API key",
            value=_safe_secret("GEMINI_API_KEY"),
            type="password",
            key="corpus_gemini_key",
            help="Get a free key from Google AI Studio.",
        )
        if gemini_key.strip() and emb_model.strip():
            embedding_config = RuntimeConfig(
                provider="Gemini",
                api_key=gemini_key.strip(),
                model=emb_model.strip(),
                summary_depth="Detailed",
                use_json_mode=False,
            )

    if not api_key.strip() or not model.strip():
        st.warning("Enter API key and model to enable cross-paper Q&A.")
        return None, None

    chat_config = RuntimeConfig(
        provider=provider,  # type: ignore[arg-type]
        api_key=api_key.strip(),
        model=model.strip(),
        summary_depth="Detailed",
        use_json_mode=False,
        max_chunks_per_agent=40,
        chunk_size=2200,
        chunk_overlap=400,
        temperature=float(temperature),
        max_output_tokens=int(max_output_tokens),
        custom_questions="",
        source_detail_level="Detailed",
        persist_to_database=False,
        use_database_cache=False,
    )
    return chat_config, embedding_config


def _render_context_sources(context_df: pd.DataFrame, *, key_prefix: str) -> None:
    if context_df.empty:
        st.info("No retrieved context rows.")
        return

    display_columns = [
        "source_type",
        "title",
        "authors",
        "publication_year",
        "category_key",
        "section_or_question",
        "status",
        "page_number",
        "chunk_id",
        "confidence",
        "score",
        "source_text",
        "relevance_explanation",
    ]
    existing_columns = [column for column in display_columns if column in context_df.columns]
    st.dataframe(
        context_df[existing_columns],
        width="stretch",
        hide_index=True,
        height=460,
    )

    st.download_button(
        "Download retrieved context CSV",
        data=context_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="ask_all_papers_retrieved_context.csv",
        mime="text/csv",
        key=f"download_retrieved_context_csv_{key_prefix}",
    )


def render_page() -> None:
    st.markdown(
        """
        <div class="library-hero">
            <h1>💬 Ask All Papers</h1>
            <p>
                Ask a question across every paper stored in PostgreSQL. The app retrieves relevant
                evidence and paper chunks first, then answers only from those retrieved sources.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Corpus Q&A controls")

        if st.button("Prepare / refresh search indexes", width="stretch"):
            try:
                ensure_corpus_qa_ready()
                _clear_cache()
                st.success("Corpus Q&A indexes are ready.")
            except Exception as exc:
                st.error(f"Failed to prepare corpus Q&A indexes: {exc}")

        categories = _cached_categories()

        st.subheader("Retrieval filters")
        paper_search = st.text_input(
            "Limit to papers matching",
            placeholder="Optional: author, title, journal, keyword...",
        )

        col1, col2 = st.columns(2)
        with col1:
            year_from = st.number_input("Year from", min_value=0, max_value=3000, value=0, step=1)
        with col2:
            year_to = st.number_input("Year to", min_value=0, max_value=3000, value=0, step=1)

        category_filter = st.selectbox("Category", ["All"] + categories, index=0)
        status_filter = st.selectbox("Answer status", ["All", "found", "partially_found", "not_found"], index=0)

        st.subheader("Context limits")
        evidence_limit = st.slider("Evidence rows", 5, 80, 24, 1)
        chunk_limit = st.slider("Chunk rows", 5, 80, 24, 1)
        max_sources_for_answer = st.slider("Sources sent to model", 8, 80, 36, 4)

        st.subheader("Model settings")
        qa_config, embedding_config = _build_qa_config()

    if "corpus_qa_messages" not in st.session_state:
        st.session_state.corpus_qa_messages = []

    top_col1, top_col2, top_col3 = st.columns(3)
    with top_col1:
        st.markdown("**Best for:** cross-paper comparison")
    with top_col2:
        st.markdown("**Grounding:** stored chunks + evidence")
    with top_col3:
        st.markdown("**Scope:** all saved papers")

    with st.expander("Example questions", expanded=False):
        st.markdown(
            """
            - Which stored papers discuss third-party data or third-party information reporting?
            - Compare how the papers discuss self-assessment and information asymmetry.
            - Which papers mention record linkage, data matching, or pemadanan data?
            - What evidence supports the role of tax authority across the stored papers?
            - Which papers are most relevant for a thesis about tax compliance and third-party data?
            """
        )

    if st.button("Clear chat", width="content"):
        st.session_state.corpus_qa_messages = []
        st.rerun()

    for message_index, message in enumerate(st.session_state.corpus_qa_messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            context_records = message.get("context_records")
            retrieval_debug = message.get("retrieval_debug")
            if retrieval_debug:
                with st.expander("Router Agent Reasoning", expanded=False):
                    if retrieval_debug.get("router_reasoning"):
                        st.markdown(f"**Strategy:** `{retrieval_debug.get('router_strategy')}`")
                        st.markdown(f"**Terms selected:** {', '.join(retrieval_debug.get('router_terms', []))}")
                        st.markdown(f"**Reasoning:** {retrieval_debug.get('router_reasoning')}")
                    st.json(retrieval_debug)
            if context_records:
                with st.expander("Retrieved context used", expanded=False):
                    _render_context_sources(
                        pd.DataFrame(context_records),
                        key_prefix=f"history_{message_index}",
                    )

    user_question = st.chat_input("Ask all stored papers...")

    if user_question:
        st.session_state.corpus_qa_messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            if qa_config is None:
                answer = "Please complete the model settings in the sidebar first."
                st.warning(answer)
                st.session_state.corpus_qa_messages.append({"role": "assistant", "content": answer})
                return

            with st.status("Analyzing question with Query Router and retrieving evidence...", expanded=True) as status:
                try:
                    result = answer_question_across_corpus(
                        config=qa_config,
                        question=user_question,
                        paper_search=paper_search or None,
                        year_from=None if int(year_from) == 0 else int(year_from),
                        year_to=None if int(year_to) == 0 else int(year_to),
                        category_filter=None if category_filter == "All" else category_filter,
                        status_filter=None if status_filter == "All" else status_filter,
                        evidence_limit=int(evidence_limit),
                        chunk_limit=int(chunk_limit),
                        max_sources_for_answer=int(max_sources_for_answer),
                        embedding_config=embedding_config,
                    )
                    debug = getattr(result, "retrieval_debug", {}) or {}
                    status.write(
                        f"Database scan: {debug.get('database_papers', 0)} paper(s), "
                        f"{debug.get('database_chunks_total', 0)} stored chunk(s), "
                        f"{debug.get('database_evidence_total', 0)} stored evidence row(s)."
                    )
                    status.write(
                        f"Q&A retrieval used table `paper_chunks` and returned "
                        f"{result.chunk_count} chunk row(s) for this answer."
                    )
                    status.update(
                        label=(
                            f"Answer generated from {result.paper_count} paper(s), "
                            f"{result.evidence_count} evidence row(s), and {result.chunk_count} chunk row(s)."
                        ),
                        state="complete",
                    )
                except Exception as exc:
                    status.update(label="Cross-paper Q&A failed.", state="error")
                    answer = f"Failed to answer across stored papers: {exc}"
                    st.error(answer)
                    st.session_state.corpus_qa_messages.append({"role": "assistant", "content": answer})
                    return

            st.markdown(result.answer_markdown)

            with st.expander("Router Agent Reasoning", expanded=result.context_df.empty):
                debug = getattr(result, "retrieval_debug", {}) or {}
                if debug.get("router_reasoning"):
                    st.markdown(f"**Strategy:** `{debug.get('router_strategy')}`")
                    st.markdown(f"**Terms selected:** {', '.join(debug.get('router_terms', []))}")
                    st.markdown(f"**Reasoning:** {debug.get('router_reasoning')}")
                    st.markdown("---")
                st.json(debug)
                if result.context_df.empty:
                    st.caption("No matching evidence or chunks were found in the database using these terms.")

            with st.expander("Retrieved context used", expanded=not result.context_df.empty):
                _render_context_sources(
                    result.context_df,
                    key_prefix=f"current_{len(st.session_state.corpus_qa_messages)}",
                )

            st.session_state.corpus_qa_messages.append(
                {
                    "role": "assistant",
                    "content": result.answer_markdown,
                    "context_records": result.context_df.to_dict(orient="records"),
                    "retrieval_debug": getattr(result, "retrieval_debug", {}) or {},
                }
            )


render_page()
