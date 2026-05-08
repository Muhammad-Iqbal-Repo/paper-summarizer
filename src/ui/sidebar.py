"""Sidebar rendering for the main analysis page."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields

import streamlit as st

from src.config import AgentTokenBudgets, RuntimeConfig
from src.pipeline import DEFAULT_CUSTOM_QUESTIONS


def _load_secret(name: str) -> str:
    """Read an optional Streamlit secret without failing when secrets are absent."""
    try:
        value = st.secrets.get(name, "")
        return str(value) if value else ""
    except Exception:
        return ""


def ensure_runtime_config_schema_is_current() -> None:
    """Stop early when app.py and src/config.py are from different versions."""
    required = {
        "provider", "api_key", "model", "summary_depth", "use_json_mode",
        "max_chunks_per_agent", "chunk_size", "chunk_overlap", "temperature",
        "max_output_tokens", "custom_questions", "source_detail_level",
        "persist_to_database", "use_database_cache", "embedding_provider", "embedding_model",
        "embedding_api_key", "agent_token_budgets",
    }
    actual = {f.name for f in dataclass_fields(RuntimeConfig)}
    missing = sorted(required - actual)
    if missing:
        st.error("Application files are not from the same version.")
        st.warning(f"Missing RuntimeConfig fields: {', '.join(missing)}")
        st.stop()


def _render_agent_token_budgets() -> AgentTokenBudgets:
    """Render per-agent output-token sliders and return an AgentTokenBudgets."""
    defaults = AgentTokenBudgets()

    metadata = st.slider("Metadata", 512, 4096, defaults.metadata, 256, help="Title, authors, DOI — needs very few tokens.")
    methodology = st.slider("Methodology", 1024, 8192, defaults.methodology, 512, help="Research design, data source, variables, method.")
    findings = st.slider("Findings", 2048, 12288, defaults.findings, 512, help="Key findings with claims and interpretations.")
    critical_review = st.slider("Critical Review", 1024, 8192, defaults.critical_review, 512, help="Strengths, weaknesses, contribution, implications.")
    targeted = st.slider("Targeted Extraction", 4096, 32768, defaults.targeted_extraction, 1024, help="The main evidence table — usually needs the most tokens.")
    verifier = st.slider("Verifier", 1024, 8192, defaults.verifier, 512, help="Evidence verification over extracted outputs.")
    synthesis = st.slider("Synthesis", 4096, 32768, defaults.synthesis, 1024, help="Final Markdown report generation.")

    return AgentTokenBudgets(
        metadata=metadata,
        methodology=methodology,
        findings=findings,
        critical_review=critical_review,
        targeted_extraction=targeted,
        verifier=verifier,
        synthesis=synthesis,
    )


def _provider_secret_name(provider: str) -> str:
    if provider == "OpenRouter":
        return "OPENROUTER_API_KEY"
    if provider == "DeepSeek":
        return "DEEPSEEK_API_KEY"
    return "GEMINI_API_KEY"


def _default_embedding_model(provider: str) -> str:
    return {
        "OpenRouter": "openai/text-embedding-3-small",
        "Gemini": "",
        "DeepSeek": "",
    }.get(provider, "")


def render_sidebar(custom_questions: str) -> RuntimeConfig:
    """Render sidebar controls and return a validated RuntimeConfig."""
    with st.sidebar:
        st.markdown("## Settings")
        st.caption("Choose the model, retrieval settings, and storage options for this run.")

        # ── Model access ─────────────────────────────────────
        with st.expander("1. Model access", expanded=True):
            provider = st.selectbox("Chat provider", ["OpenRouter", "DeepSeek", "Gemini"], index=0)
            api_key = st.text_input(
                "Chat API key",
                value=_load_secret(_provider_secret_name(provider)),
                type="password",
                help="Prefer .streamlit/secrets.toml or environment secrets for deployment.",
            )
            model = st.text_input(
                "Chat model ID",
                value="",
                placeholder="e.g. openai/gpt-4o-mini, deepseek-chat, gemini-2.0-flash",
                help="Exact model ID. The app does not use a hidden fallback model.",
            )
            with st.popover("Model examples"):
                st.markdown(
                    "**OpenRouter chat:** `openai/gpt-4o-mini`, `anthropic/claude-3.5-sonnet`, or any chat-capable OpenRouter slug.\n\n"
                    "**DeepSeek:** `deepseek-chat`\n\n"
                    "**Gemini:** `gemini-1.5-pro` or `gemini-2.0-flash`"
                )

        # ── Analysis quality ─────────────────────────────────
        with st.expander("2. Analysis quality", expanded=True):
            summary_depth = st.selectbox("Scholarly depth", ["Quick", "Detailed", "PhD-level"], index=2)
            temperature = st.slider("Temperature", 0.0, 0.5, 0.1, 0.05, help="Lower is better for extraction.")
            use_json_mode = st.checkbox("Structured JSON extraction", value=True, help="Disable only if the selected model rejects JSON mode.")
            source_detail_level = st.selectbox(
                "Source evidence detail",
                ["Standard", "Detailed", "Comprehensive"],
                index=0,
                help="Standard ≈ 5 source sentences. Detailed ≈ 7. Comprehensive ≈ 10+.",
            )

        # ── Document processing ──────────────────────────────
        with st.expander("3. Document processing", expanded=False):
            max_chunks = st.slider("Max chunks per agent", 8, 50, 25, 1, help="20–30 is optimal for most papers.")
            chunk_size = st.slider("Chunk size (characters)", 1200, 5000, 2200, 100)
            chunk_overlap = st.slider("Chunk overlap (characters)", 0, 1000, 200, 50, help="200 is recommended with section-aware chunking.")

        # ── Embedding (Semantic Search) ───────────────────────
        with st.expander("4. Embeddings and semantic search", expanded=True):
            st.caption("Embeddings improve evidence selection and power vector Q&A over stored chunks.")
            embedding_source = st.selectbox(
                "Embedding source",
                ["Disabled", "Same as chat provider", "OpenRouter", "Gemini"],
                index=2,
                help="OpenRouter can now be used independently from the chat provider.",
            )

            if embedding_source == "Disabled":
                embedding_provider = ""
                embedding_model = ""
                embedding_api_key = ""
                st.info("Semantic embeddings are disabled. The app will use keyword-based fallback retrieval.")
            elif embedding_source == "Same as chat provider":
                embedding_provider = "same"
                embedding_model = st.text_input(
                    "Embedding model ID",
                    value=_default_embedding_model(provider),
                    placeholder="Example: openai/text-embedding-3-small or text-embedding-004",
                    help="Must be an embedding-capable model for the selected chat provider.",
                )
                embedding_api_key = ""
            elif embedding_source == "OpenRouter":
                embedding_provider = "OpenRouter"
                embedding_model = st.text_input(
                    "OpenRouter embedding model ID",
                    value="openai/text-embedding-3-small",
                    placeholder="Example: openai/text-embedding-3-small",
                    help="Use an embeddings-capable OpenRouter model slug.",
                )
                embedding_api_key = st.text_input(
                    "OpenRouter API key for embeddings",
                    value=_load_secret("OPENROUTER_API_KEY"),
                    type="password",
                    help="Can be the same key as chat, but it is configured separately for clarity.",
                )
                st.caption("Default vector size for `openai/text-embedding-3-small` is 1536, matching the updated database schema.")
            else:  # Gemini
                embedding_provider = "Gemini"
                embedding_model = st.text_input(
                    "Gemini embedding model ID",
                    value="text-embedding-004",
                    help="Gemini embedding model used through the Gemini OpenAI-compatible endpoint.",
                )
                embedding_api_key = st.text_input(
                    "Gemini API key for embeddings",
                    value=_load_secret("GEMINI_API_KEY"),
                    type="password",
                    help="Get a key from Google AI Studio.",
                )

        # ── Agent token budgets ──────────────────────────────
        with st.expander("5. Agent token budgets", expanded=False):
            st.caption("Defaults are recommended. Increase only when the model truncates long outputs.")
            agent_token_budgets = _render_agent_token_budgets()

        # ── Advanced / storage ───────────────────────────────
        with st.expander("6. Advanced and storage", expanded=False):
            max_output_tokens = st.slider(
                "Global max output tokens",
                1024, 64000, 16000, 1024,
                help="Fallback cap when no per-agent budget is set.",
            )
            persist_to_database = st.checkbox("Save analysis and chunks to PostgreSQL", value=False, help="Required for Research Library and Ask All Papers.")

        st.markdown(
            '<div class="soft-note"><strong>Recommended:</strong> Use OpenRouter embeddings + PostgreSQL storage when building a reusable paper library.</div>',
            unsafe_allow_html=True,
        )

    try:
        return RuntimeConfig(
            provider=provider,  # type: ignore[arg-type]
            api_key=api_key,
            model=model,
            summary_depth=summary_depth,
            use_json_mode=use_json_mode,
            max_chunks_per_agent=max_chunks,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            custom_questions=custom_questions,
            source_detail_level=source_detail_level,
            persist_to_database=persist_to_database,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_api_key=embedding_api_key,
            agent_token_budgets=agent_token_budgets,
        )
    except TypeError as exc:
        st.error("Failed to create RuntimeConfig — files may be mismatched.")
        st.exception(exc)
        st.stop()
