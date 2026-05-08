"""Shared professional theme for all Streamlit pages."""

from __future__ import annotations

import streamlit as st


ACADEMIC_CSS = """
<style>
:root {
    --ink: #111827;
    --ink-soft: #374151;
    --muted: #6b7280;
    --border: #e5e7eb;
    --border-strong: #d1d5db;
    --panel: #ffffff;
    --panel-soft: #f9fafb;
    --bg: #f6f7fb;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --accent-strong: #1d4ed8;
    --green-soft: #ecfdf5;
    --green-ink: #047857;
    --yellow-soft: #fffbeb;
    --yellow-ink: #92400e;
    --red-soft: #fef2f2;
    --red-ink: #991b1b;
    --shadow: 0 10px 28px rgba(15, 23, 42, 0.05);
}

html, body, [class*="css"] {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    color: var(--ink);
    font-size: 16px;
    line-height: 1.55;
}

.stApp { background: var(--bg); }

.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

h1, h2, h3, h4 {
    letter-spacing: -0.025em;
    color: var(--ink);
    line-height: 1.2;
}
h1 { font-size: 1.95rem !important; font-weight: 800 !important; }
h2 { font-size: 1.35rem !important; font-weight: 760 !important; }
h3 { font-size: 1.05rem !important; font-weight: 720 !important; }
p, li { color: var(--ink-soft); }

/* Sidebar */
div[data-testid="stSidebar"] {
    border-right: 1px solid var(--border);
    background: #ffffff;
}
div[data-testid="stSidebar"] section { padding-top: 1rem; }
div[data-testid="stSidebar"] .stMarkdown p,
div[data-testid="stSidebar"] label {
    font-size: 0.92rem !important;
}
div[data-testid="stSidebar"] [data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: none;
    background: #ffffff;
    margin-bottom: 0.65rem;
}

/* Header / Hero */
.app-header {
    background: linear-gradient(135deg, #ffffff 0%, #f8fbff 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.35rem 1.45rem;
    margin-bottom: 1.15rem;
    box-shadow: var(--shadow);
}
.app-header h1 {
    margin: 0 0 0.35rem 0;
}
.app-header p {
    color: var(--muted);
    font-size: 0.98rem;
    margin: 0;
    max-width: 850px;
}
.app-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.8rem;
}
.app-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.25rem 0.62rem;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent-strong);
    border: 1px solid #dbeafe;
    font-size: 0.78rem;
    font-weight: 650;
}

/* Cards */
.section-card, .panel-card, .paper-card, .answer-card,
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-radius: 18px !important;
}
.section-card, .panel-card, .paper-card, .answer-card {
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.05rem 1.15rem;
    background: var(--panel);
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.card-title {
    font-size: 0.98rem;
    font-weight: 750;
    color: var(--ink);
    margin-bottom: 0.2rem;
}
.card-copy { color: var(--muted); font-size: 0.92rem; line-height: 1.55; }

/* Workflow */
.workflow-step {
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
    padding: 0.72rem 0;
    border-bottom: 1px solid #f1f3f5;
}
.workflow-step:last-child { border-bottom: none; }
.step-number {
    width: 1.7rem;
    height: 1.7rem;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--accent-soft);
    color: var(--accent-strong);
    font-weight: 750;
    font-size: 0.82rem;
    flex: 0 0 auto;
}

/* Notes */
.soft-note {
    border: 1px solid #bfdbfe;
    border-left: 4px solid var(--accent);
    background: var(--accent-soft);
    color: var(--accent-strong);
    padding: 0.75rem 0.9rem;
    border-radius: 12px;
    font-size: 0.9rem;
    line-height: 1.55;
    margin-top: 0.6rem;
}
.small-muted, .muted-small { color: var(--muted); font-size: 0.86rem; }

/* Evidence */
.source-evidence-card, .evidence-box {
    border: 1px solid var(--border);
    background: #fafbfc;
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    margin: 0.55rem 0;
}
.source-excerpt, .evidence-box blockquote {
    border-left: 3px solid var(--accent);
    background: var(--panel);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    color: #1f2937;
    line-height: 1.6;
    margin-top: 0.4rem;
    white-space: pre-wrap;
    font-size: 0.9rem;
}

/* Result banner */
.result-banner {
    border: 1px solid #a7f3d0;
    background: var(--green-soft);
    color: var(--green-ink);
    border-radius: 14px;
    padding: 0.8rem 0.95rem;
    margin: 0.85rem 0;
    font-weight: 650;
    font-size: 0.92rem;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0.75rem 0.85rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.metric-card {
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0.8rem 0.9rem;
    background: var(--panel);
}
.metric-label { color: var(--muted); font-size: 0.8rem; margin-bottom: 0.15rem; }
.metric-value { color: var(--ink); font-size: 1.45rem; font-weight: 780; letter-spacing: -0.025em; }

/* Status badges */
.status-found, .status-partial, .status-notfound, .status-neutral, .source-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    font-weight: 650;
    font-size: 0.76rem;
}
.status-found    { background: var(--green-soft); color: var(--green-ink); }
.status-partial  { background: var(--yellow-soft); color: var(--yellow-ink); }
.status-notfound { background: var(--red-soft); color: var(--red-ink); }
.status-neutral, .source-chip  { background: var(--accent-soft); color: var(--accent-strong); }
.source-chip { margin-right: 0.22rem; }

/* Library hero */
.library-hero {
    background: linear-gradient(135deg, #ffffff 0%, #f8fbff 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow);
}
.library-hero h1 { margin: 0; font-size: 1.55rem !important; }
.library-hero p  { margin: 0.35rem 0 0 0; color: var(--muted); font-size: 0.94rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.25rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 0.48rem 0.95rem;
    background: #eef2f7;
    font-weight: 650;
    font-size: 0.9rem;
}
.stTabs [aria-selected="true"] {
    background: var(--accent-soft) !important;
    color: var(--accent-strong) !important;
}

/* Controls */
.stButton > button, .stDownloadButton > button {
    border-radius: 12px !important;
    font-weight: 680 !important;
    min-height: 2.55rem;
}
input, textarea, select {
    border-radius: 12px !important;
}
textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace !important;
    font-size: 0.9rem !important;
    line-height: 1.5 !important;
}
code, pre { border-radius: 10px !important; }

div[data-testid="stFileUploader"] {
    border: 1px dashed #93c5fd;
    border-radius: 16px;
    padding: 0.45rem;
    background: var(--accent-soft);
}

hr { margin: 1rem 0; }
</style>
"""


def apply_academic_theme() -> None:
    """Apply the shared academic theme to the current page."""
    st.markdown(ACADEMIC_CSS, unsafe_allow_html=True)


# Backward-compatible alias used by pages/2_Research_Library.py and pages/3_Ask_All_Papers.py
apply_professional_theme = apply_academic_theme


def render_header(title: str, subtitle: str) -> None:
    """Render a clean, typography-first page header."""
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="app-badges">
                <span class="app-badge">Evidence-first extraction</span>
                <span class="app-badge">OpenRouter embeddings ready</span>
                <span class="app-badge">PostgreSQL / Supabase</span>
                <span class="app-badge">Markdown · CSV · JSON export</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
