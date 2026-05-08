"""Result rendering for the main analysis page."""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
import streamlit as st

from src.models import AnalysisResult
from src.reporting import (
    build_markdown_export,
    flatten_evidence,
    result_to_pretty_json,
    targeted_extraction_to_dataframe,
    targeted_extraction_to_markdown,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def safe_text(value: object, fallback: str = "—") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _format_tokens(count: int | float | None) -> str:
    """Human-readable token count: 12,345 or 1.2K."""
    if not count:
        return "0"
    count = int(count)
    if count >= 10_000:
        return f"{count / 1_000:.1f}K"
    return f"{count:,}"


def safe_export_stem(filename: str, index: int | None = None) -> str:
    normalized = str(filename or "paper.pdf").replace("\\", "/")
    name = PurePosixPath(normalized).name or "paper.pdf"
    stem = name.rsplit(".", 1)[0] if "." in name else name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "paper"
    return f"{index:03d}_{stem}" if index is not None else stem


def format_bytes(size_bytes: int | float | None) -> str:
    if not size_bytes:
        return "—"
    return f"{float(size_bytes) / (1024 * 1024):.2f} MB"


def build_batch_export_zip(batch_records: list[dict]) -> bytes:
    """Build an in-memory ZIP of all successful Markdown, CSV, and JSON exports."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, rec in enumerate(batch_records, 1):
            if rec.get("status") != "success" or rec.get("result") is None:
                continue
            result = rec["result"]
            base = safe_export_stem(rec.get("filename", "paper.pdf"), index=idx)
            zf.writestr(f"{base}/full_report.md", build_markdown_export(result))
            zf.writestr(f"{base}/targeted_extraction.md", targeted_extraction_to_markdown(result))
            zf.writestr(f"{base}/targeted_extraction.csv", targeted_extraction_to_dataframe(result).to_csv(index=False))
            zf.writestr(f"{base}/evidence_table.csv", flatten_evidence(result).to_csv(index=False))
            zf.writestr(f"{base}/analysis_result.json", result_to_pretty_json(result))

        failed = [r for r in batch_records if r.get("status") != "success"]
        if failed:
            lines = [f"Filename: {r.get('filename','?')}\nStatus: {r.get('status','failed')}\nError: {r.get('error','')}\n" for r in failed]
            zf.writestr("batch_failures.txt", "\n---\n".join(lines))
    return buf.getvalue()


# ── Targeted extraction ──────────────────────────────────────────────────────


def render_targeted_extraction() -> None:
    result: AnalysisResult | None = st.session_state.get("analysis_result")
    if not result:
        return

    st.markdown("### Comprehensive answer table")
    st.caption("Answers are grounded in the uploaded paper. Supporting text is included for quick checking.")

    targeted_df = targeted_extraction_to_dataframe(result)
    st.dataframe(targeted_df, width="stretch", hide_index=True, height=460)
    st.download_button(
        "Download targeted extraction CSV",
        data=targeted_df.to_csv(index=False).encode("utf-8"),
        file_name=f"targeted_extraction_{result.paper_hash}.csv",
        mime="text/csv",
        width="stretch",
    )

    st.markdown("### Reader-friendly view")
    for idx, row in enumerate(result.targeted_extraction.rows, 1):
        label = row.status.replace("_", " ").title()
        with st.expander(f"{idx}. {row.section_or_question} — {label}", expanded=idx <= 2):
            col_a, col_t = st.columns([0.48, 0.52], gap="large")
            with col_a:
                st.markdown("**Answer**")
                for b in (row.answer_bullets or ["not stated"]):
                    st.markdown(f"- {b}")
            with col_t:
                st.markdown("**Respective text from paper**")
                for b in (row.respective_text_bullets or ["not stated"]):
                    st.markdown(f"- {b}")

            st.markdown("**Detailed source evidence**")
            if row.source_evidence:
                for ei, si in enumerate(row.source_evidence, 1):
                    st.markdown(
                        f'<div class="source-evidence-card">'
                        f'<strong>Evidence {ei}</strong><br>'
                        f'<span class="small-muted">Page {si.page or "?"} · Chunk {si.chunk_id or "?"} · {si.confidence}</span>'
                        f'<div class="source-excerpt">{si.source_excerpt}</div>'
                        f'<div class="small-muted"><strong>Why relevant:</strong> {si.relevance_explanation}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown("- not stated")

            if row.evidence:
                st.caption("Evidence locations: " + "; ".join(f"p. {e.page}, chunk {e.chunk_id}" for e in row.evidence))


# ── Batch results ────────────────────────────────────────────────────────────


def render_batch_results() -> None:
    batch_records = st.session_state.get("batch_results") or []
    if len(batch_records) <= 1:
        return

    st.markdown("### Batch processing summary")
    rows = []
    for i, rec in enumerate(batch_records, 1):
        r = rec.get("result")
        rows.append({
            "Order": i,
            "Filename": rec.get("filename", "?"),
            "Status": rec.get("status", "failed"),
            "Pages": getattr(r, "page_count", "—") if r else "—",
            "Chunks": r.diagnostics.get("chunk_count", "—") if r else "—",
            "Seconds": r.diagnostics.get("elapsed_seconds", "—") if r else "—",
            "Error": rec.get("error", ""),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    ok_recs = [r for r in batch_records if r.get("status") == "success" and r.get("result")]
    fail_recs = [r for r in batch_records if r.get("status") != "success"]

    if ok_recs:
        sel = st.selectbox("Open result", [r["filename"] for r in ok_recs], index=0)
        chosen = next(r for r in ok_recs if r["filename"] == sel)
        st.session_state["analysis_result"] = chosen["result"]
        st.session_state["last_persistence_summary"] = chosen.get("persistence_summary")
        st.session_state["last_persistence_error"] = chosen.get("persistence_error")

        st.download_button(
            "Download all successful outputs as ZIP",
            data=build_batch_export_zip(batch_records),
            file_name=f"batch_outputs_{datetime.now():%Y%m%d_%H%M%S}.zip",
            mime="application/zip",
            width="stretch",
        )

    if fail_recs:
        with st.expander(f"Failed files ({len(fail_recs)})"):
            for r in fail_recs:
                st.markdown(f"**{r.get('filename', '?')}**")
                st.code(r.get("error", "not stated"), language="text")


# ── Main result ──────────────────────────────────────────────────────────────


def render_result() -> None:
    result: AnalysisResult | None = st.session_state.get("analysis_result")
    if not result:
        return

    st.markdown(
        '<div class="result-banner">Analysis completed. Review the targeted table, then inspect the report and exports.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("last_persistence_summary"):
        s = st.session_state["last_persistence_summary"]
        st.success(f"Saved to PostgreSQL: paper_id={s.get('paper_id')}, run_id={s.get('run_id')}")
    if st.session_state.get("last_persistence_error"):
        st.warning("Database persistence failed.")
        with st.expander("Details"):
            st.code(st.session_state["last_persistence_error"], language="text")

    # ── Metrics row ──────────────────────────────────────────
    token_usage = result.diagnostics.get("token_usage", {})
    total_tokens = token_usage.get("total_tokens", 0)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Pages", safe_text(result.page_count))
    c2.metric("Chunks", safe_text(result.diagnostics.get("chunk_count")))
    c3.metric("Targeted Rows", len(result.targeted_extraction.rows))
    c4.metric("Verifier Score", safe_text(result.verification.quality_score_0_to_100))
    c5.metric("Seconds", safe_text(result.diagnostics.get("elapsed_seconds")))
    c6.metric("Tokens Used", _format_tokens(total_tokens))

    tabs = st.tabs(["Targeted Table", "Final Report", "Methodology", "Findings", "Verification", "Evidence Table", "Token Usage", "Raw JSON"])

    with tabs[0]:
        render_targeted_extraction()
        st.download_button(
            "Download targeted extraction Markdown",
            data=targeted_extraction_to_markdown(result).encode("utf-8"),
            file_name=f"targeted_extraction_{result.paper_hash}.md",
            mime="text/markdown",
            width="stretch",
        )

    with tabs[1]:
        st.markdown(result.synthesis.final_markdown)
        st.download_button(
            "Download full Markdown report",
            data=build_markdown_export(result).encode("utf-8"),
            file_name=f"paper_summary_{result.paper_hash}.md",
            mime="text/markdown",
            width="stretch",
        )

    with tabs[2]:
        st.markdown("### Methodology extraction")
        st.json(result.methodology.model_dump())

    with tabs[3]:
        st.markdown("### Key findings")
        for i, item in enumerate(result.findings.key_findings, 1):
            with st.container(border=True):
                st.markdown(f"**Finding {i}:** {item.claim}")
                st.write(item.interpretation)
                if item.evidence:
                    st.caption("Evidence: " + "; ".join(f"p. {e.page}, chunk {e.chunk_id}" for e in item.evidence))

    with tabs[4]:
        st.markdown("### Evidence verifier")
        st.write(result.verification.overall_assessment)
        if result.verification.unsupported_or_overclaimed_items:
            for item in result.verification.unsupported_or_overclaimed_items:
                with st.container(border=True):
                    st.markdown(f"**Status:** `{item.status}`")
                    st.markdown(f"**Claim:** {item.claim}")
                    st.markdown(f"**Reason:** {item.reason}")
                    if item.safer_revision:
                        st.markdown(f"**Safer revision:** {item.safer_revision}")
        else:
            st.info("No unsupported or overclaimed items reported.")

    with tabs[5]:
        ev_df = flatten_evidence(result)
        st.dataframe(ev_df, width="stretch", hide_index=True)
        st.download_button(
            "Download evidence CSV",
            data=ev_df.to_csv(index=False).encode("utf-8"),
            file_name=f"evidence_table_{result.paper_hash}.csv",
            mime="text/csv",
            width="stretch",
        )

    with tabs[6]:
        st.markdown("### Token Usage")
        if token_usage and token_usage.get("per_agent"):
            st.caption("Token consumption across all agent calls in this analysis run.")

            tc1, tc2, tc3 = st.columns(3)
            tc1.metric("Prompt Tokens", _format_tokens(token_usage.get("total_prompt_tokens", 0)))
            tc2.metric("Completion Tokens", _format_tokens(token_usage.get("total_completion_tokens", 0)))
            tc3.metric("Total Tokens", _format_tokens(total_tokens))

            per_agent = token_usage.get("per_agent", [])
            if per_agent:
                agent_rows = [
                    {
                        "Agent": r.get("agent", "?"),
                        "Prompt": f"{r.get('prompt_tokens', 0):,}",
                        "Completion": f"{r.get('completion_tokens', 0):,}",
                        "Total": f"{r.get('total_tokens', 0):,}",
                    }
                    for r in per_agent
                ]
                st.dataframe(pd.DataFrame(agent_rows), width="stretch", hide_index=True, height=min(400, 70 + 36 * len(agent_rows)))
        else:
            st.info("Token usage data is not available for this result (possibly loaded from cache).")

    with tabs[7]:
        json_export = result_to_pretty_json(result)
        st.download_button("Download JSON", data=json_export.encode("utf-8"), file_name=f"analysis_{result.paper_hash}.json", mime="application/json", width="stretch")
        st.code(json_export, language="json")
