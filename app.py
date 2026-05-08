"""Research Evidence Studio — evidence-grounded academic paper analysis.

This is the main entry point. UI rendering is split into focused modules:
- src/ui/theme.py    — shared CSS and page header
- src/ui/sidebar.py  — sidebar configuration → RuntimeConfig
- src/ui/results.py  — result / batch rendering
"""

from __future__ import annotations

import traceback

import pandas as pd
import streamlit as st

from src.exceptions import AppError, DatabasePersistenceError
from src.pipeline import DEFAULT_CUSTOM_QUESTIONS, analyze_paper
from src.ui.results import build_batch_export_zip, format_bytes, render_batch_results, render_result
from src.ui.sidebar import ensure_runtime_config_schema_is_current, render_sidebar
from src.ui.theme import apply_academic_theme, render_header


APP_TITLE = "Research Evidence Studio"
APP_SUBTITLE = "Evidence-grounded academic extraction and report generation"


# ── Input panels ──────────────────────────────────────────────────────────────


def _render_input_panel() -> tuple[list, str, bool]:
    """Upload area, targeted extraction questions, and run button."""

    with st.container(border=True):
        st.markdown("### 1. Upload paper collection")
        st.caption("Upload one or more text-based PDFs. Batch files are processed sequentially and can be saved to PostgreSQL/Supabase.")

        upload_mode = st.radio("Upload mode", ["Single PDF", "Multiple PDFs", "Folder of PDFs"], horizontal=True)

        if upload_mode == "Single PDF":
            up = st.file_uploader("Select PDF", type=["pdf"], accept_multiple_files=False, label_visibility="collapsed")
            uploaded_files = [up] if up else []
        elif upload_mode == "Multiple PDFs":
            uploaded_files = st.file_uploader("Select PDFs", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed") or []
        else:
            try:
                uploaded_files = st.file_uploader("Select folder", type=["pdf"], accept_multiple_files="directory", label_visibility="collapsed") or []
            except TypeError:
                st.error("Your Streamlit version doesn't support folder upload. Use Multiple PDFs.")
                uploaded_files = []

        uploaded_files = sorted(uploaded_files, key=lambda f: str(getattr(f, "name", "")).lower())

        if uploaded_files:
            total_size = sum(int(getattr(f, "size", 0) or 0) for f in uploaded_files)
            st.success(f"Loaded {len(uploaded_files)} file(s), {format_bytes(total_size)}")
            rows = [
                {"#": i, "Filename": getattr(f, "name", "?"), "Size": format_bytes(getattr(f, "size", None))}
                for i, f in enumerate(uploaded_files, 1)
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=min(260, 70 + 36 * len(rows)))

    with st.container(border=True):
        st.markdown("### 2. Targeted extraction questions")
        st.caption("Edit the questions below. The targeted agent answers only from the uploaded paper and cited chunks.")
        custom_questions = st.text_area(
            "Questions",
            value=DEFAULT_CUSTOM_QUESTIONS,
            height=250,
            label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown("### 3. Start analysis")
        st.caption("Check the sidebar settings first, especially embeddings and PostgreSQL storage.")
        run_button = st.button("Run analysis", type="primary", width="stretch")

    return uploaded_files, custom_questions, run_button


def _render_workflow_panel() -> None:
    """Compact guide showing the four pipeline stages."""
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">Workflow</div>
            <div class="card-copy">A clean evidence-first process. Chunks are created first, then agents work from retrieved paper text.</div>
            <div class="workflow-step">
                <div class="step-number">1</div>
                <div><strong>Parse</strong><br><span class="small-muted">Extract page-level text and create stable chunk references.</span></div>
            </div>
            <div class="workflow-step">
                <div class="step-number">2</div>
                <div><strong>Extract</strong><br><span class="small-muted">Run specialist agents for metadata, methodology, findings, critique, and targeted questions.</span></div>
            </div>
            <div class="workflow-step">
                <div class="step-number">3</div>
                <div><strong>Verify</strong><br><span class="small-muted">Check whether claims are supported, overstated, or need safer wording.</span></div>
            </div>
            <div class="workflow-step">
                <div class="step-number">4</div>
                <div><strong>Export</strong><br><span class="small-muted">Download Markdown, CSV, and JSON outputs for review or further writing.</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">Recommended setup</div>
            <div class="card-copy">
                Use OpenRouter embeddings, vector(3072), and PostgreSQL/Supabase storage when you want Ask All Papers to retrieve from saved chunks.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Pipeline orchestration ───────────────────────────────────────────────────


def _run_pipeline(uploaded_files: list, config) -> None:
    """Run the analysis pipeline on one or more uploaded PDFs."""
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("last_persistence_summary", None)
    st.session_state.pop("last_persistence_error", None)
    st.session_state.pop("batch_results", None)

    batch_records: list[dict] = []
    total = len(uploaded_files)
    progress_bar = st.progress(0, text=f"Preparing {total} file(s)…")

    with st.status(f"Processing {total} PDF(s)…", expanded=True) as status:
        for idx, uploaded_file in enumerate(uploaded_files, 1):
            fname = str(getattr(uploaded_file, "name", f"paper_{idx}.pdf"))
            status.write(f"[{idx}/{total}] Starting: {fname}")

            record = {"filename": fname, "status": "failed", "result": None, "error": "", "persistence_summary": None, "persistence_error": None}

            try:
                pdf_bytes = uploaded_file.getvalue()
                result = analyze_paper(
                    uploaded_bytes=pdf_bytes,
                    filename=fname,
                    config=config,
                    progress_callback=lambda msg, _f=fname, _i=idx: status.write(f"[{_i}/{total}] {_f}: {msg}"),
                )
                record["result"] = result
                record["status"] = "success"
                status.write(f"[{idx}/{total}] Done: {fname}")

                if config.persist_to_database:
                    status.write(f"[{idx}/{total}] Saving to PostgreSQL…")
                    try:
                        from src.storage.persistence import persist_analysis_result
                        ps = persist_analysis_result(result=result, config=config, uploaded_bytes=pdf_bytes, original_filename=fname)
                        record["persistence_summary"] = ps
                        status.write(
                            f"[{idx}/{total}] DB chunk check: "
                            f"found {ps.get('chunks_found', 0)} chunk(s) in pipeline output; "
                            f"inserted {ps.get('chunks_saved', 0)} new chunk(s); "
                            f"database now has {ps.get('chunks_total_for_paper', 0)} chunk(s) for this paper."
                        )
                        if int(ps.get("chunks_total_for_paper", 0) or 0) > 0:
                            status.write(f"[{idx}/{total}] ✅ Chunks are stored and ready for Q&A retrieval.")
                        else:
                            status.write(f"[{idx}/{total}] ⚠️ No chunks were stored. Q&A will not have chunk context for this paper.")
                        status.write(f"[{idx}/{total}] Saved (paper_id={ps['paper_id']}).")
                    except DatabasePersistenceError as db_exc:
                        record["persistence_error"] = str(db_exc)
                        status.write(f"[{idx}/{total}] DB save failed: {db_exc}")

            except AppError as exc:
                record["error"] = str(exc)
                status.write(f"[{idx}/{total}] Failed: {fname} — {exc}")

                if config.persist_to_database:
                    status.write(f"[{idx}/{total}] Trying to store parsed chunks for Q&A despite analysis failure…")
                    try:
                        from src.pipeline import parse_uploaded_pdf, _save_debug_outputs
                        from src.storage.persistence import persist_parsed_chunks

                        parsed = parse_uploaded_pdf(uploaded_bytes=pdf_bytes, filename=fname, config=config)
                        _save_debug_outputs(parsed, config)
                        ps = persist_parsed_chunks(
                            parsed=parsed,
                            config=config,
                            uploaded_bytes=pdf_bytes,
                            original_filename=fname,
                            error_message=str(exc),
                        )
                        record["persistence_summary"] = ps
                        status.write(
                            f"[{idx}/{total}] Partial DB chunk check: "
                            f"found {ps.get('chunks_found', 0)} chunk(s); "
                            f"inserted {ps.get('chunks_saved', 0)} new chunk(s); "
                            f"database now has {ps.get('chunks_total_for_paper', 0)} chunk(s) for this paper."
                        )
                        if int(ps.get("chunks_total_for_paper", 0) or 0) > 0:
                            status.write(f"[{idx}/{total}] ✅ Chunks were stored. Q&A can retrieve this paper even though full analysis failed.")
                        else:
                            status.write(f"[{idx}/{total}] ⚠️ Chunk fallback ran, but no chunks were stored.")
                    except Exception as chunk_exc:
                        record["persistence_error"] = str(chunk_exc)
                        status.write(f"[{idx}/{total}] Could not store fallback chunks: {chunk_exc}")
            except Exception as exc:
                record["error"] = f"{exc}\n\n{traceback.format_exc()}"
                status.write(f"[{idx}/{total}] Unexpected: {fname} — {exc}")

            batch_records.append(record)
            progress_bar.progress(idx / total, text=f"Processed {idx} of {total}")

        ok_count = sum(1 for r in batch_records if r["status"] == "success")
        status.update(
            label=f"Done: {ok_count} succeeded, {total - ok_count} failed",
            state="complete" if ok_count else "error",
        )

    st.session_state["batch_results"] = batch_records
    ok_recs = [r for r in batch_records if r["status"] == "success"]
    if ok_recs:
        last = ok_recs[-1]
        st.session_state["analysis_result"] = last["result"]
        st.session_state["last_persistence_summary"] = last.get("persistence_summary")
        st.session_state["last_persistence_error"] = last.get("persistence_error")
    else:
        st.error("All files failed. See batch summary below.")


# ── Entry point ──────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={"About": "Evidence-grounded academic extraction and report generation."},
    )
    apply_academic_theme()
    ensure_runtime_config_schema_is_current()
    render_header(APP_TITLE, APP_SUBTITLE)

    left, right = st.columns([0.64, 0.36], gap="large")
    with left:
        uploaded_files, custom_questions, run_button = _render_input_panel()
    with right:
        _render_workflow_panel()

    config = render_sidebar(custom_questions)

    if run_button:
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
            st.stop()
        try:
            config.validate()
            _run_pipeline(uploaded_files, config)
        except AppError as exc:
            st.error(str(exc))
            with st.expander("Details"):
                st.code(traceback.format_exc(), language="python")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
            with st.expander("Details"):
                st.code(traceback.format_exc(), language="python")

    render_batch_results()
    render_result()

    st.markdown("---")
    st.caption("Research Evidence Studio")


if __name__ == "__main__":
    main()
