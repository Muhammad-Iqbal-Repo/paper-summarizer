"""End-to-end analysis pipeline for one uploaded paper.

No database is used in this MVP. Intermediate files are written to outputs/<hash>/
for debugging, caching, and manual review.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

from .agents import (
    run_critical_review_agent,
    run_findings_agent,
    run_metadata_agent,
    run_methodology_agent,
    run_synthesis_agent,
    run_targeted_extraction_agent,
    run_verifier_agent,
)
from .chunker import build_chunks, select_chunks_by_keywords
from .config import RuntimeConfig
from .exceptions import PipelineError
from .llm_client import LLMClient
from .models import AnalysisResult, CoreAnalysisResult, ParsedPaper, PaperChunk, TargetedAnalysisResult
from .pdf_parser import compute_sha256, extract_pages_from_pdf
from .semantic_search import (
    find_semantic_matches_in_chunks,
    semantic_matched_chunk_ids,
    semantic_matches_to_compact_prompt_text,
)
from .runtime_constants import PIPELINE_PROMPT_VERSION

DEFAULT_CUSTOM_QUESTIONS = """a. Does the paper talk about tax or tax authority? If yes, what kind of discussion does it talk about? Summarize anything, for example the role of tax authority to collect taxes.
b. Does it talk about third-party information/data reporting? Summarize anything related to third-party information.
c. Does it talk about self assessment system/information asymmetry? Summarize anything related to self assessment system and information asymmetry.
d. Does it talk about record linkage? Summarize anything related to record linkage."""

METADATA_KEYWORDS = [
    "title", "abstract", "author", "authors", "doi", "keywords", "journal", "corresponding author",
]

METHODOLOGY_KEYWORDS = [
    "method", "methodology", "research design", "data", "dataset", "sample", "population",
    "respondents", "participants", "variables", "constructs", "measurement", "model", "regression",
    "survey", "interview", "experiment", "case study", "statistical", "analysis",
]

FINDINGS_KEYWORDS = [
    "results", "findings", "table", "coefficient", "significant", "insignificant", "hypothesis",
    "effect", "association", "relationship", "p-value", "discussion", "robustness", "estimate",
]

CRITICAL_KEYWORDS = [
    "discussion", "conclusion", "limitations", "future research", "implications", "contribution",
    "validity", "strength", "weakness", "policy implication", "practical implication",
]

TARGETED_KEYWORDS = [
    # Standard paper-review sections
    "abstract", "introduction", "background", "objective", "purpose", "aim", "research question",
    "method", "methodology", "data", "sample", "model", "findings", "results", "contribution",
    "theoretical contribution", "academic contribution", "practical implication", "limitation", "future research",
    # User-specific interests
    "tax", "taxes", "taxation", "tax authority", "tax authorities", "tax administration", "revenue authority",
    "third-party", "third party", "third-party information", "information reporting", "data reporting",
    "self assessment", "self-assessment", "voluntary compliance", "information asymmetry", "asymmetry",
    "record linkage", "linkage", "data matching", "entity resolution", "matching", "deduplication",
]


SECTION_GROUPS: dict[str, set[str]] = {
    "metadata": {"front_matter", "abstract", "introduction"},
    "methodology": {"methodology", "section"},
    "findings": {"results", "discussion", "conclusion", "section"},
    "critical_review": {"methodology", "results", "discussion", "conclusion", "limitations", "future_work", "section"},
    "targeted_extraction": {
        "abstract", "introduction", "literature_review", "methodology", "results",
        "discussion", "conclusion", "limitations", "future_work", "section",
    },
}


def _agent_chunk_budgets(max_chunks: int, source_detail_level: str) -> dict[str, int]:
    """Return purpose-specific chunk budgets that never exceed the UI cap.

    The sidebar value is treated as the upper bound. A high-accuracy run can set
    the UI cap to 40, while cheaper agents still receive smaller budgets.
    """
    cap = max(1, int(max_chunks or 1))
    normalized = (source_detail_level or "Detailed").strip().lower()

    targeted_preferred = 35 if normalized == "standard" else 40

    return {
        "metadata": min(cap, 12),
        "methodology": min(cap, 25),
        "findings": min(cap, 30),
        "critical_review": min(cap, 25),
        "targeted_extraction": min(cap, targeted_preferred),
    }


def _chunk_sort_key(chunk: PaperChunk) -> tuple[int, int, str]:
    return (getattr(chunk, "page", 0) or 0, getattr(chunk, "chunk_index", 0) or 0, chunk.chunk_id)


def _select_chunks_by_section(chunks: list[PaperChunk], section_names: set[str], *, max_chunks: int) -> list[PaperChunk]:
    """Select chunks by detected academic section labels.

    This uses the section metadata created by the section-aware chunker. It is
    cheaper than asking every agent to inspect all chunks, and it keeps each
    agent focused on the parts of the paper it needs.
    """
    if not section_names or max_chunks <= 0:
        return []

    selected = [
        chunk for chunk in chunks
        if (getattr(chunk, "section", "") or "").strip().lower() in section_names
    ]
    return sorted(selected, key=_chunk_sort_key)[:max_chunks]


def _select_front_matter(chunks: list[PaperChunk], *, max_chunks: int) -> list[PaperChunk]:
    """Prefer first pages for bibliographic metadata extraction."""
    first_pages = [chunk for chunk in chunks if (chunk.page or 0) <= 3]
    return sorted(first_pages, key=_chunk_sort_key)[:max_chunks]


def _select_agent_chunks(
    chunks: list[PaperChunk],
    *,
    agent_name: str,
    keywords: list[str],
    budget: int,
) -> list[PaperChunk]:
    """Build a compact evidence pack for one specialist agent.

    Selection priority:
    1. Section-aware chunks for the agent's task.
    2. Keyword-matched chunks for recall.
    3. Natural paper-order fallback if the paper has poor section headings.
    """
    section_chunks = _select_chunks_by_section(
        chunks,
        SECTION_GROUPS.get(agent_name, set()),
        max_chunks=budget,
    )

    if agent_name == "metadata":
        front_matter = _select_front_matter(chunks, max_chunks=budget)
        keyword_chunks = select_chunks_by_keywords(chunks, keywords, max_chunks=budget)
        return _merge_chunks(front_matter, section_chunks, keyword_chunks, limit=budget)

    keyword_chunks = select_chunks_by_keywords(chunks, keywords, max_chunks=budget)
    fallback = sorted(chunks, key=_chunk_sort_key)[:budget]
    return _merge_chunks(section_chunks, keyword_chunks, fallback, limit=budget)


def _keyword_scan_limits(source_detail_level: str) -> tuple[int, int]:
    """Return max matches per keyword category and context window size.

    The deterministic keyword scan is free, but its text still enters the
    targeted extraction prompt. These limits keep the prompt compact while
    preserving enough source context for detailed evidence.
    """
    normalized = (source_detail_level or "Detailed").strip().lower()
    if normalized == "standard":
        return 8, 700
    if normalized == "comprehensive":
        return 15, 950
    return 12, 850


def parse_uploaded_pdf(
    *,
    uploaded_bytes: bytes,
    filename: str,
    config: RuntimeConfig,
) -> ParsedPaper:
    """Parse an uploaded PDF into pages and chunks."""
    paper_hash = compute_sha256(uploaded_bytes)

    with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_bytes)
        tmp_path = Path(tmp.name)

    try:
        pages_cache = Path("outputs") / paper_hash / "pages.json"
        chunks_cache = Path("outputs") / paper_hash / f"chunks_{config.chunk_size}_{config.chunk_overlap}.json"

        if pages_cache.exists() and chunks_cache.exists():
            pages_data = json.loads(pages_cache.read_text(encoding="utf-8"))
            chunks_data = json.loads(chunks_cache.read_text(encoding="utf-8"))
            
            from .models import PageText
            pages = [PageText(**p) for p in pages_data]
            chunks = [PaperChunk(**c) for c in chunks_data]
            
            return ParsedPaper(
                paper_hash=paper_hash,
                filename=filename,
                page_count=len(pages),
                pages=pages,
                chunks=chunks,
            )

        pages = extract_pages_from_pdf(tmp_path)
        chunks = build_chunks(
            pages=pages,
            paper_hash=paper_hash,
            chunk_size=config.chunk_size,
            overlap=config.chunk_overlap,
        )
        return ParsedPaper(
            paper_hash=paper_hash,
            filename=filename,
            page_count=len(pages),
            pages=pages,
            chunks=chunks,
        )
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _save_debug_outputs(parsed: ParsedPaper, config: RuntimeConfig, result: AnalysisResult | None = None) -> Path:
    """Write intermediate artifacts to local outputs folder.

    Comment: This replaces database persistence during the test-first MVP.
    """
    out_dir = Path("outputs") / parsed.paper_hash
    out_dir.mkdir(parents=True, exist_ok=True)

    pages_payload = [{"page": p.page, "text": p.text} for p in parsed.pages]
    chunks_payload = [
        {
            "chunk_id": c.chunk_id,
            "page": c.page,
            "page_start": c.page_start if c.page_start is not None else c.page,
            "page_end": c.page_end if c.page_end is not None else c.page,
            "section": c.section,
            "section_heading": c.section_heading,
            "chunk_index": c.chunk_index,
            "char_count": c.char_count,
            "text": c.text,
            "embedding": c.embedding,
        }
        for c in parsed.chunks
    ]

    (out_dir / "pages.json").write_text(json.dumps(pages_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    chunks_json = json.dumps(chunks_payload, ensure_ascii=False, indent=2)
    (out_dir / f"chunks_{config.chunk_size}_{config.chunk_overlap}.json").write_text(chunks_json, encoding="utf-8")
    # Keep a stable filename for database persistence and UI diagnostics.
    (out_dir / "chunks.json").write_text(chunks_json, encoding="utf-8")

    if result:
        (out_dir / "analysis_result.json").write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (out_dir / "final_summary.md").write_text(result.synthesis.final_markdown, encoding="utf-8")

    return out_dir


def _merge_chunks(*chunk_groups: list[PaperChunk], limit: int) -> list[PaperChunk]:
    """Merge chunk lists by chunk_id while preserving natural paper order."""
    merged: dict[str, PaperChunk] = {}
    for group in chunk_groups:
        for chunk in group:
            merged[chunk.chunk_id] = chunk
    return sorted(merged.values(), key=_chunk_sort_key)[:limit]


def _core_cache_key(config: RuntimeConfig) -> str:
    """Deterministic cache key for the static core analysis (parsing, chunking, 4 main agents)."""
    import hashlib as _hl
    parts = (
        f"{config.model}:{config.summary_depth}:{config.chunk_size}:"
        f"{config.chunk_overlap}:{config.max_chunks_per_agent}:{config.temperature}:{PIPELINE_PROMPT_VERSION}"
    )
    return _hl.sha256(parts.encode()).hexdigest()[:16]


def _targeted_cache_key(core_key: str, config: RuntimeConfig) -> str:
    """Deterministic cache key for the dynamic user-question dependent agents."""
    import hashlib as _hl
    parts = f"{core_key}:{config.source_detail_level}:{config.custom_questions}"
    return _hl.sha256(parts.encode()).hexdigest()[:16]


def _load_core_result(paper_hash: str, config: RuntimeConfig) -> CoreAnalysisResult | None:
    cache_path = Path("outputs") / paper_hash / f"core_{_core_cache_key(config)}.json"
    if not cache_path.exists():
        return None
    try:
        return CoreAnalysisResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_core_result(paper_hash: str, config: RuntimeConfig, result: CoreAnalysisResult) -> None:
    cache_dir = Path("outputs") / paper_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"core_{_core_cache_key(config)}.json"
    try:
        cache_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_targeted_result(paper_hash: str, config: RuntimeConfig) -> TargetedAnalysisResult | None:
    core_key = _core_cache_key(config)
    cache_path = Path("outputs") / paper_hash / f"targeted_{_targeted_cache_key(core_key, config)}.json"
    if not cache_path.exists():
        return None
    try:
        return TargetedAnalysisResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_targeted_result(paper_hash: str, config: RuntimeConfig, result: TargetedAnalysisResult) -> None:
    core_key = _core_cache_key(config)
    cache_dir = Path("outputs") / paper_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"targeted_{_targeted_cache_key(core_key, config)}.json"
    try:
        cache_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    except Exception:
        pass  # Non-critical — analysis still succeeds without cache


def _build_embedding_client(config: RuntimeConfig) -> LLMClient:
    """Build an LLMClient dedicated to embedding generation.

    Supported modes:
    - "same": reuse the selected chat provider and chat API key.
    - "Gemini": use a separate Gemini API key/model for embeddings.
    - "OpenRouter": use a separate OpenRouter API key/model for embeddings.

    OpenRouter embedding models are called through the same OpenAI-compatible
    /embeddings API used by the normal LLMClient wrapper.
    """
    provider = config.embedding_provider

    if provider == "same":
        embed_provider = config.provider
        embed_api_key = config.api_key
    elif provider in {"Gemini", "OpenRouter"}:
        embed_provider = provider
        embed_api_key = config.embedding_api_key
    else:
        raise ValueError(f"Unsupported embedding provider: {provider!r}")

    embed_config = RuntimeConfig(
        provider=embed_provider,  # type: ignore[arg-type]
        api_key=embed_api_key,
        model=config.embedding_model.strip(),
        summary_depth=config.summary_depth,
        use_json_mode=False,
        temperature=0.0,
        max_output_tokens=1024,
    )
    return LLMClient(embed_config)


def _chunks_by_ids(chunks: list[PaperChunk], chunk_ids: set[str]) -> list[PaperChunk]:
    """Return chunks whose IDs were found by deterministic keyword search."""
    if not chunk_ids:
        return []
    return [chunk for chunk in chunks if chunk.chunk_id in chunk_ids]


def analyze_paper(
    *,
    uploaded_bytes: bytes,
    filename: str,
    config: RuntimeConfig,
    progress_callback: Callable[[str], None] | None = None,
) -> AnalysisResult:
    """Run the complete multi-agent analysis pipeline."""
    started_at = time.perf_counter()

    def progress(message: str) -> None:
        if progress_callback:
            progress_callback(message)

    try:
        config.validate()
        progress("Parsing PDF and extracting text...")
        parsed = parse_uploaded_pdf(uploaded_bytes=uploaded_bytes, filename=filename, config=config)
        
        if not all(c.embedding for c in parsed.chunks) and config.embedding_provider:
            progress("Generating semantic embeddings for the paper...")
            try:
                llm_embed = _build_embedding_client(config)
                texts_to_embed = [c.text for c in parsed.chunks if not c.embedding]
                if texts_to_embed:
                    from dataclasses import replace as _dc_replace
                    embeddings = llm_embed.embed_texts(texts_to_embed)
                    emb_idx = 0
                    new_chunks = []
                    for c in parsed.chunks:
                        if not c.embedding:
                            new_chunks.append(_dc_replace(c, embedding=embeddings[emb_idx]))
                            emb_idx += 1
                        else:
                            new_chunks.append(c)
                    parsed = ParsedPaper(
                        paper_hash=parsed.paper_hash,
                        filename=parsed.filename,
                        page_count=parsed.page_count,
                        pages=parsed.pages,
                        chunks=new_chunks,
                    )
                    progress(f"Embedded {len(texts_to_embed)} chunks successfully.")
            except Exception as emb_exc:
                progress(f"Embedding skipped ({emb_exc}). Using keyword fallback.")

        debug_dir = _save_debug_outputs(parsed, config)
        progress(f"Saved local chunks: {len(parsed.chunks)} chunk(s) to {debug_dir.resolve()}")

        # R7: Return fully cached result if both core and targeted exist.
        core_cached = _load_core_result(parsed.paper_hash, config)
        targeted_cached = _load_targeted_result(parsed.paper_hash, config)
        
        if core_cached and targeted_cached:
            progress("Using fully cached analysis result (same paper, model, and settings).")
            elapsed_seconds = round(time.perf_counter() - started_at, 2)
            return AnalysisResult(
                paper_hash=parsed.paper_hash,
                filename=filename,
                page_count=parsed.page_count,
                metadata=core_cached.metadata,
                methodology=core_cached.methodology,
                findings=core_cached.findings,
                critical_review=core_cached.critical_review,
                targeted_extraction=targeted_cached.targeted_extraction,
                verification=targeted_cached.verification,
                synthesis=targeted_cached.synthesis,
                diagnostics={
                    "elapsed_seconds": elapsed_seconds,
                    "fully_cached": True,
                    "paper_hash": parsed.paper_hash,
                    "debug_output_folder": str(debug_dir),
                    "chunk_count": len(parsed.chunks),
                },
            )

        progress("Connecting to the selected LLM provider...")
        llm = LLMClient(config)
        budgets = config.agent_token_budgets

        if core_cached:
            progress("Loaded Core Analysis from cache (skipping 4 parallel agents).")
            metadata = core_cached.metadata
            methodology = core_cached.methodology
            findings = core_cached.findings
            critical_review = core_cached.critical_review
        else:
            progress("Selecting compact, section-aware evidence packs for each specialist agent...")
            max_chunks = config.max_chunks_per_agent
            agent_chunk_budgets = _agent_chunk_budgets(max_chunks, config.source_detail_level)

            metadata_chunks = _select_agent_chunks(
                parsed.chunks,
                agent_name="metadata",
                keywords=METADATA_KEYWORDS,
                budget=agent_chunk_budgets["metadata"],
            )
            methodology_chunks = _select_agent_chunks(
                parsed.chunks,
                agent_name="methodology",
                keywords=METHODOLOGY_KEYWORDS,
                budget=agent_chunk_budgets["methodology"],
            )
            findings_chunks = _select_agent_chunks(
                parsed.chunks,
                agent_name="findings",
                keywords=FINDINGS_KEYWORDS,
                budget=agent_chunk_budgets["findings"],
            )
            critical_chunks = _select_agent_chunks(
                parsed.chunks,
                agent_name="critical_review",
                keywords=CRITICAL_KEYWORDS,
                budget=agent_chunk_budgets["critical_review"],
            )

            progress("Running specialist agents in parallel...")
            agent_results: dict[str, object] = {}
            with ThreadPoolExecutor(max_workers=4) as executor:
                future_map = {
                    executor.submit(func, llm, chunks, max_tokens=max_tok): name
                    for name, (func, chunks, max_tok) in {
                        "metadata": (run_metadata_agent, metadata_chunks, budgets.metadata),
                        "methodology": (run_methodology_agent, methodology_chunks, budgets.methodology),
                        "findings": (run_findings_agent, findings_chunks, budgets.findings),
                        "critical_review": (run_critical_review_agent, critical_chunks, budgets.critical_review),
                    }.items()
                }
                for future in as_completed(future_map):
                    name = future_map[future]
                    agent_results[name] = future.result()
                    progress(f"Completed {name.replace('_', ' ')} agent.")

            metadata = agent_results["metadata"]
            methodology = agent_results["methodology"]
            findings = agent_results["findings"]
            critical_review = agent_results["critical_review"]

            progress("Saving Core Analysis cache...")
            _save_core_result(
                parsed.paper_hash, 
                config, 
                CoreAnalysisResult(
                    metadata=metadata, 
                    methodology=methodology, 
                    findings=findings, 
                    critical_review=critical_review
                )
            )

        # TARGETED PHASE (We need chunks even if targeted is cached for diagnostics)
        progress("Running semantic vector search for user-specific concepts...")
        max_chunks = config.max_chunks_per_agent
        agent_chunk_budgets = _agent_chunk_budgets(max_chunks, config.source_detail_level)
        max_matches_per_category, context_window = _keyword_scan_limits(config.source_detail_level)
        
        # Reuse the same embedding client for question vector search
        if config.embedding_provider:
            llm_search = _build_embedding_client(config)
        else:
            llm_search = LLMClient(config)
        semantic_matches = find_semantic_matches_in_chunks(
            chunks=parsed.chunks,
            custom_questions=config.custom_questions or DEFAULT_CUSTOM_QUESTIONS,
            llm=llm_search,
            max_matches_per_category=max_matches_per_category,
            context_window=context_window,
        )
        semantic_match_text = semantic_matches_to_compact_prompt_text(semantic_matches)
        semantic_matched_chunks = _chunks_by_ids(
            parsed.chunks,
            semantic_matched_chunk_ids(semantic_matches),
        )

        targeted_base_chunks = _select_agent_chunks(
            parsed.chunks,
            agent_name="targeted_extraction",
            keywords=TARGETED_KEYWORDS,
            budget=agent_chunk_budgets["targeted_extraction"],
        )
        targeted_chunks = _merge_chunks(
            semantic_matched_chunks,
            targeted_base_chunks,
            limit=agent_chunk_budgets["targeted_extraction"],
        )

        if targeted_cached:
            progress("Loaded Targeted Analysis from cache.")
            targeted_extraction = targeted_cached.targeted_extraction
            verification = targeted_cached.verification
            synthesis = targeted_cached.synthesis
        else:
            progress("Running targeted extraction table agent...")
            custom_questions = config.custom_questions.strip() or DEFAULT_CUSTOM_QUESTIONS
            targeted_extraction = run_targeted_extraction_agent(
                llm,
                chunks=targeted_chunks,
                custom_questions=custom_questions,
                source_detail_level=config.source_detail_level,
                semantic_match_text=semantic_match_text,
                max_tokens=budgets.targeted_extraction,
            )

            progress("Running evidence verifier agent over extracted evidence only...")
            verification = run_verifier_agent(
                llm,
                metadata=metadata,
                methodology=methodology,
                findings=findings,
                critical_review=critical_review,
                targeted_extraction=targeted_extraction,
                max_tokens=budgets.verifier,
            )

            progress("Generating final PhD-level synthesis...")
            synthesis = run_synthesis_agent(
                llm,
                metadata=metadata,
                methodology=methodology,
                findings=findings,
                critical_review=critical_review,
                targeted_extraction=targeted_extraction,
                verification=verification,
                max_tokens=budgets.synthesis,
            )

        elapsed_seconds = round(time.perf_counter() - started_at, 2)
        result = AnalysisResult(
            paper_hash=parsed.paper_hash,
            filename=filename,
            page_count=parsed.page_count,
            metadata=metadata,
            methodology=methodology,
            findings=findings,
            critical_review=critical_review,
            targeted_extraction=targeted_extraction,
            verification=verification,
            synthesis=synthesis,
            diagnostics={
                "chunk_count": len(parsed.chunks),
                "elapsed_seconds": elapsed_seconds,
                "provider": config.provider,
                "model": config.model,
                "summary_depth": config.summary_depth,
                "targeted_question_count": len(targeted_extraction.rows),
                "source_detail_level": config.source_detail_level,
                "core_from_cache": core_cached is not None,
                "targeted_from_cache": targeted_cached is not None,
                "semantic_match_count": len(semantic_matches),
                "semantic_matched_chunk_count": len(semantic_matched_chunks),
                "targeted_chunk_count": len(targeted_chunks),
                "debug_output_folder": str(Path("outputs") / parsed.paper_hash),
                "prompt_version": PIPELINE_PROMPT_VERSION,
                "token_usage": llm.usage_summary if not (core_cached and targeted_cached) else {},
            },
        )

        if not targeted_cached:
            progress("Saving Targeted Analysis cache...")
            _save_targeted_result(
                parsed.paper_hash,
                config,
                TargetedAnalysisResult(
                    targeted_extraction=targeted_extraction,
                    verification=verification,
                    synthesis=synthesis
                )
            )

        _save_debug_outputs(parsed, config, result)
        progress("Analysis complete.")
        return result

    except Exception as exc:
        if isinstance(exc, PipelineError):
            raise
        raise PipelineError(f"Pipeline failed. Detail: {exc}") from exc
