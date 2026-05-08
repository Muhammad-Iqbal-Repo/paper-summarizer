"""Agent functions for the MVP multi-agent paper analysis system."""

from __future__ import annotations

import json
from typing import Any

from .chunker import format_chunks_for_prompt
from .llm_client import LLMClient
from .models import (
    CriticalReview,
    FinalSynthesis,
    FindingsSummary,
    MethodologySummary,
    PaperChunk,
    PaperMetadata,
    QueryRouterResult,
    TargetedExtractionReport,
    VerificationReport,
)
from .prompts import (
    CRITICAL_REVIEW_PROMPT,
    FINDINGS_PROMPT,
    METADATA_PROMPT,
    METHODOLOGY_PROMPT,
    QUERY_ROUTER_PROMPT,
    SYNTHESIS_PROMPT,
    TARGETED_EXTRACTION_PROMPT,
    VERIFIER_PROMPT,
)


def _agent_user_prompt(instruction: str, chunks: list[PaperChunk], max_chars: int = 16_000) -> str:
    """Build a standard user prompt for extraction agents."""
    return f"""
{instruction}

Paper chunks:
{format_chunks_for_prompt(chunks, max_chars=max_chars)}
""".strip()


def run_metadata_agent(llm: LLMClient, chunks: list[PaperChunk], *, max_tokens: int | None = None) -> PaperMetadata:
    return llm.run_json_agent(
        agent_name="Metadata Agent",
        system_prompt=METADATA_PROMPT,
        user_prompt=_agent_user_prompt("Extract bibliographic metadata.", chunks, max_chars=22_000),
        schema=PaperMetadata,
        max_tokens=max_tokens,
    )


def run_query_router_agent(llm: LLMClient, question: str) -> QueryRouterResult:
    return llm.run_json_agent(
        agent_name="Query Router Agent",
        system_prompt=QUERY_ROUTER_PROMPT,
        user_prompt=f"Question:\n{question}",
        schema=QueryRouterResult,
        max_tokens=500,
    )


def run_methodology_agent(llm: LLMClient, chunks: list[PaperChunk], *, max_tokens: int | None = None) -> MethodologySummary:
    return llm.run_json_agent(
        agent_name="Methodology Agent",
        system_prompt=METHODOLOGY_PROMPT,
        user_prompt=_agent_user_prompt("Extract the research methodology.", chunks, max_chars=65_000),
        schema=MethodologySummary,
        max_tokens=max_tokens,
    )


def run_findings_agent(llm: LLMClient, chunks: list[PaperChunk], *, max_tokens: int | None = None) -> FindingsSummary:
    return llm.run_json_agent(
        agent_name="Findings Agent",
        system_prompt=FINDINGS_PROMPT,
        user_prompt=_agent_user_prompt("Extract the key findings/results.", chunks, max_chars=75_000),
        schema=FindingsSummary,
        max_tokens=max_tokens,
    )


def run_critical_review_agent(llm: LLMClient, chunks: list[PaperChunk], *, max_tokens: int | None = None) -> CriticalReview:
    return llm.run_json_agent(
        agent_name="Critical Review Agent",
        system_prompt=CRITICAL_REVIEW_PROMPT,
        user_prompt=_agent_user_prompt("Critically review the paper.", chunks, max_chars=55_000),
        schema=CriticalReview,
        max_tokens=max_tokens,
    )


def _source_detail_instruction(level: str) -> str:
    """Return precise prompt guidance for how much source text to quote.

    Comment: Keeping this in code allows the UI to control source evidence
    length without editing the prompt template each time.
    """
    normalized = (level or "Detailed").strip().lower()
    if normalized == "standard":
        return (
            "For every found or partially_found row, provide at least 5 directly relevant "
            "source sentences across source_evidence.source_excerpt items when the paper provides enough text. "
            "Use 4-5 detailed academic answer bullets. If fewer than 5 relevant source sentences exist, "
            "include all available source sentences and state that the paper provides limited evidence."
        )
    if normalized == "comprehensive":
        return (
            "For every found or partially_found row, provide at least 10 directly relevant "
            "source sentences across source_evidence.source_excerpt items when the paper provides enough text. "
            "Use 8-12 detailed academic answer bullets grounded in evidence. Prefer complete explanatory "
            "paragraphs when they directly support the answer. If fewer than 10 relevant source sentences exist, "
            "include all available source sentences and state that the paper provides limited evidence. "
            "Avoid unrelated surrounding text."
        )
    return (
        "For every found or partially_found row, provide at least 7 directly relevant "
        "source sentences across source_evidence.source_excerpt items when the paper provides enough text. "
        "Use 6-8 detailed academic answer bullets grounded in evidence. Prefer complete explanatory "
        "sentences over fragments. If fewer than 7 relevant source sentences exist, include all available "
        "source sentences and state that the paper provides limited evidence."
    )


def _targeted_context_char_limit(level: str) -> int:
    """Use more context only for the targeted agent when detailed evidence is requested."""
    normalized = (level or "Detailed").strip().lower()
    if normalized == "standard":
        return 80_000
    if normalized == "comprehensive":
        return 125_000
    return 105_000


def run_targeted_extraction_agent(
    llm: LLMClient,
    *,
    chunks: list[PaperChunk],
    custom_questions: str,
    source_detail_level: str = "Detailed",
    semantic_match_text: str = "",
    max_tokens: int | None = None,
) -> TargetedExtractionReport:
    """Run the targeted extraction agent using custom questions."""
    detail_instruction = _source_detail_instruction(source_detail_level)
    prompt = TARGETED_EXTRACTION_PROMPT.replace("{source_detail_instruction}", detail_instruction)

    # R2: semantic_match_text contains the highest-cosine-similarity chunks for the user's questions.
    user_prompt = f"""
Create the comprehensive extraction table using only the source material below.

Source evidence detail level: {source_detail_level}

User custom questions:
{custom_questions.strip() or "No additional custom questions provided."}

Semantic vector matches for the custom questions (see the provided chunks for full context):
{semantic_match_text.strip() or "No semantic matches were found above the similarity threshold."}

Paper chunks selected for general academic extraction:
{format_chunks_for_prompt(chunks, max_chars=_targeted_context_char_limit(source_detail_level))}

Strict targeted-question instruction:
- Inspect the semantic vector matches first. They are algorithmically identified as conceptually similar to your questions.
- If a category has strong semantic matches, use those source excerpts as the primary evidence.
- If a category has no semantic matches, do not infer hidden relevance. Mark it not_found unless the selected paper chunks explicitly discuss the same concept.
""".strip()

    return llm.run_json_agent(
        agent_name="Targeted Extraction Agent",
        system_prompt=prompt,
        user_prompt=user_prompt,
        schema=TargetedExtractionReport,
        max_tokens=max_tokens,
    )



def _truncate_text(value: Any, max_chars: int) -> Any:
    """Recursively truncate long strings before downstream verifier/synthesis calls.

    The extraction result stored in memory remains complete. This only compacts
    the prompt payload for later agents so they verify and synthesize from the
    extracted evidence without receiving unnecessarily large raw JSON.
    """
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return value[:max_chars].rstrip() + " ... [truncated for downstream prompt efficiency]"
    if isinstance(value, list):
        return [_truncate_text(item, max_chars) for item in value]
    if isinstance(value, dict):
        return {key: _truncate_text(item, max_chars) for key, item in value.items()}
    return value


def _compact_targeted_report(report: TargetedExtractionReport, *, excerpt_chars: int = 2200) -> dict[str, Any]:
    """Compact targeted rows, keeping only answer_bullets and source_evidence.

    R3: respective_text_bullets and legacy evidence are dropped here because they
    duplicate source_evidence content.  The full data remains on the original
    report object for UI display and exports.
    """
    rows: list[dict[str, Any]] = []

    for row in report.rows:
        compact_sources = [
            {
                "page": item.page,
                "chunk_id": item.chunk_id,
                "source_excerpt": _truncate_text(item.source_excerpt, excerpt_chars),
                "confidence": item.confidence,
            }
            for item in row.source_evidence
        ]

        rows.append(
            {
                "section_or_question": row.section_or_question,
                "status": row.status,
                "answer_bullets": row.answer_bullets,
                "source_evidence": compact_sources,
            }
        )

    return {"rows": rows, "overall_notes": report.overall_notes}


def _compact_model_output(value: Any, *, long_text_chars: int = 1400) -> Any:
    """Dump a Pydantic model and trim long evidence quotes for downstream calls."""
    dumped = value.model_dump() if hasattr(value, "model_dump") else value
    return _truncate_text(dumped, long_text_chars)

def run_verifier_agent(
    llm: LLMClient,
    *,
    metadata: PaperMetadata,
    methodology: MethodologySummary,
    findings: FindingsSummary,
    critical_review: CriticalReview,
    targeted_extraction: TargetedExtractionReport,
    max_tokens: int | None = None,
) -> VerificationReport:
    """Run a strict verifier over extracted outputs and their embedded evidence only.

    The verifier intentionally does not receive the full raw paper chunks. This
    keeps the verification step focused on whether each claim is supported by the
    evidence already extracted and cited by previous agents.
    """
    extracted_outputs: dict[str, Any] = {
        "metadata": _compact_model_output(metadata, long_text_chars=900),
        "methodology": _compact_model_output(methodology, long_text_chars=1200),
        "findings": _compact_model_output(findings, long_text_chars=1200),
        "critical_review": _compact_model_output(critical_review, long_text_chars=1200),
        "targeted_extraction": _compact_targeted_report(targeted_extraction, excerpt_chars=1800),
    }

    user_prompt = f"""
Review these extracted outputs for unsupported, overclaimed, or weakly evidenced statements.

Extracted outputs JSON:
{json.dumps(extracted_outputs, ensure_ascii=False, indent=2)}

Verification scope:
Use only the evidence already embedded inside the extracted outputs above.
Do not request or assume additional paper context. If a claim is not supported
by the extracted evidence, mark it as revise or remove.
""".strip()

    return llm.run_json_agent(
        agent_name="Evidence Verifier Agent",
        system_prompt=VERIFIER_PROMPT,
        user_prompt=user_prompt,
        schema=VerificationReport,
        max_tokens=max_tokens,
    )


def run_synthesis_agent(
    llm: LLMClient,
    *,
    metadata: PaperMetadata,
    methodology: MethodologySummary,
    findings: FindingsSummary,
    critical_review: CriticalReview,
    targeted_extraction: TargetedExtractionReport,
    verification: VerificationReport,
    max_tokens: int | None = None,
) -> FinalSynthesis:
    """Generate the final Markdown report after verification.

    Important: this uses run_text_agent, not run_json_agent. The previous JSON
    synthesis design was fragile for long Markdown reports, especially when the
    provider JSON mode was disabled or the model chose normal prose.
    """
    context: dict[str, Any] = {
        "metadata": _compact_model_output(metadata, long_text_chars=900),
        "methodology": _compact_model_output(methodology, long_text_chars=1200),
        "findings": _compact_model_output(findings, long_text_chars=1200),
        "critical_review": _compact_model_output(critical_review, long_text_chars=1200),
        "targeted_extraction": _compact_targeted_report(targeted_extraction, excerpt_chars=2200),
        "verification": _compact_model_output(verification, long_text_chars=1200),
    }

    user_prompt = f"""
Create the final Markdown report from these verified outputs.

Verified outputs JSON:
{json.dumps(context, ensure_ascii=False, indent=2)}
""".strip()

    markdown = llm.run_text_agent(
        agent_name="Final Synthesis Agent",
        system_prompt=SYNTHESIS_PROMPT,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
    )
    return FinalSynthesis(final_markdown=markdown, quality_notes=["Final synthesis generated as Markdown text."])


def run_paper_qa_agent(
    llm: LLMClient,
    *,
    paper_title: str,
    question: str,
    context_text: str,
) -> str:
    """Answer a user question about one paper from retrieved evidence only.

    This function keeps the actual LLM call inside the agents/LLM layer, while
    the Streamlit page and service layer only prepare configuration and context.
    """
    from .prompts import PAPER_QA_PROMPT

    user_prompt = f"""
Selected paper:
{paper_title}

User question:
{question}

Retrieved source context:
{context_text}

Answer using only the retrieved source context above.
""".strip()

    if hasattr(llm, "run_text_agent"):
        return llm.run_text_agent(
            agent_name="Ask This Paper Agent",
            system_prompt=PAPER_QA_PROMPT,
            user_prompt=user_prompt,
        )

    # Compatibility fallback for older llm_client.py versions. This still keeps
    # the model call inside src/agents.py rather than the Streamlit page.
    messages = [
        {"role": "system", "content": PAPER_QA_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    
    try:
        return llm._create_chat_completion(messages, use_json_mode=False)  # type: ignore[attr-defined]
    except TypeError:
        return llm._create_chat_completion(messages)  # type: ignore[attr-defined]


def run_corpus_qa_agent(
    llm: LLMClient,
    *,
    question: str,
    corpus_summary: str,
    context_text: str,
) -> str:
    """Answer a user question across all stored papers from retrieved context only."""
    from .prompts import CORPUS_QA_PROMPT

    user_prompt = f"""
User question:
{question}

Retrieved corpus summary:
{corpus_summary}

Retrieved source context:
{context_text}

Answer using only the retrieved source context above.
""".strip()

    if hasattr(llm, "run_text_agent"):
        return llm.run_text_agent(
            agent_name="Ask All Papers Agent",
            system_prompt=CORPUS_QA_PROMPT,
            user_prompt=user_prompt,
        )

    messages = [
        {"role": "system", "content": CORPUS_QA_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        return llm._create_chat_completion(messages, use_json_mode=False)  # type: ignore[attr-defined]
    except TypeError:
        return llm._create_chat_completion(messages)  # type: ignore[attr-defined]
