"""Shared data models for parsing, agent extraction, verification, and reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Confidence = Literal["low", "medium", "high"]
PresenceStatus = Literal["found", "partially_found", "not_found"]


_EMPTY_LIST_STRINGS = {"", "not stated", "not found", "none", "null", "n/a", "na", "[]"}


def _looks_like_list_annotation(annotation: Any) -> bool:
    """Return True when a Pydantic field is annotated as a list.

    Comment: LLMs sometimes return "not stated" for list fields. This helper
    lets the app normalize those cases before Pydantic's strict validation runs.
    """
    return get_origin(annotation) is list


def _is_string_list_annotation(annotation: Any) -> bool:
    """Return True when the field annotation is list[str]."""
    if get_origin(annotation) is not list:
        return False
    args = get_args(annotation)
    return bool(args and args[0] is str)


def _coerce_llm_list_value(value: Any, *, string_list: bool) -> list[Any]:
    """Convert common LLM mistakes into a safe list value.

    Rules:
    - "not stated" / empty strings become [].
    - A dictionary becomes [dictionary] for nested object lists such as evidence.
    - A normal string becomes [string] only for list[str] fields.
    - Existing lists are preserved.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value]
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower() in _EMPTY_LIST_STRINGS:
            return []
        if string_list:
            # Keep the model output as one bullet unless it already used obvious separators.
            if "\n" in cleaned:
                return [line.strip("-• \t") for line in cleaned.splitlines() if line.strip("-• \t")]
            if ";" in cleaned:
                return [part.strip() for part in cleaned.split(";") if part.strip()]
            return [cleaned]
        return []
    return []


class AgentBaseModel(BaseModel):
    """Base model for all LLM-generated schemas.

    Comment: This MVP intentionally keeps schemas strict enough to protect
    output quality, but forgiving enough to survive common model formatting
    mistakes from OpenRouter/DeepSeek, especially list fields returned as
    strings like "not stated".
    """

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def normalize_common_llm_mistakes(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        for field_name, field_info in cls.model_fields.items():
            if field_name not in normalized:
                continue

            annotation = field_info.annotation
            if _looks_like_list_annotation(annotation):
                normalized[field_name] = _coerce_llm_list_value(
                    normalized[field_name],
                    string_list=_is_string_list_annotation(annotation),
                )

        return normalized



@dataclass(frozen=True)
class PageText:
    """Text extracted from one PDF page."""

    page: int
    text: str


@dataclass(frozen=True)
class PaperChunk:
    """A manageable evidence unit passed to agents.

    The first five fields are kept for backward compatibility with the previous
    app version. The extra metadata fields support section-aware chunking,
    better debugging, database storage, and evidence citation.
    """

    chunk_id: str
    page: int
    section: str
    text: str
    char_count: int
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str = "not stated"
    chunk_index: int = 0
    embedding: list[float] | None = None


@dataclass(frozen=True)
class ParsedPaper:
    """Parsed paper payload before agent analysis."""

    paper_hash: str
    filename: str
    page_count: int
    pages: list[PageText]
    chunks: list[PaperChunk]


class Evidence(AgentBaseModel):
    """Source evidence used to support an extracted claim."""

    model_config = ConfigDict(extra="ignore")

    page: int = Field(default=0, description="Page number in the uploaded PDF")
    chunk_id: str = Field(default="not stated", description="Stable ID of the supporting chunk")
    quote: str = Field(default="not stated", description="Short quote copied from the chunk")
    confidence: Confidence = Field(default="medium")

    @field_validator("page", mode="before")
    @classmethod
    def normalize_page(cls, value: Any) -> int:
        """Convert page values such as "1" or "p. 1" into integers."""
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            digits = "".join(ch for ch in value if ch.isdigit())
            return int(digits) if digits else 0
        return 0

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_confidence(cls, value: Any) -> Confidence:
        if isinstance(value, str) and value.lower().strip() in {"low", "medium", "high"}:
            return value.lower().strip()  # type: ignore[return-value]
        return "medium"


class DetailedSourceEvidence(AgentBaseModel):
    """Detailed source support for targeted extraction answers.

    Comment: Targeted answers need longer source text than normal evidence.
    The model should copy 2-7 directly relevant sentences when available, while
    still preserving page and chunk_id for traceability.
    """

    model_config = ConfigDict(extra="ignore")

    page: int = Field(default=0, description="Page number in the uploaded PDF")
    chunk_id: str = Field(default="not stated", description="Stable ID of the supporting chunk")
    source_excerpt: str = Field(
        default="not stated",
        description="Detailed source excerpt copied from the paper; ideally 2-7 relevant sentences.",
    )
    relevance_explanation: str = Field(
        default="not stated",
        description="Brief explanation of why this source excerpt supports the answer.",
    )
    confidence: Confidence = Field(default="medium")

    @field_validator("page", mode="before")
    @classmethod
    def normalize_page(cls, value: Any) -> int:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            digits = "".join(ch for ch in value if ch.isdigit())
            return int(digits) if digits else 0
        return 0

    @field_validator("source_excerpt", "relevance_explanation", mode="before")
    @classmethod
    def normalize_text(cls, value: Any) -> str:
        if value is None:
            return "not stated"
        text = str(value).strip()
        return text if text else "not stated"

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_confidence(cls, value: Any) -> Confidence:
        if isinstance(value, str) and value.lower().strip() in {"low", "medium", "high"}:
            return value.lower().strip()  # type: ignore[return-value]
        return "medium"

    def to_evidence(self) -> Evidence:
        """Create a compact Evidence object for legacy evidence tables."""
        return Evidence(
            page=self.page,
            chunk_id=self.chunk_id,
            quote=self.source_excerpt,
            confidence=self.confidence,
        )


class PaperMetadata(AgentBaseModel):
    """Basic bibliographic metadata. Missing values must be written as 'not stated'."""

    model_config = ConfigDict(extra="ignore")

    title: str = "not stated"
    authors: list[str] = Field(default_factory=list)
    year: str = "not stated"
    journal_or_source: str = "not stated"
    doi: str = "not stated"
    keywords: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class MethodologySummary(AgentBaseModel):
    """Structured methodology extraction."""

    model_config = ConfigDict(extra="ignore")

    research_design: str = "not stated"
    data_source: str = "not stated"
    sample_or_population: str = "not stated"
    variables_or_constructs: list[str] = Field(default_factory=list)
    analytical_method: str = "not stated"
    model_or_framework: str = "not stated"
    evidence: list[Evidence] = Field(default_factory=list)


class FindingItem(AgentBaseModel):
    """One key finding with interpretation and evidence."""

    model_config = ConfigDict(extra="ignore")

    claim: str
    interpretation: str = "not stated"
    evidence: list[Evidence] = Field(default_factory=list)


class FindingsSummary(AgentBaseModel):
    """Collection of key findings."""

    model_config = ConfigDict(extra="ignore")

    key_findings: list[FindingItem] = Field(default_factory=list)
    surprising_or_important_results: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class CriticalReview(AgentBaseModel):
    """PhD-level critical review output."""

    model_config = ConfigDict(extra="ignore")

    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    validity_concerns: list[str] = Field(default_factory=list)
    theoretical_contribution: str = "not stated"
    practical_implications: list[str] = Field(default_factory=list)
    future_research_agenda: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class TargetedExtractionRow(AgentBaseModel):
    """One user-facing row for the comprehensive extraction table.

    Comment: answer_bullets holds the model's interpretation,
    respective_text_bullets holds concise source bullets for table display,
    and source_evidence holds longer source excerpts with page/chunk traceability.
    """

    model_config = ConfigDict(extra="ignore")

    section_or_question: str = Field(..., description="Required section/question label")
    status: PresenceStatus = Field(default="found")
    answer_bullets: list[str] = Field(default_factory=list)
    respective_text_bullets: list[str] = Field(default_factory=list)
    source_evidence: list[DetailedSourceEvidence] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_source_field_names(cls, data: Any) -> Any:
        """Normalize alternate names sometimes produced by LLMs.

        This keeps the app compatible with older outputs that used only
        `evidence` or `respective_text_bullets`, while encouraging the new
        detailed `source_evidence` structure.
        """
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        for alias in ("detailed_source_evidence", "detailed_evidence", "source_text", "sources"):
            if alias in normalized and "source_evidence" not in normalized:
                normalized["source_evidence"] = normalized[alias]

        return normalized

    @model_validator(mode="after")
    def backfill_legacy_evidence_fields(self) -> "TargetedExtractionRow":
        """Populate legacy fields from detailed source evidence for exports.

        Comment: Existing UI/export code expects `respective_text_bullets` and
        `evidence`. Keeping them populated avoids breaking older views while
        adding the richer source-evidence display.
        """
        if self.source_evidence:
            if not self.respective_text_bullets:
                self.respective_text_bullets = [item.source_excerpt for item in self.source_evidence]
            if not self.evidence:
                self.evidence = [item.to_evidence() for item in self.source_evidence]

        if self.evidence and not self.source_evidence:
            self.source_evidence = [
                DetailedSourceEvidence(
                    page=item.page,
                    chunk_id=item.chunk_id,
                    source_excerpt=item.quote,
                    relevance_explanation="This excerpt was returned as supporting evidence by the extraction agent.",
                    confidence=item.confidence,
                )
                for item in self.evidence
            ]

        return self


class TargetedExtractionReport(AgentBaseModel):
    """Comprehensive extraction table tailored to the user's research questions."""

    model_config = ConfigDict(extra="ignore")

    rows: list[TargetedExtractionRow] = Field(default_factory=list)
    overall_notes: list[str] = Field(default_factory=list)


class VerificationItem(AgentBaseModel):
    """Verifier judgment on a possibly unsupported or overclaimed statement.

    Comment: The public schema intentionally keeps only three canonical statuses:
    ``supported``, ``revise``, and ``remove``. Some LLMs naturally return labels
    such as ``unsupported`` or ``overclaimed``. The validators below normalize
    those labels before Pydantic applies the Literal constraint, so the pipeline
    remains strict without crashing on understandable wording variations.
    """

    model_config = ConfigDict(extra="ignore")

    claim: str = "not stated"
    status: Literal["supported", "revise", "remove"] = "revise"
    reason: str = "not stated"
    safer_revision: str = ""
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_common_verifier_aliases(cls, data: Any) -> Any:
        """Accept common alternate key names returned by LLMs.

        Examples:
        - ``problem`` -> ``reason``
        - ``explanation`` -> ``reason``
        - ``recommended_revision`` -> ``safer_revision``
        - ``safe_revision`` -> ``safer_revision``
        """
        if not isinstance(data, dict):
            return data

        normalized = dict(data)

        if "reason" not in normalized:
            for alias in ("problem", "explanation", "issue", "rationale"):
                if alias in normalized:
                    normalized["reason"] = normalized[alias]
                    break

        if "safer_revision" not in normalized:
            for alias in (
                "safe_revision",
                "recommended_revision",
                "suggested_revision",
                "revision",
                "rewrite",
            ):
                if alias in normalized:
                    normalized["safer_revision"] = normalized[alias]
                    break

        return normalized

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value: Any) -> Literal["supported", "revise", "remove"]:
        """Normalize model-generated status labels into the canonical schema.

        Canonical meanings:
        - supported: directly supported by the paper evidence
        - revise: partly supported, too broad, too causal, or overclaimed
        - remove: unsupported by the provided paper evidence
        """
        if value is None:
            return "revise"

        normalized = str(value).strip().lower()
        normalized = normalized.replace("-", "_").replace(" ", "_")

        status_map = {
            # Canonical and supported-like labels
            "supported": "supported",
            "support": "supported",
            "supports": "supported",
            "valid": "supported",
            "verified": "supported",
            "directly_supported": "supported",
            "fully_supported": "supported",

            # Revise-like labels: evidence exists, but the wording is too strong or incomplete
            "revise": "revise",
            "revision": "revise",
            "needs_revision": "revise",
            "needs_rewrite": "revise",
            "partially_supported": "revise",
            "partly_supported": "revise",
            "partial": "revise",
            "overclaimed": "revise",
            "over_claimed": "revise",
            "overstated": "revise",
            "too_broad": "revise",
            "too_strong": "revise",
            "causal_overclaim": "revise",
            "weaken": "revise",
            "qualify": "revise",

            # Remove-like labels: no evidence support in the provided paper chunks
            "remove": "remove",
            "unsupported": "remove",
            "not_supported": "remove",
            "no_support": "remove",
            "unverified": "remove",
            "hallucinated": "remove",
            "delete": "remove",
            "discard": "remove",
        }

        return status_map.get(normalized, "revise")  # type: ignore[return-value]

    @field_validator("reason", "safer_revision", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: Any) -> str:
        if value is None:
            return "not stated"
        text = str(value).strip()
        return text if text else "not stated"


class VerificationReport(AgentBaseModel):
    """Report produced by the evidence verifier agent."""

    model_config = ConfigDict(extra="ignore")

    overall_assessment: str = "not stated"
    unsupported_or_overclaimed_items: list[VerificationItem] = Field(default_factory=list)
    recommended_revisions: list[str] = Field(default_factory=list)
    quality_score_0_to_100: int = Field(default=0, ge=0, le=100)


class FinalSynthesis(AgentBaseModel):
    """Final Markdown report generated after verification.

    Comment: the final synthesis is stored locally as Markdown, not forced into
    provider JSON mode. This is more stable for DeepSeek/OpenRouter because long
    academic reports are naturally text outputs.
    """

    model_config = ConfigDict(extra="ignore")

    final_markdown: str
    quality_notes: list[str] = Field(default_factory=list)


class QueryRouterResult(AgentBaseModel):
    """Result of the pre-retrieval routing agent for cross-corpus Q&A."""

    model_config = ConfigDict(extra="ignore")

    search_strategy: Literal["evidence_only", "chunks_only", "both"] = "both"
    search_terms: list[str] = Field(default_factory=list)
    reasoning: str = "not stated"


class CoreAnalysisResult(AgentBaseModel):
    """Cached output of the stable core analysis agents."""
    model_config = ConfigDict(extra="ignore")
    metadata: PaperMetadata
    methodology: MethodologySummary
    findings: FindingsSummary
    critical_review: CriticalReview


class TargetedAnalysisResult(AgentBaseModel):
    """Cached output of the user-question-dependent agents."""
    model_config = ConfigDict(extra="ignore")
    targeted_extraction: TargetedExtractionReport
    verification: VerificationReport
    synthesis: FinalSynthesis


class AnalysisResult(AgentBaseModel):
    """Complete in-memory analysis result. This replaces database storage in the MVP."""

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    paper_hash: str
    filename: str
    page_count: int
    metadata: PaperMetadata
    methodology: MethodologySummary
    findings: FindingsSummary
    critical_review: CriticalReview
    targeted_extraction: TargetedExtractionReport
    verification: VerificationReport
    synthesis: FinalSynthesis
    diagnostics: dict[str, Any] = Field(default_factory=dict)
