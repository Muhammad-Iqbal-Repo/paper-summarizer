"""SQLAlchemy ORM models for PostgreSQL persistence.

These tables store uploaded papers, bibliographic metadata, extracted chunks,
analysis runs, targeted answers, source evidence, and raw agent outputs.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector


def new_uuid() -> uuid.UUID:
    """Return a UUID primary key value."""
    return uuid.uuid4()


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class Paper(Base):
    """One unique uploaded paper.

    A paper is identified by its SHA-256 hash, so uploading the same PDF again
    updates metadata/chunks rather than creating a duplicate paper row.
    """

    __tablename__ = "papers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    paper_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)

    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publication_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    journal_or_source: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    doi: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    keywords: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)

    file_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    authors: Mapped[list["PaperAuthor"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    chunks: Mapped[list["PaperChunk"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    runs: Mapped[list["ProcessingRun"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Author(Base):
    """Normalized author identity.

    The normalized name allows simple de-duplication, while full_name preserves
    the display name extracted from the paper.
    """

    __tablename__ = "authors"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    full_name: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_name: Mapped[str] = mapped_column(Text, nullable=False, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    papers: Mapped[list["PaperAuthor"]] = relationship(
        back_populates="author",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class PaperAuthor(Base):
    """Many-to-many link between papers and authors, preserving author order."""

    __tablename__ = "paper_authors"

    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        primary_key=True,
    )
    author_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("authors.id", ondelete="CASCADE"),
        primary_key=True,
    )
    author_order: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="authors")
    author: Mapped[Author] = relationship(back_populates="papers")


class PaperChunk(Base):
    """Chunk of paper text used by the agents for evidence-grounded extraction."""

    __tablename__ = "paper_chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    section_label: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    char_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(1536), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    paper: Mapped[Paper] = relationship(back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("paper_id", "chunk_id", name="uq_paper_chunks_paper_chunk_id"),
    )


class ProcessingRun(Base):
    """One completed or failed analysis run for a paper."""

    __tablename__ = "processing_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    summary_depth: Mapped[str] = mapped_column(String(50), nullable=False)
    source_detail_level: Mapped[str] = mapped_column(String(50), nullable=False)

    temperature: Mapped[float] = mapped_column(Float, default=0.1, nullable=False)
    max_chunks_per_agent: Mapped[int] = mapped_column(Integer, default=12, nullable=False)
    chunk_size: Mapped[int] = mapped_column(Integer, default=1800, nullable=False)
    chunk_overlap: Mapped[int] = mapped_column(Integer, default=250, nullable=False)
    max_output_tokens: Mapped[int] = mapped_column(Integer, default=8000, nullable=False)
    use_json_mode: Mapped[bool] = mapped_column(default=True, nullable=False)

    custom_questions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    diagnostics: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)

    status: Mapped[str] = mapped_column(String(40), default="success", nullable=False, index=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    paper: Mapped[Paper] = relationship(back_populates="runs")
    agent_outputs: Mapped[list["AgentOutput"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    targeted_answers: Mapped[list["TargetedAnswer"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AgentOutput(Base):
    """Raw and structured output from each agent in a processing run."""

    __tablename__ = "agent_outputs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    agent_name: Mapped[str] = mapped_column(String(120), nullable=False)
    output_json: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    output_markdown: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    run: Mapped[ProcessingRun] = relationship(back_populates="agent_outputs")


class TargetedAnswer(Base):
    """One row of the user-facing targeted extraction table."""

    __tablename__ = "targeted_answers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    row_order: Mapped[int] = mapped_column(Integer, nullable=False)
    category_key: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    section_or_question: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="not_found", nullable=False, index=True)
    answer_bullets: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    respective_text_bullets: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    run: Mapped[ProcessingRun] = relationship(back_populates="targeted_answers")
    evidence_items: Mapped[list["EvidenceItem"]] = relationship(
        back_populates="targeted_answer",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class EvidenceItem(Base):
    """Detailed source evidence supporting a targeted answer."""

    __tablename__ = "evidence_items"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    targeted_answer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("targeted_answers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    evidence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunk_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    confidence: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    source_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    relevance_explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    targeted_answer: Mapped[TargetedAnswer] = relationship(back_populates="evidence_items")


Index("ix_papers_title", Paper.title)
Index("ix_papers_publication_year", Paper.publication_year)
Index("ix_targeted_answers_run_order", TargetedAnswer.run_id, TargetedAnswer.row_order)
Index("ix_evidence_items_run_chunk", EvidenceItem.run_id, EvidenceItem.chunk_id)
