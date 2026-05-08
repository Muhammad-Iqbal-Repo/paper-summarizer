"""Semantic vector search for targeted paper extraction.

This module replaces the deterministic keyword scanner. It computes cosine
similarity between the user's custom questions and the paper's embedded chunks
to select the most conceptually relevant chunks, even if exact keywords are missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .models import PaperChunk
from .llm_client import LLMClient


@dataclass(frozen=True)
class SemanticMatch:
    """One semantic match found inside one paper chunk."""
    question: str
    page: int | None
    chunk_id: str
    context_excerpt: str
    similarity_score: float


def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot_product / (norm1 * norm2)


def find_semantic_matches_in_chunks(
    chunks: list[PaperChunk],
    custom_questions: str,
    llm: LLMClient,
    max_matches_per_category: int,
    context_window: int,
) -> list[SemanticMatch]:
    """Find the most semantically relevant chunks for each custom question."""
    if not chunks or not custom_questions.strip():
        return []

    # Split questions by newline to treat them as separate semantic targets
    questions = [q.strip() for q in custom_questions.strip().split("\n") if q.strip()]
    if not questions:
        return []

    # Filter out chunks without embeddings
    valid_chunks = [c for c in chunks if c.embedding]
    if not valid_chunks:
        return []

    # Get embeddings for the questions
    try:
        question_embeddings = llm.embed_texts(questions)
    except Exception:
        # If embedding fails (e.g., API limits), fallback to empty matches
        return []

    matches: list[SemanticMatch] = []
    
    for q_idx, question in enumerate(questions):
        q_emb = question_embeddings[q_idx]
        
        # Calculate similarity for all chunks
        scored_chunks = [
            (chunk, _cosine_similarity(q_emb, chunk.embedding))
            for chunk in valid_chunks
        ]
        
        # Sort by highest similarity
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # Take top N
        top_chunks = scored_chunks[:max_matches_per_category]
        
        for chunk, score in top_chunks:
            # We only keep reasonably good matches
            if score < 0.3:
                continue
                
            text = chunk.text
            excerpt = text[:context_window] + ("..." if len(text) > context_window else "")
            
            matches.append(
                SemanticMatch(
                    question=question[:50] + "...",
                    page=chunk.page_start or chunk.page,
                    chunk_id=chunk.chunk_id,
                    context_excerpt=excerpt,
                    similarity_score=round(score, 3),
                )
            )
            
    return matches


def semantic_matches_to_compact_prompt_text(matches: list[SemanticMatch]) -> str:
    """Format semantic matches into a compact string for the targeted agent prompt."""
    if not matches:
        return ""

    lines = []
    
    # Group by question
    grouped: dict[str, list[SemanticMatch]] = {}
    for match in matches:
        grouped.setdefault(match.question, []).append(match)
        
    for question, q_matches in grouped.items():
        lines.append(f"Related to: {question}")
        # Sort by highest similarity
        q_matches.sort(key=lambda m: m.similarity_score, reverse=True)
        
        for m in q_matches:
            pg = f"page {m.page}" if m.page else "unknown page"
            lines.append(f"  - [{m.chunk_id}, {pg}, sim={m.similarity_score}] {m.context_excerpt}")
        lines.append("")

    return "\n".join(lines).strip()


def semantic_matched_chunk_ids(matches: list[SemanticMatch]) -> set[str]:
    """Return the unique chunk IDs from a list of semantic matches."""
    return {match.chunk_id for match in matches}
