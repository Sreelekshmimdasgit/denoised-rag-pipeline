from __future__ import annotations

from typing import Optional, Literal

from pydantic import BaseModel, Field


# ============================================================
# RETRIEVAL MODELS
# ============================================================

class RetrievedDocument(BaseModel):
    """Standard representation of a retrieved document."""

    document_id: str
    title: str
    url: str
    content: str
    source: str

    retrieval_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class RetrievalRequest(BaseModel):
    """Request received from the frontend."""

    query: str = Field(
        ...,
        min_length=1,
        description="User's search query",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of documents to retrieve",
    )


class RetrievalResponse(BaseModel):
    """Response returned to the frontend."""

    query: str

    documents: list[RetrievedDocument]


# ============================================================
# RELEVANCE SCORING MODELS
# ============================================================

class RelevanceResult(BaseModel):
    """Relevance assessment for a retrieved document."""

    document_id: str

    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    reason: str

    decision: Literal["keep", "discard"]


# ============================================================
# EVIDENCE VERIFICATION MODELS
# ============================================================

class EvidenceResult(BaseModel):
    """Evidence verification result."""

    document_id: str

    verified: bool

    verification_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    reason: str

    trusted_sources: list[str] = Field(
        default_factory=list
    )


# ============================================================
# CONTRADICTION DETECTION MODELS
# ============================================================

class ContradictionResult(BaseModel):
    """Result of contradiction analysis."""

    document_id: str

    contradiction_detected: bool

    conflicting_document_ids: list[str] = Field(
        default_factory=list
    )

    contradiction_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    reason: str

    resolution: str


# ============================================================
# DENOISED DOCUMENT
# ============================================================

class DenoisedDocument(BaseModel):
    """Document after the denoising pipeline."""

    document_id: str
    title: str
    url: str
    content: str
    source: str

    relevance_score: float
    relevance_reason: str

    verification_score: float
    verification_reason: str

    verified: bool

    contradiction_detected: bool


# ============================================================
# DENOISED RAG RESPONSE
# ============================================================

class DenoisedRAGResponse(BaseModel):
    """Complete response from the denoised RAG pipeline."""

    query: str

    retrieved_documents: list[dict]

    filtered_documents: list[dict]

    relevance_scores: list[RelevanceResult]

    evidence_verification: list[EvidenceResult]

    contradiction_results: list[ContradictionResult]

    final_answer: str

    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    latency_ms: float