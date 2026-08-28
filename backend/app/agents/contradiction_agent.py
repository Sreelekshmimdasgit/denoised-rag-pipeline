from __future__ import annotations

from itertools import combinations
from importlib import import_module
import re

from app.models.schemas import (
    RetrievedDocument,
    ContradictionResult,
)


class ContradictionDetectionAgent:
    """
    Contradiction Detection Agent

    Responsibilities:
        1. Compare potentially related documents.
        2. Detect factual contradictions.
        3. Distinguish consistency from contradiction.
        4. Resolve genuine conflicts using source priority.
        5. Return a clean document set.

    This agent does NOT:
        - retrieve documents
        - calculate initial relevance
        - verify evidence
        - generate the final answer
    """

    def __init__(
        self,
        similarity_threshold: float = 0.70,
        contradiction_threshold: float = 0.85,
    ) -> None:

        self.similarity_threshold = similarity_threshold
        self.contradiction_threshold = contradiction_threshold

        try:
            sentence_transformers = import_module(
                "sentence_transformers"
            )

        except ImportError as exc:

            raise ImportError(
                "sentence-transformers is required. "
                "Install it using: "
                "pip install sentence-transformers"
            ) from exc

        self.embedding_model = (
            sentence_transformers.SentenceTransformer(
                "all-MiniLM-L6-v2"
            )
        )

    # ========================================================
    # MAIN METHOD
    # ========================================================

    def detect_contradictions(
        self,
        documents: list[RetrievedDocument],
    ) -> dict:

        if not documents:
            return {
                "contradictions": [],
                "clean_documents": [],
            }

        if len(documents) == 1:
            return {
                "contradictions": [
                    ContradictionResult(
                        document_id=documents[0].document_id,
                        contradiction_detected=False,
                        conflicting_document_ids=[],
                        reason="Only one document was available, so no cross-document contradiction could be detected.",
                        resolution="No conflict detected.",
                    )
                ],
                "clean_documents": documents,
            }

        # ----------------------------------------------------
        # Encode documents
        # ----------------------------------------------------

        document_texts = [
            f"{document.title}. {document.content}"
            for document in documents
        ]

        embeddings = self.embedding_model.encode(
            document_texts,
            normalize_embeddings=True,
        )

        contradiction_results: dict[str, ContradictionResult] = {}

        rejected_ids: set[str] = set()

        # ----------------------------------------------------
        # Compare document pairs
        # ----------------------------------------------------

        for index_a, index_b in combinations(
            range(len(documents)),
            2,
        ):

            document_a = documents[index_a]
            document_b = documents[index_b]

            embedding_a = embeddings[index_a]
            embedding_b = embeddings[index_b]

            similarity_score = float(
                embedding_a @ embedding_b
            )

            similarity_score = max(
                0.0,
                min(1.0, similarity_score),
            )

            similarity_score = round(
                similarity_score,
                4,
            )

            # ------------------------------------------------
            # Only compare semantically related documents
            # ------------------------------------------------

            if similarity_score < self.similarity_threshold:
                continue

            # ------------------------------------------------
            # Analyze contradiction
            # ------------------------------------------------

            analysis = self._analyze_contradiction(
                document_a=document_a,
                document_b=document_b,
            )

            contradiction_score = analysis[
                "contradiction_score"
            ]

            is_contradiction = analysis[
                "is_contradiction"
            ]

            if not is_contradiction:
                continue

            # ------------------------------------------------
            # Select preferred document
            # ------------------------------------------------

            preferred_document = (
                self._select_preferred_document(
                    document_a,
                    document_b,
                )
            )

            rejected_document = (
                document_b
                if preferred_document.document_id
                == document_a.document_id
                else document_a
            )

            rejected_ids.add(
                rejected_document.document_id
            )

            # ------------------------------------------------
            # Create result for BOTH documents
            # ------------------------------------------------

            preferred_result = ContradictionResult(
                document_id=preferred_document.document_id,
                contradiction_detected=True,
                contradiction_score=contradiction_score,
                conflicting_document_ids=[
                    rejected_document.document_id
                ],
                reason=(
                    f"Contradiction detected with "
                    f"{rejected_document.document_id}. "
                    f"Similarity score: "
                    f"{similarity_score:.2f}; "
                    f"contradiction score: "
                    f"{contradiction_score:.2f}. "
                    f"{analysis['reason']}"
                ),
                resolution=(
                    f"Preferred this document because its "
                    f"source has higher priority or, when "
                    f"priorities are equal, a stronger "
                    f"retrieval score."
                ),
            )

            rejected_result = ContradictionResult(
                document_id=rejected_document.document_id,
                contradiction_detected=True,
                contradiction_score=contradiction_score,
                conflicting_document_ids=[
                    preferred_document.document_id
                ],
                reason=(
                    f"Contradiction detected with "
                    f"{preferred_document.document_id}. "
                    f"Similarity score: "
                    f"{similarity_score:.2f}; "
                    f"contradiction score: "
                    f"{contradiction_score:.2f}. "
                    f"{analysis['reason']}"
                ),
                resolution=(
                    f"Document rejected in favor of "
                    f"{preferred_document.document_id} "
                    f"because the preferred source has "
                    f"higher authority or retrieval score."
                ),
            )

            contradiction_results[
                preferred_document.document_id
            ] = preferred_result

            contradiction_results[
                rejected_document.document_id
            ] = rejected_result

        # ----------------------------------------------------
        # Add non-conflicting documents
        # ----------------------------------------------------

        for document in documents:

            if document.document_id not in contradiction_results:

                contradiction_results[
                    document.document_id
                ] = ContradictionResult(
                    document_id=document.document_id,
                    contradiction_detected=False,
                    contradiction_score=0.0,
                    conflicting_document_ids=[],
                    reason=(
                        "No factual contradiction was detected "
                        "with the other semantically related "
                        "documents."
                    ),
                    resolution=(
                        "Document retained."
                    ),
                )

        # ----------------------------------------------------
        # Build clean document set
        # ----------------------------------------------------

        clean_documents = [
            document
            for document in documents
            if document.document_id not in rejected_ids
        ]

        return {
            "contradictions": list(
                contradiction_results.values()
            ),
            "clean_documents": clean_documents,
        }

    # ========================================================
    # CONTRADICTION ANALYSIS
    # ========================================================

    def _analyze_contradiction(
        self,
        document_a: RetrievedDocument,
        document_b: RetrievedDocument,
    ) -> dict:

        text_a = (
            f"{document_a.title}\n"
            f"{document_a.content[:5000]}"
        )

        text_b = (
            f"{document_b.title}\n"
            f"{document_b.content[:5000]}"
        )

        # ----------------------------------------------------
        # 1. Explicit negation
        # ----------------------------------------------------

        negation_score = self._negation_contradiction_score(
            text_a,
            text_b,
        )

        # ----------------------------------------------------
        # 2. Numeric / date contradiction
        # ----------------------------------------------------

        numeric_score = self._numeric_contradiction_score(
            text_a,
            text_b,
        )

        # ----------------------------------------------------
        # 3. Explicit contradiction language
        # ----------------------------------------------------

        phrase_score = self._contradiction_phrase_score(
            text_a,
            text_b,
        )

        # ----------------------------------------------------
        # Combine signals
        # ----------------------------------------------------

        contradiction_score = max(
            negation_score,
            numeric_score,
            phrase_score,
        )

        contradiction_score = min(
            1.0,
            contradiction_score,
        )

        is_contradiction = (
            contradiction_score
            >= self.contradiction_threshold
        )

        if is_contradiction:

            reasons = []

            if negation_score >= 0.70:
                reasons.append(
                    "opposing positive and negative claims"
                )

            if numeric_score >= 0.70:
                reasons.append(
                    "conflicting numeric or date values"
                )

            if phrase_score >= 0.70:
                reasons.append(
                    "explicit contradiction language"
                )

            reason = (
                "The documents contain "
                + ", ".join(reasons)
                + "."
            )

        else:

            reason = (
                "The documents are semantically related "
                "but no strong contradictory factual claim "
                "was detected."
            )

        return {
            "is_contradiction": is_contradiction,
            "contradiction_score": round(
                contradiction_score,
                4,
            ),
            "reason": reason,
        }

    # ========================================================
    # NEGATION DETECTION
    # ========================================================

    @staticmethod
    def _negation_contradiction_score(
        text_a: str,
        text_b: str,
    ) -> float:

        lower_a = text_a.lower()
        lower_b = text_b.lower()

        explicit_pairs = [
            ("true", "false"),
            ("correct", "incorrect"),
            ("possible", "impossible"),
            ("valid", "invalid"),
            ("allowed", "not allowed"),
            ("supported", "not supported"),
            ("exists", "does not exist"),
        ]

        for positive, negative in explicit_pairs:

            if (
                positive in lower_a
                and negative in lower_b
            ) or (
                negative in lower_a
                and positive in lower_b
            ):

                return 0.90

        return 0.0

    # ========================================================
    # NUMERIC / DATE CONTRADICTION
    # ========================================================

    @staticmethod
    def _numeric_contradiction_score(
        text_a: str,
        text_b: str,
    ) -> float:

        contradiction_patterns = [
            r"\bnot\s+\d+(?:\.\d+)?\b",
            r"\bincorrectly\s+reported\b",
            r"\bincorrect\s+value\b",
            r"\bwrong\s+value\b",
            r"\bcontradicts\b",
            r"\bcontradictory\b",
        ]

        combined_text = (
            text_a.lower() + " " + text_b.lower()
        )

        matches = sum(
            bool(re.search(pattern, combined_text))
            for pattern in contradiction_patterns
        )

        if matches >= 2:
            return 0.80

        return 0.0

    # ========================================================
    # CONTRADICTION PHRASES
    # ========================================================

    @staticmethod
    def _contradiction_phrase_score(
        text_a: str,
        text_b: str,
    ) -> float:

        contradiction_phrases = [
            "however",
            "in contrast",
            "contrary to",
            "unlike",
            "not true",
            "incorrect",
            "false",
            "disputed",
            "instead",
            "contradicts",
            "contradictory",
        ]

        lower_a = text_a.lower()
        lower_b = text_b.lower()

        count = sum(
            1
            for phrase in contradiction_phrases
            if (
                phrase in lower_a
                or phrase in lower_b
            )
        )

        if count >= 2:
            return 0.80

        return 0.0

    # ========================================================
    # SOURCE PRIORITY
    # ========================================================

    @staticmethod
    def _source_priority(
        source: str,
    ) -> int:

        source_lower = source.lower()

        # ----------------------------------------------------
        # Government / educational
        # ----------------------------------------------------

        if (
            ".gov" in source_lower
            or ".edu" in source_lower
            or ".ac." in source_lower
        ):
            return 5

        # ----------------------------------------------------
        # Highly authoritative
        # ----------------------------------------------------

        authoritative_sources = [
            "who.int",
            "nature.com",
            "sciencedirect.com",
            "springer.com",
            "ieee.org",
            "nist.gov",
        ]

        for domain in authoritative_sources:

            if domain in source_lower:
                return 5

        # ----------------------------------------------------
        # Major technology / research organizations
        # ----------------------------------------------------

        trusted_sources = [
            "google.com",
            "cloud.google.com",
            "aws.amazon.com",
            "ibm.com",
            "microsoft.com",
        ]

        for domain in trusted_sources:

            if domain in source_lower:
                return 4

        # ----------------------------------------------------
        # Wikipedia / organizations
        # ----------------------------------------------------

        if (
            "wikipedia.org" in source_lower
            or ".org" in source_lower
        ):
            return 3

        # ----------------------------------------------------
        # General commercial sources
        # ----------------------------------------------------

        if ".com" in source_lower:
            return 2

        return 1

    # ========================================================
    # SELECT PREFERRED DOCUMENT
    # ========================================================

    @classmethod
    def _select_preferred_document(
        cls,
        document_a: RetrievedDocument,
        document_b: RetrievedDocument,
    ) -> RetrievedDocument:

        priority_a = cls._source_priority(
            document_a.source
        )

        priority_b = cls._source_priority(
            document_b.source
        )

        if priority_a > priority_b:
            return document_a

        if priority_b > priority_a:
            return document_b

        # ----------------------------------------------------
        # Equal source priority -> retrieval score
        # ----------------------------------------------------

        score_a = (
            document_a.retrieval_score
            or 0.0
        )

        score_b = (
            document_b.retrieval_score
            or 0.0
        )

        if score_a >= score_b:
            return document_a

        return document_b