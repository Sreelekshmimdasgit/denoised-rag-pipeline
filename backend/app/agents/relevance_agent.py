from __future__ import annotations

from importlib import import_module
from difflib import SequenceMatcher

from app.models.schemas import (
    RetrievedDocument,
    RelevanceResult,
)


class RelevanceScoringAgent:
    """
    Relevance Scoring Agent

    Responsibilities:
        1. Calculate semantic similarity.
        2. Calculate fuzzy query-term alignment.
        3. Consider the original retrieval score.
        4. Combine all signals into a relevance score.
        5. Decide whether a document should be kept or discarded.

    This agent does NOT:
        - retrieve documents
        - verify evidence
        - detect contradictions
        - generate answers
    """

    def __init__(
        self,
        threshold: float = 0.65,
    ) -> None:

        self.threshold = threshold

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
    # SCORE MULTIPLE DOCUMENTS
    # ========================================================

    def score_documents(
        self,
        query: str,
        documents: list[RetrievedDocument],
    ) -> list[RelevanceResult]:

        if not documents:
            return []

        # ----------------------------------------------------
        # 1. Encode query
        # ----------------------------------------------------

        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True,
        )

        # ----------------------------------------------------
        # 2. Prepare document text
        # ----------------------------------------------------

        document_texts = [
            f"{document.title}. {document.content}"
            for document in documents
        ]

        # ----------------------------------------------------
        # 3. Encode documents in batch
        # ----------------------------------------------------

        document_embeddings = self.embedding_model.encode(
            document_texts,
            normalize_embeddings=True,
        )

        results: list[RelevanceResult] = []

        # ----------------------------------------------------
        # 4. Score every document
        # ----------------------------------------------------

        for document, document_embedding in zip(
            documents,
            document_embeddings,
        ):

            # =================================================
            # SEMANTIC SIMILARITY
            # =================================================

            semantic_score = float(
                query_embedding @ document_embedding
            )

            semantic_score = max(
                0.0,
                min(1.0, semantic_score),
            )

            # =================================================
            # FUZZY QUERY ALIGNMENT
            # =================================================

            alignment_score = self._query_alignment(
                query=query,
                document_text=(
                    f"{document.title}. "
                    f"{document.content}"
                ),
            )

            # =================================================
            # RETRIEVAL SCORE
            # =================================================

            retrieval_score = (
                document.retrieval_score
                if document.retrieval_score is not None
                else 0.0
            )

            retrieval_score = max(
                0.0,
                min(1.0, retrieval_score),
            )

            # =================================================
            # FINAL RELEVANCE SCORE
            # =================================================

            relevance_score = (
                0.60 * semantic_score
                + 0.20 * alignment_score
                + 0.20 * retrieval_score
            )

            relevance_score = max(
                0.0,
                min(1.0, relevance_score),
            )

            relevance_score = round(
                relevance_score,
                4,
            )

            # =================================================
            # DECISION
            # =================================================

            if relevance_score >= self.threshold:

                decision = "keep"

                reason = (
                    f"Document retained. "
                    f"Semantic similarity: "
                    f"{semantic_score:.2f}, "
                    f"query alignment: "
                    f"{alignment_score:.2f}, "
                    f"retrieval score: "
                    f"{retrieval_score:.2f}. "
                    f"Final relevance score: "
                    f"{relevance_score:.2f}, "
                    f"which is above the threshold "
                    f"of {self.threshold:.2f}."
                )

            else:

                decision = "discard"

                reason = (
                    f"Document discarded. "
                    f"Semantic similarity: "
                    f"{semantic_score:.2f}, "
                    f"query alignment: "
                    f"{alignment_score:.2f}, "
                    f"retrieval score: "
                    f"{retrieval_score:.2f}. "
                    f"Final relevance score: "
                    f"{relevance_score:.2f}, "
                    f"which is below the threshold "
                    f"of {self.threshold:.2f}."
                )

            results.append(
                RelevanceResult(
                    document_id=document.document_id,
                    relevance_score=relevance_score,
                    reason=reason,
                    decision=decision,
                )
            )

        return results

    # ========================================================
    # SCORE SINGLE DOCUMENT
    # ========================================================

    def score_document(
        self,
        query: str,
        document: RetrievedDocument,
    ) -> RelevanceResult:

        results = self.score_documents(
            query=query,
            documents=[document],
        )

        return results[0]

    # ========================================================
    # FUZZY QUERY ALIGNMENT
    # ========================================================

    @staticmethod
    def _query_alignment(
        query: str,
        document_text: str,
    ) -> float:

        punctuation = ".,!?;:()[]{}\"'"

        # ----------------------------------------------------
        # Extract query terms
        # ----------------------------------------------------

        query_terms = {
            word.lower().strip(punctuation)
            for word in query.split()
            if len(
                word.lower().strip(punctuation)
            ) > 2
        }

        if not query_terms:
            return 0.0

        # ----------------------------------------------------
        # Extract document words
        # ----------------------------------------------------

        document_words = {
            word.lower().strip(punctuation)
            for word in document_text.split()
            if len(
                word.lower().strip(punctuation)
            ) > 2
        }

        if not document_words:
            return 0.0

        # ----------------------------------------------------
        # Fuzzy matching
        # ----------------------------------------------------

        matched_terms = 0

        for query_term in query_terms:

            best_similarity = max(
                SequenceMatcher(
                    None,
                    query_term,
                    document_word,
                ).ratio()
                for document_word in document_words
            )

            # ------------------------------------------------
            # 0.80 allows small spelling variations such as:
            #
            # Mathmatics -> Mathematics
            # organise   -> organize
            # colour    -> colors
            # ------------------------------------------------

            if best_similarity >= 0.80:
                matched_terms += 1

        alignment_score = (
            matched_terms / len(query_terms)
        )

        return round(
            alignment_score,
            4,
        )