from __future__ import annotations

from importlib import import_module

from app.models.schemas import (
    RetrievedDocument,
    EvidenceResult,
)


class EvidenceVerificationAgent:
    """
    Evidence Verification Agent

    Responsibilities:
        1. Evaluate whether a document provides evidence for the query.
        2. Measure semantic support between the query and document.
        3. Evaluate source trust.
        4. Check whether the document's important terms are supported
           by other retrieved documents.
        5. Calculate an overall evidence verification score.
        6. Decide whether the document should be verified.

    This agent does NOT:
        - retrieve documents
        - calculate initial relevance
        - detect contradictions
        - generate the final answer

    Note:
        Cross-document support is used as an internal verification
        signal. The dedicated Contradiction Detection Agent will
        later handle conflicting claims.
    """

    def __init__(
        self,
        threshold: float = 0.60,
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
    # VERIFY MULTIPLE DOCUMENTS
    # ========================================================

    def verify_documents(
        self,
        query: str,
        documents: list[RetrievedDocument],
    ) -> list[EvidenceResult]:

        if not documents:
            return []

        # ----------------------------------------------------
        # Encode query
        # ----------------------------------------------------

        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True,
        )

        # ----------------------------------------------------
        # Prepare document text
        # ----------------------------------------------------

        document_texts = [
            f"{document.title}. {document.content}"
            for document in documents
        ]

        # ----------------------------------------------------
        # Encode all documents
        # ----------------------------------------------------

        document_embeddings = self.embedding_model.encode(
            document_texts,
            normalize_embeddings=True,
        )

        results: list[EvidenceResult] = []

        # ----------------------------------------------------
        # Verify each document
        # ----------------------------------------------------

        for index, (
            document,
            document_embedding,
        ) in enumerate(
            zip(
                documents,
                document_embeddings,
            )
        ):

            # =================================================
            # 1. QUERY-DOCUMENT SEMANTIC SUPPORT
            # =================================================

            semantic_score = float(
                query_embedding @ document_embedding
            )

            semantic_score = max(
                0.0,
                min(1.0, semantic_score),
            )

            # =================================================
            # 2. SOURCE TRUST
            # =================================================

            source_score = self._source_trust_score(
                document.source
            )

            # =================================================
            # 3. DIRECT CONTENT EVIDENCE
            # =================================================

            document_text = (
                f"{document.title}. "
                f"{document.content}"
            )

            evidence_score = self._evidence_content_score(
                query=query,
                document_text=document_text,
            )

            # =================================================
            # 4. CROSS-DOCUMENT SUPPORT
            # =================================================

            cross_document_score = (
                self._cross_document_support(
                    current_index=index,
                    query=query,
                    documents=documents,
                    document_embeddings=document_embeddings,
                )
            )

            # =================================================
            # 5. COMBINED VERIFICATION SCORE
            # =================================================

            verification_score = (
                0.40 * semantic_score
                + 0.20 * source_score
                + 0.20 * evidence_score
                + 0.20 * cross_document_score
            )

            verification_score = max(
                0.0,
                min(1.0, verification_score),
            )

            verification_score = round(
                verification_score,
                4,
            )

            # =================================================
            # TRUSTED SOURCE
            # =================================================

            trusted_sources = []

            if source_score >= 0.70:
                trusted_sources.append(
                    document.source
                )

            # =================================================
            # VERIFICATION DECISION
            # =================================================

            if verification_score >= self.threshold:

                verified = True

                reason = (
                    f"Evidence verified. "
                    f"Semantic support: "
                    f"{semantic_score:.2f}; "
                    f"source trust: "
                    f"{source_score:.2f}; "
                    f"content evidence: "
                    f"{evidence_score:.2f}; "
                    f"cross-document support: "
                    f"{cross_document_score:.2f}. "
                    f"Final verification score: "
                    f"{verification_score:.2f}, "
                    f"which meets the threshold "
                    f"of {self.threshold:.2f}."
                )

            else:

                verified = False

                reason = (
                    f"Evidence not verified. "
                    f"Semantic support: "
                    f"{semantic_score:.2f}; "
                    f"source trust: "
                    f"{source_score:.2f}; "
                    f"content evidence: "
                    f"{evidence_score:.2f}; "
                    f"cross-document support: "
                    f"{cross_document_score:.2f}. "
                    f"Final verification score: "
                    f"{verification_score:.2f}, "
                    f"which is below the threshold "
                    f"of {self.threshold:.2f}."
                )

            results.append(
                EvidenceResult(
                    document_id=document.document_id,
                    verified=verified,
                    verification_score=verification_score,
                    reason=reason,
                    trusted_sources=trusted_sources,
                )
            )

        return results

    # ========================================================
    # VERIFY SINGLE DOCUMENT
    # ========================================================

    def verify_document(
        self,
        query: str,
        document: RetrievedDocument,
    ) -> EvidenceResult:

        results = self.verify_documents(
            query=query,
            documents=[document],
        )

        return results[0]

    # ========================================================
    # SOURCE TRUST
    # ========================================================

    @staticmethod
    def _source_trust_score(
        source: str,
    ) -> float:

        source_lower = source.lower()

        # High-trust sources
        trusted_domains = [
            ".edu",
            ".gov",
            ".ac.",
            "wikipedia.org",
            "who.int",
            "nature.com",
            "sciencedirect.com",
            "springer.com",
            "ibm.com",
            "aws.amazon.com",
            "cloud.google.com",
        ]

        for domain in trusted_domains:

            if domain in source_lower:
                return 1.0

        # General sources
        reliable_domains = [
            ".org",
            ".com",
        ]

        for domain in reliable_domains:

            if domain in source_lower:
                return 0.75

        return 0.50

    # ========================================================
    # CONTENT EVIDENCE SCORE
    # ========================================================

    @staticmethod
    def _evidence_content_score(
        query: str,
        document_text: str,
    ) -> float:

        punctuation = ".,!?;:()[]{}\"'"

        query_terms = {
            word.lower().strip(punctuation)
            for word in query.split()
            if len(
                word.lower().strip(punctuation)
            ) > 2
        }

        if not query_terms:
            return 0.0

        document_words = {
            word.lower().strip(punctuation)
            for word in document_text.split()
        }

        matched_terms = (
            query_terms.intersection(
                document_words
            )
        )

        return round(
            len(matched_terms)
            / len(query_terms),
            4,
        )

    # ========================================================
    # CROSS DOCUMENT SUPPORT
    # ========================================================

    def _cross_document_support(
        self,
        current_index: int,
        query: str,
        documents: list[RetrievedDocument],
        document_embeddings,
    ) -> float:

        # ----------------------------------------------------
        # If there is only one document, there is nothing
        # available for cross-document verification.
        # ----------------------------------------------------

        if len(documents) <= 1:
            return 0.50

        current_embedding = (
            document_embeddings[current_index]
        )

        support_scores = []

        # ----------------------------------------------------
        # Compare current document with other documents
        # ----------------------------------------------------

        for index, other_embedding in enumerate(
            document_embeddings
        ):

            if index == current_index:
                continue

            similarity = float(
                current_embedding @ other_embedding
            )

            similarity = max(
                0.0,
                min(1.0, similarity),
            )

            support_scores.append(
                similarity
            )

        if not support_scores:
            return 0.50

        # ----------------------------------------------------
        # Use the strongest supporting document.
        # ----------------------------------------------------

        strongest_support = max(
            support_scores
        )

        return round(
            strongest_support,
            4,
        )