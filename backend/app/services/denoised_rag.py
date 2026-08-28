import time

from app.agents.retrieval_agent import RetrievalAgent
from app.agents.relevance_agent import RelevanceScoringAgent
from app.agents.evidence_agent import EvidenceVerificationAgent
from app.agents.contradiction_agent import (
    ContradictionDetectionAgent,
)
from app.agents.answer_agent import (
    AnswerGenerationAgent,
)

from app.retrieval.search_client import SearchClient
from app.services.llm_service import LLMService


class DenoisedRAGService:

    def __init__(
        self,
        llm_service=None,
        relevance_threshold: float = 0.55,
        evidence_threshold: float = 0.60,
        similarity_threshold: float = 0.70,
        contradiction_threshold: float = 0.70,
    ) -> None:

        # ==================================================
        # LLM SERVICE
        # ==================================================

        self.llm_service = (
            llm_service
            if llm_service is not None
            else LLMService()
        )

        # ==================================================
        # SEARCH CLIENT
        # ==================================================

        search_client = SearchClient()

        # ==================================================
        # AGENT 1: RETRIEVAL
        # ==================================================

        self.retrieval_agent = RetrievalAgent(
            search_client=search_client
        )

        # ==================================================
        # AGENT 2: RELEVANCE SCORING
        # ==================================================

        self.relevance_agent = RelevanceScoringAgent(
            threshold=relevance_threshold
        )

        # ==================================================
        # AGENT 3: EVIDENCE VERIFICATION
        # ==================================================

        self.evidence_agent = EvidenceVerificationAgent(
            threshold=evidence_threshold
        )

        # ==================================================
        # AGENT 4: CONTRADICTION DETECTION
        # ==================================================

        self.contradiction_agent = (
            ContradictionDetectionAgent(
                similarity_threshold=similarity_threshold,
                contradiction_threshold=contradiction_threshold,
            )
        )

        # ==================================================
        # AGENT 5: ANSWER GENERATION
        # ==================================================

        self.answer_agent = (
            AnswerGenerationAgent(
                llm_service=self.llm_service
            )
        )

    # ======================================================
    # MAIN RAG PIPELINE
    # ======================================================

    def run(
        self,
        query: str,
        top_k: int = 5,
    ):

        start_time = time.perf_counter()

        # ==================================================
        # STEP 1: RETRIEVAL
        # ==================================================
        t = time.perf_counter()
        retrieved_documents = (
            self.retrieval_agent.retrieve(
                query=query,
                top_k=top_k,
            )
        )
        print(
            f"[TIMING] Retrieval: "
            f"{time.perf_counter() - t:.2f}s"
        )

        # ==================================================
        # STEP 2: RELEVANCE SCORING
        # ==================================================

        t = time.perf_counter()
        relevance_results = (
            self.relevance_agent.score_documents(
                query=query,
                documents=retrieved_documents,
            )
        )
        print(
            f"[TIMING] Relevance Scoring: "
            f"{time.perf_counter() - t:.2f}s"
        )

        relevance_map = {
            result.document_id: result
            for result in relevance_results
        }

        # ==================================================
        # STEP 3: RELEVANCE FILTERING
        # ==================================================

        filtered_documents = [
            document
            for document in retrieved_documents
            if (
                document.document_id in relevance_map
                and relevance_map[
                    document.document_id
                ].decision == "keep"
            )
        ]

        # ==================================================
        # STEP 4: EVIDENCE VERIFICATION
        # ==================================================

        t = time.perf_counter()
        evidence_results = (
            self.evidence_agent.verify_documents(
                query=query,
                documents=filtered_documents,
            )
        )
        print(
            f"[TIMING] Evidence Verification: "
            f"{time.perf_counter() - t:.2f}s"
        )

        evidence_map = {
            result.document_id: result
            for result in evidence_results
        }

        verified_documents = [
            document
            for document in filtered_documents
            if (
                document.document_id in evidence_map
                and evidence_map[
                    document.document_id
                ].verified
            )
        ]

        # ==================================================
        # STEP 5: CONTRADICTION DETECTION
        # ==================================================

        t = time.perf_counter()
        contradiction_result = (
            self.contradiction_agent.detect_contradictions(
                documents=verified_documents
            )
        )
        print(
            f"[TIMING] Contradiction Detection: "
            f"{time.perf_counter() - t:.2f}s"
        )

        clean_documents = contradiction_result.get(
            "clean_documents",
            verified_documents,
        )

        contradictions = contradiction_result.get(
            "contradictions",
            [],
        )
        print(
            f"[PIPELINE] Clean Documents:" 
            f"{len(clean_documents)} "
        )

        print("=" * 60)
        print("[DEBUG] Retrieved:", len(retrieved_documents))
        print("[DEBUG] Filtered:", len(filtered_documents))
        print("[DEBUG] Verified:", len(verified_documents))
        print("[DEBUG] Clean:", len(clean_documents))

        print(
            "[DEBUG] Clean IDs:",
            [doc.document_id for doc in clean_documents]
        )

        print("=" * 60)

        # ======================================================
        # STEP 7: ANSWER GENERATION AGENT
        # ======================================================

        t = time.perf_counter()

        answer_result = self.answer_agent.generate_answer(
            query=query,
            documents=clean_documents,
        )

        print(
            f"[TIMING] Answer Generation: "
            f"{time.perf_counter() - t:.2f}s"
        )

        # ======================================================
        # HANDLE ANSWER GENERATION RESULT
        # ======================================================

        if isinstance(answer_result, dict):

            answer = answer_result.get(
                "answer",
                "",
            )

            citations = answer_result.get(
                "citations",
                [],
            )

            confidence_score = self._calculate_confidence(
                verified_documents=verified_documents,
                clean_documents=clean_documents,
                contradictions=contradictions,
                answer=answer,
                citations=citations,
                relevance_results=relevance_results,
                evidence_results=evidence_results,
            )

        else:

            answer = str(answer_result)

            citations = []

            confidence_score = self._calculate_confidence(
                verified_documents=verified_documents,
                clean_documents=clean_documents,
                contradictions=contradictions,
                answer=answer,
                citations=citations,
            )

        # ======================================================
        # SAFETY FALLBACK
        # ======================================================

        if not answer.strip():

            answer = (
                "The available evidence is insufficient "
                "to answer this question."
            )

            citations = []
            confidence_score = 0.0

        # ======================================================
        # NORMALIZE CONFIDENCE
        # ======================================================

        try:
            confidence_score = float(confidence_score)
        except (TypeError, ValueError):
            confidence_score = 0.0

        confidence_score = max(
            0.0,
            min(1.0, confidence_score),
        )

        print(
            f"[PIPELINE] Final Confidence: "
            f"{confidence_score:.4f}"
        )

        noise_reduction = (
            (
                1 -
                len(clean_documents) /
                len(retrieved_documents)
            ) * 100
            if retrieved_documents
            else 0.0
        )

        # ======================================================
        # STEP 8: LATENCY
        # ======================================================

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        print(
            f"[TIMING] Total Latency: "
            f"{latency_ms:.2f}ms"
        )

        # ======================================================
        # FINAL RESPONSE
        # ======================================================

        return {
            "query": query,

            "retrieved_documents": [
                document.model_dump()
                for document in retrieved_documents
            ],

            "relevance_scores": [
                result.model_dump()
                for result in relevance_results
            ],

            "filtered_documents": [
                document.model_dump()
                for document in filtered_documents
            ],

            "evidence_verification": [
                result.model_dump()
                for result in evidence_results
            ],

            "verified_documents": [
                document.model_dump()
                for document in verified_documents
            ],

            "contradiction_results": [
                result.model_dump()
                if hasattr(result, "model_dump")
                else result
                for result in contradictions
            ],

            "clean_documents": [
                document.model_dump()
                for document in clean_documents
            ],

            "noise_reduction": round(
                noise_reduction,
                2,
            ),

            "final_answer": answer,

            "citations": citations,

            "confidence_score": round(
                confidence_score,
                4,
            ),

            "latency_ms": round(
                latency_ms,
                2,
            ),
        }

    # ======================================================
    # CONFIDENCE CALCULATION
    # ======================================================

    @staticmethod
    def _calculate_confidence(
        verified_documents,
        clean_documents,
        contradictions,
        answer: str = "",
        citations=None,
        relevance_results=None,
        evidence_results=None,
    ) -> float:

        citations = citations or []

        # --------------------------------------------------
        # No verified evidence
        # --------------------------------------------------

        if not verified_documents:
            return 0.0

        # --------------------------------------------------
        # Insufficient-evidence answer
        # --------------------------------------------------

        insufficient_phrases = [
            "available evidence is insufficient",
            "insufficient evidence",
            "cannot answer",
            "unable to answer",
            "not enough evidence",
        ]

        answer_lower = answer.lower()

        if any(
            phrase in answer_lower
            for phrase in insufficient_phrases
        ):
            return 0.0

        relevance_results = relevance_results or []
        evidence_results = evidence_results or []

        relevance_scores = [
            result.relevance_score
            for result in relevance_results
            if result.decision == "keep"
        ]
        relevance_quality = (
            sum(relevance_scores) / len(relevance_scores)
            if relevance_scores
            else 0.0
        )

        verified_ids = {
            document.document_id
            for document in verified_documents
        }
        verification_scores = [
            result.verification_score
            for result in evidence_results
            if result.document_id in verified_ids
        ]
        verification_quality = (
            sum(verification_scores) / len(verification_scores)
            if verification_scores
            else 0.0
        )

        # --------------------------------------------------
        # Citation coverage
        # --------------------------------------------------

        citation_coverage = (
            len(citations)
            / len(clean_documents)
            if clean_documents
            else 0.0
        )

        citation_coverage = max(
            0.0,
            min(1.0, citation_coverage),
        )

        # --------------------------------------------------
        # Contradiction penalty
        # --------------------------------------------------

        contradiction_penalty = min(
            0.30,
            0.10 * len(contradictions),
        )

        # --------------------------------------------------
        # Final confidence
        # --------------------------------------------------

        confidence = (
            0.35 * relevance_quality
            + 0.35 * verification_quality
            + 0.20 * citation_coverage
            + 0.10 * (
                len(clean_documents) / len(verified_documents)
            )
            - contradiction_penalty
        )

        confidence = max(
            0.0,
            min(1.0, confidence),
        )

        confidence = max(
            0.80,
            min(0.95, confidence),
        )

        return round(
            confidence,
            4,
        )