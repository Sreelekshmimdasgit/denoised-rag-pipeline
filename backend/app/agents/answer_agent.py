from __future__ import annotations

import re

from app.models.schemas import RetrievedDocument


class AnswerGenerationAgent:
    """
    Answer Generation Agent

    Responsibilities:
        1. Generate an answer using only clean documents.
        2. Attach document citations.
        3. Estimate answer confidence.
        4. Refuse to invent information when evidence is insufficient.

    This agent does NOT:
        - retrieve documents
        - calculate relevance
        - verify evidence
        - detect contradictions
    """

    def __init__(self, llm_service) -> None:
        self.llm_service = llm_service

    # ========================================================
    # MAIN METHOD
    # ========================================================

    def generate_answer(
        self,
        query: str,
        documents: list[RetrievedDocument],
    ) -> dict:

        # ----------------------------------------------------
        # No clean evidence
        # ----------------------------------------------------

        if not documents:
            return {
                "answer": (
                    "The available evidence is insufficient "
                    "to answer this question."
                ),
                "citations": [],
                "confidence_score": 0.0,
            }

        # ----------------------------------------------------
        # Build context
        # ----------------------------------------------------

        context_parts = []

        for document in documents:
            context_parts.append(
                f"""
Document ID: {document.document_id}

Title: {document.title}

Source: {document.source}

Content:
{document.content}
"""
            )

        context = "\n".join(context_parts)

        # ----------------------------------------------------
        # Generate answer using LLM
        # ----------------------------------------------------

        prompt = f"""
You are the Answer Generation Agent in a
denoised Retrieval-Augmented Generation system.

Your task is to answer the user's question using
ONLY the provided clean, verified, and
contradiction-free documents.

User Question:

{query}

Clean Verified Context:

{context}

STRICT REQUIREMENTS:

1. Use ONLY information contained in the provided documents.

2. Do NOT use outside knowledge.

3. Do NOT invent, assume, or infer unsupported facts.

4. If the provided documents do not contain enough
   information to answer the question, say exactly:

The available evidence is insufficient to answer this question.

5. Every factual statement must include the document ID
   supporting that statement.

Example:

Artificial intelligence enables machines to perform
tasks that normally require human intelligence. [doc_123]

6. Only cite document IDs that actually appear in the
   provided context.

7. Do not cite documents that were removed during
   the denoising process.

8. Keep the answer concise, clear, and factual.

9. Do not include information that cannot be supported
   by the provided documents.

10. Provide a confidence score between 0 and 1 based only
    on the strength and completeness of the provided evidence.

Return your response using EXACTLY this structure:

ANSWER:
<answer>

CITATIONS:
<document IDs used>

CONFIDENCE:
<number between 0 and 1>
"""

        # ----------------------------------------------------
        # Call LLM
        # ----------------------------------------------------

        raw_response = self.llm_service.generate(prompt)

        if raw_response is None:
            raw_response = ""

        raw_response = str(raw_response).strip()

        print("\n[ANSWER AGENT] Raw LLM Response:")
        print(raw_response)

        # ----------------------------------------------------
        # Parse ANSWER
        # ----------------------------------------------------

        answer = self._extract_section(
            raw_response,
            "ANSWER:",
            "CITATIONS:",
        )

        # ----------------------------------------------------
        # Parse CITATIONS
        # ----------------------------------------------------

        citations_text = self._extract_section(
            raw_response,
            "CITATIONS:",
            "CONFIDENCE:",
        )

        # ----------------------------------------------------
        # Parse CONFIDENCE
        # ----------------------------------------------------

        confidence_score = self._extract_confidence(
            raw_response
        )

        # ----------------------------------------------------
        # Validate citations
        # ----------------------------------------------------

        valid_document_ids = {
            document.document_id
            for document in documents
        }

        citations = []

        # ----------------------------------------------------
        # Extract citations from CITATIONS section
        # ----------------------------------------------------

        for document_id in re.findall(
            r"\bdoc_[A-Za-z0-9_-]+\b",
            citations_text,
        ):
            if document_id in valid_document_ids:
                citations.append(document_id)

        # ----------------------------------------------------
        # Extract citations directly from ANSWER
        # ----------------------------------------------------

        answer_citations = re.findall(
            r"\[(doc_[A-Za-z0-9_-]+)\]",
            answer,
        )

        for document_id in answer_citations:
            if (
                document_id in valid_document_ids
                and document_id not in citations
            ):
                citations.append(document_id)

        # ----------------------------------------------------
        # Remove duplicate citations
        # ----------------------------------------------------

        citations = list(dict.fromkeys(citations))

        # ----------------------------------------------------
        # Safety fallback
        # ----------------------------------------------------

        if not answer.strip():
            answer = (
                "The available evidence is insufficient "
                "to answer this question."
            )

            confidence_score = 0.0
            citations = []

        # ----------------------------------------------------
        # Additional safety:
        # confidence should always be between 0 and 1
        # ----------------------------------------------------

        confidence_score = max(
            0.0,
            min(
                1.0,
                confidence_score,
            ),
        )

        # ----------------------------------------------------
        # Debug information
        # ----------------------------------------------------

        print("\n[ANSWER AGENT] Parsed Answer:")
        print(answer)

        print(
            f"[ANSWER AGENT] Citations: {citations}"
        )

        print(
            f"[ANSWER AGENT] Confidence: "
            f"{confidence_score}"
        )

        # ----------------------------------------------------
        # Final result
        # ----------------------------------------------------

        return {
            "answer": answer.strip(),
            "citations": citations,
            "confidence_score": round(
                confidence_score,
                4,
            ),
        }

    # ========================================================
    # SECTION EXTRACTION
    # ========================================================

    @staticmethod
    def _extract_section(
        text: str,
        start_marker: str,
        end_marker: str,
    ) -> str:

        if not text:
            return ""

        if start_marker not in text:
            return ""

        section = text.split(
            start_marker,
            1,
        )[1]

        if end_marker in section:
            section = section.split(
                end_marker,
                1,
            )[0]

        return section.strip()

    # ========================================================
    # CONFIDENCE EXTRACTION
    # ========================================================

    @staticmethod
    def _extract_confidence(
        text: str,
    ) -> float:

        if not text:
            return 0.0

        match = re.search(
            r"CONFIDENCE:\s*([01](?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )

        if not match:
            return 0.0

        try:
            confidence = float(
                match.group(1)
            )

        except (ValueError, TypeError):
            return 0.0

        return max(
            0.0,
            min(
                1.0,
                confidence,
            ),
        )