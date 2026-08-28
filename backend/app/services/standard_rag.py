import time

from app.agents.retrieval_agent import RetrievalAgent
from app.services.context_builder import build_context
from app.services.llm_service import LLMService


class StandardRAGService:
    """Baseline RAG pipeline without denoising."""

    def __init__(
        self,
        retrieval_agent: RetrievalAgent,
        llm_service: LLMService,
    ) -> None:

        self.retrieval_agent = retrieval_agent
        self.llm_service = llm_service

    def answer(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict:

        start_time = time.perf_counter()

        # --------------------------------------------------
        # 1. Retrieve documents
        # --------------------------------------------------

        documents = self.retrieval_agent.retrieve(
            query=query,
            top_k=top_k,
        )

        # --------------------------------------------------
        # 2. Build context
        # --------------------------------------------------

        context = build_context(documents)

        # --------------------------------------------------
        # 3. Generate answer
        # --------------------------------------------------

        prompt = f"""
You are a reliable question-answering assistant.

Answer the user's question using ONLY the
retrieved documents provided below.

Rules:
1. Do not invent facts.
2. Do not use outside knowledge.
3. If the retrieved documents do not contain
   enough information, clearly state that.
4. Give a concise and factual answer.
5. Mention the relevant source document IDs
   when appropriate.

User Question:
{query}

Retrieved Documents:
{context}
"""

        answer = self.llm_service.generate(prompt)

        # --------------------------------------------------
        # 4. Measure latency
        # --------------------------------------------------

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # --------------------------------------------------
        # 5. Return structured result
        # --------------------------------------------------

        return {
            "query": query,
            "retrieved_documents": documents,
            "answer": answer,
            "latency_ms": round(latency_ms, 2),
        }