from fastapi import APIRouter  # type: ignore[import-not-found]
from pydantic import BaseModel

from app.agents.retrieval_agent import RetrievalAgent
from app.retrieval.search_client import SearchClient
from app.services.llm_service import LLMService
from app.services.standard_rag import StandardRAGService


router = APIRouter(
    prefix="/api/rag",
    tags=["Standard RAG"],
)


class RAGRequest(BaseModel):
    query: str
    top_k: int = 3


@router.post("")
def standard_rag(request: RAGRequest):

    search_client = SearchClient()

    retrieval_agent = RetrievalAgent(
        search_client=search_client
    )

    llm_service = LLMService()

    rag_service = StandardRAGService(
        retrieval_agent=retrieval_agent,
        llm_service=llm_service,
    )

    return rag_service.answer(
        query=request.query,
        top_k=request.top_k,
    )