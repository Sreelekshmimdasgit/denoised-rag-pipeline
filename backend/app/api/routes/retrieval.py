from fastapi import APIRouter

from app.agents.retrieval_agent import RetrievalAgent
from app.models.schemas import (
    RetrievalRequest,
    RetrievalResponse,
)
from app.retrieval.search_client import SearchClient


router = APIRouter(
    prefix="/api/retrieval",
    tags=["Retrieval"],
)


@router.post(
    "",
    response_model=RetrievalResponse,
)
def retrieve_documents(
    request: RetrievalRequest,
) -> RetrievalResponse:

    search_client = SearchClient()

    retrieval_agent = RetrievalAgent(
        search_client=search_client
    )

    documents = retrieval_agent.retrieve(
        query=request.query,
        top_k=request.top_k,
    )

    return RetrievalResponse(
        query=request.query,
        documents=documents,
    )