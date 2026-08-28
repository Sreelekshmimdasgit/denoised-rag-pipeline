from fastapi import APIRouter  # type: ignore[import-not-found]
from pydantic import BaseModel

from app.services.denoised_rag import DenoisedRAGService


router = APIRouter(
    prefix="/api",
    tags=["Denoised RAG"]
)


service = DenoisedRAGService()


class RAGRequest(BaseModel):
    query: str
    top_k: int = 3


@router.post("/denoised-rag")
def denoised_rag(request: RAGRequest):

    return service.run(
        query=request.query,
        top_k=request.top_k
    )