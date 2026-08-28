# pyright: reportMissingImports=false
import json
from pathlib import Path

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from app.api.routes.retrieval import router as retrieval_router
from app.api.routes.rag import router as rag_router
from app.api.routes.denoised_rag import router as denoised_rag_router

app = FastAPI(
    title="RAG Denoising Pipeline",
    description=(
        "Multi-agent Retrieval-Augmented Generation "
        "system with retrieval denoising."
    ),
    version="0.1.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routers
app.include_router(retrieval_router)
app.include_router(rag_router)
app.include_router(denoised_rag_router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "rag-denoising-pipeline",
    }


@app.get("/api/benchmark-results")
def benchmark_results():
    results_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "benchmark_results.json"
    )

    with results_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)["evaluation"]