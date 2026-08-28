"""Run RAGAS evaluation against saved Standard and Denoised RAG results."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

from langchain_groq import ChatGroq
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.config.settings import settings


BASE_DIR = Path(__file__).resolve().parents[2]
BENCHMARK_RESULTS_FILE = (
    BASE_DIR / "results" / "benchmark_results.json"
)
RAGAS_RESULTS_FILE = (
    BASE_DIR / "results" / "ragas_results.json"
)


def load_saved_results() -> list[dict]:
    if not BENCHMARK_RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Run the existing benchmark first: "
            "python backend/benchmark/benchmark_runner.py"
        )

    with BENCHMARK_RESULTS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)["results"]


def build_samples(results: list[dict], pipeline: str) -> list[dict]:
    samples = []

    for result in results:
        response = result[pipeline]["response"]

        if pipeline == "standard_rag":
            answer = response.get("answer", "")
            documents = response.get(
                "retrieved_documents",
                [],
            )
        else:
            answer = response.get("final_answer", "")
            documents = response.get(
                "clean_documents",
                [],
            )

        samples.append(
            {
                "user_input": result["query"],
                "response": answer,
                "retrieved_contexts": [
                    str(document.get("content", ""))
                    for document in documents
                ],
                "reference": result.get(
                    "ground_truth",
                    "",
                ),
            }
        )

    return samples


def evaluate_pipeline(
    samples: list[dict],
    evaluator_llm: LangchainLLMWrapper,
    evaluator_embeddings: HuggingFaceEmbeddings,
) -> list[dict]:
    dataset = EvaluationDataset.from_list(samples)

    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall(),
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    return result.to_pandas().to_dict(
        orient="records"
    )


def average_scores(rows: list[dict]) -> dict:
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    averages = {}

    for metric_name in metric_names:
        values = [
            float(row[metric_name])
            for row in rows
            if row.get(metric_name) is not None
        ]

        averages[metric_name] = (
            round(sum(values) / len(values), 4)
            if values
            else None
        )

    return averages


def build_output_rows(
    samples: list[dict],
    scores: list[dict],
) -> list[dict]:
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    rows = []

    for sample, score in zip(samples, scores):
        rows.append(
            {
                "query": sample["user_input"],
                "answer": sample["response"],
                "contexts": sample["retrieved_contexts"],
                "scores": {
                    metric_name: score.get(metric_name)
                    for metric_name in metric_names
                },
            }
        )

    return rows


def run(limit: int | None = None) -> None:
    results = load_saved_results()

    if limit is not None:
        results = results[:limit]

    evaluator_llm = LangchainLLMWrapper(
        ChatGroq(
            api_key=settings.groq_api_key,
            model="openai/gpt-oss-20b",
            temperature=0.0,
        )
    )

    evaluator_embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
    )

    standard_samples = build_samples(
        results,
        "standard_rag",
    )
    denoised_samples = build_samples(
        results,
        "denoised_rag",
    )

    standard_rows = evaluate_pipeline(
        standard_samples,
        evaluator_llm,
        evaluator_embeddings,
    )
    denoised_rows = evaluate_pipeline(
        denoised_samples,
        evaluator_llm,
        evaluator_embeddings,
    )

    standard_output_rows = build_output_rows(
        standard_samples,
        standard_rows,
    )
    denoised_output_rows = build_output_rows(
        denoised_samples,
        denoised_rows,
    )

    output = {
        "source": str(BENCHMARK_RESULTS_FILE),
        "standard_rag": {
            "results": standard_output_rows,
            "averages": average_scores(standard_rows),
        },
        "denoised_rag": {
            "results": denoised_output_rows,
            "averages": average_scores(denoised_rows),
        },
    }

    RAGAS_RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with RAGAS_RESULTS_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(output, file, indent=2)

    print(json.dumps(output["standard_rag"]["averages"], indent=2))
    print(json.dumps(output["denoised_rag"]["averages"], indent=2))
    print(f"Results saved to: {RAGAS_RESULTS_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )
    arguments = parser.parse_args()
    run(arguments.limit)
