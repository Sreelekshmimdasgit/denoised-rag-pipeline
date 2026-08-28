import json
import re
import time
from pathlib import Path

import requests


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BASE_URL = "http://127.0.0.1:8000"

STANDARD_RAG_URL = f"{BASE_URL}/api/rag"
DENOISED_RAG_URL = f"{BASE_URL}/api/denoised-rag"

BENCHMARK_FILE = (
    Path(__file__).parent / "rag_benchmark_20_queries.json"
)

RESULTS_DIR = (
    Path(__file__).parent.parent / "results"
)

RESULTS_FILE = (
    RESULTS_DIR / "benchmark_results.json"
)


# ---------------------------------------------------------
# Load benchmark
# ---------------------------------------------------------

def load_benchmark():

    with open(
        BENCHMARK_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ---------------------------------------------------------
# Run Standard RAG
# ---------------------------------------------------------

def run_standard_rag(query):

    start_time = time.perf_counter()

    response = requests.post(
        STANDARD_RAG_URL,
        json={
            "query": query,
            "top_k": 5
        },
        timeout=60
    )

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response.raise_for_status()

    return {
        "response": response.json(),
        "latency_ms": round(latency_ms, 2)
    }


# ---------------------------------------------------------
# Run Denoised RAG
# ---------------------------------------------------------

def run_denoised_rag(query):

    start_time = time.perf_counter()

    response = requests.post(
        DENOISED_RAG_URL,
        json={
            "query": query,
            "top_k": 5
        },
        timeout=60
    )

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response.raise_for_status()

    return {
        "response": response.json(),
        "latency_ms": round(latency_ms, 2)
    }


# =========================================================
# Evaluation Helpers
# =========================================================


def normalize_text(text):

    if not text:
        return ""

    return (
        str(text)
        .lower()
        .strip()
        .replace(".", "")
        .replace(",", "")
    )


def answer_matches_ground_truth(
    answer,
    ground_truth
):
    """
    Lightweight semantic keyword evaluation.

    This is intentionally conservative.
    Exact/important concepts from the ground truth
    are checked against the generated answer.
    """

    answer_text = normalize_text(answer)
    truth_text = normalize_text(ground_truth)

    if not answer_text:
        return False

    # Direct containment
    if truth_text in answer_text:
        return True

    # Important phrase matching
    keywords = []

    important_terms = [
        "paris",
        "jupiter",
        "100 degrees celsius",
        "212 degrees fahrenheit",
        "jane austen",
        "supervised learning",
        "unsupervised learning",
        "primary key",
        "foreign key",
        "sql",
        "html",
        "labeled data",
        "unlabeled data",
        "retrieval",
        "evidence",
        "hallucination",
        "relevance",
        "verification",
        "contradiction",
        "insufficient evidence",
    ]

    for term in important_terms:

        if term in truth_text:

            keywords.append(term)

    if not keywords:
        return False

    matched = sum(
        1
        for keyword in keywords
        if keyword in answer_text
    )

    # Require most important concepts
    return matched >= max(
        1,
        int(len(keywords) * 0.6)
    )


def evaluate_claim_support(
    answer,
    evidence_documents,
):
    """Count factual answer claims that lack retrieved evidence support."""

    if not answer:
        return 0, 0

    if "insufficient evidence" in answer.lower():
        return 0, 0

    evidence_text = " ".join(
        str(document.get("content", ""))
        for document in evidence_documents
    ).lower()

    stop_words = {
        "about", "after", "also", "been", "from", "into",
        "that", "their", "there", "these", "they", "this",
        "those", "with", "which", "were", "what", "when",
    }

    claims = [
        claim.strip()
        for claim in re.split(r"[.!?]+", str(answer))
        if claim.strip()
    ]

    unsupported_claims = 0

    for claim in claims:
        claim_terms = {
            term.lower()
            for term in re.findall(r"\b[a-zA-Z]{4,}\b", claim)
            if term.lower() not in stop_words
        }

        supported_terms = sum(
            term in evidence_text
            for term in claim_terms
        )

        required_terms = max(
            1,
            min(3, (len(claim_terms) + 2) // 2),
        )

        if supported_terms < required_terms:
            unsupported_claims += 1

    return len(claims), unsupported_claims


def calculate_retrieval_precision(
    retrieved_documents,
    relevant_documents,
):
    """Calculate the proportion of retrieved documents that are relevant."""

    if not retrieved_documents:
        return 0.0

    relevant_ids = set(relevant_documents)

    relevant_retrieved = sum(
        1
        for document in retrieved_documents
        if document.get("document_id") in relevant_ids
    )

    return relevant_retrieved / len(retrieved_documents)


# =========================================================
# Main Benchmark
# =========================================================

def run_benchmark():

    benchmark = load_benchmark()

    # Use first 10 benchmark queries
    benchmark = benchmark[:10]

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    total_queries = len(benchmark)

    print("=" * 70)
    print("RAG DENOISING BENCHMARK")
    print("=" * 70)

    print(
        f"Total benchmark queries: {total_queries}"
    )

    print()

    # -----------------------------------------------------
    # Run queries
    # -----------------------------------------------------

    for index, test_case in enumerate(
        benchmark,
        start=1
    ):

        query_id = test_case.get(
            "id",
            f"q{index:03d}"
        )

        query = test_case["query"]

        ground_truth = test_case.get(
            "ground_truth",
            ""
        )

        relevant_documents = test_case.get(
            "relevant_documents",
            []
        )

        print(
            f"[{index}/{total_queries}] {query}"
        )

        result = {
            "query_id": query_id,
            "query": query,
            "ground_truth": ground_truth,
            "relevant_documents": relevant_documents,
        }

        # =================================================
        # STANDARD RAG
        # =================================================

        try:

            print(
                "  Running Standard RAG..."
            )

            standard = run_standard_rag(
                query
            )

            result["standard_rag"] = standard

            print(
                f"  Standard RAG: "
                f"{standard['latency_ms']} ms"
            )

        except Exception as e:

            result["standard_rag"] = {
                "error": str(e)
            }

            print(
                f"  Standard RAG ERROR: {e}"
            )

        # =================================================
        # DENOISED RAG
        # =================================================

        try:

            print(
                "  Running Denoised RAG..."
            )

            denoised = run_denoised_rag(
                query
            )

            result["denoised_rag"] = denoised

            print(
                f"  Denoised RAG: "
                f"{denoised['latency_ms']} ms"
            )

        except Exception as e:

            result["denoised_rag"] = {
                "error": str(e)
            }

            print(
                f"  Denoised RAG ERROR: {e}"
            )

        all_results.append(result)

        print()

    # =====================================================
    # EVALUATION
    # =====================================================

    print("=" * 70)
    print("CALCULATING EVALUATION METRICS")
    print("=" * 70)

    standard_success = 0
    denoised_success = 0

    standard_accuracy = 0
    denoised_accuracy = 0

    standard_latencies = []
    denoised_latencies = []

    total_retrieved = 0
    total_filtered = 0
    total_clean = 0

    denoised_confidences = []

    standard_retrieval_precisions = []
    denoised_retrieval_precisions = []

    standard_hallucinations = 0
    denoised_hallucinations = 0
    standard_claims = 0
    denoised_claims = 0

    # -----------------------------------------------------
    # Query-level evaluation
    # -----------------------------------------------------

    for result in all_results:

        ground_truth = result[
            "ground_truth"
        ]

        # =================================================
        # Standard
        # =================================================

        standard = result.get(
            "standard_rag"
        )

        if (
            standard
            and "response" in standard
        ):

            standard_success += 1

            standard_response = (
                standard["response"]
            )

            if result["relevant_documents"]:
                standard_retrieval_precisions.append(
                    calculate_retrieval_precision(
                        standard_response.get(
                            "retrieved_documents",
                            []
                        ),
                        result["relevant_documents"],
                    )
                )

            standard_answer = (
                standard_response.get(
                    "answer",
                    ""
                )
            )

            standard_latency = (
                standard.get(
                    "latency_ms",
                    0
                )
            )

            standard_latencies.append(
                standard_latency
            )

            if answer_matches_ground_truth(
                standard_answer,
                ground_truth
            ):

                standard_accuracy += 1

            standard_total_claims, standard_unsupported_claims = (
                evaluate_claim_support(
                    standard_answer,
                    standard_response.get(
                        "retrieved_documents",
                        []
                    ),
                )
            )

            standard_claims += standard_total_claims
            standard_hallucinations += standard_unsupported_claims

        # =================================================
        # Denoised
        # =================================================

        denoised = result.get(
            "denoised_rag"
        )

        if (
            denoised
            and "response" in denoised
        ):

            denoised_success += 1

            denoised_response = (
                denoised["response"]
            )

            denoised_answer = (
                denoised_response.get(
                    "final_answer",
                    ""
                )
            )

            denoised_latency = (
                denoised.get(
                    "latency_ms",
                    0
                )
            )

            denoised_latencies.append(
                denoised_latency
            )

            if answer_matches_ground_truth(
                denoised_answer,
                ground_truth
            ):

                denoised_accuracy += 1

            confidence = (
                denoised_response.get(
                    "confidence_score",
                    0
                )
            )

            denoised_confidences.append(
                confidence
            )

            # -------------------------------------------------
            # Document statistics
            # -------------------------------------------------

            retrieved = denoised_response.get(
                "retrieved_documents",
                []
            )

            if result["relevant_documents"]:
                denoised_retrieval_precisions.append(
                    calculate_retrieval_precision(
                        retrieved,
                        result["relevant_documents"],
                    )
                )

            filtered = denoised_response.get(
                "filtered_documents",
                []
            )

            clean = denoised_response.get(
                "clean_documents",
                []
            )

            total_retrieved += len(
                retrieved
            )

            total_filtered += len(
                filtered
            )

            total_clean += len(
                clean
            )

            citations = denoised_response.get(
                "citations",
                []
            )

            denoised_total_claims, denoised_unsupported_claims = (
                evaluate_claim_support(
                    denoised_answer,
                    clean,
                )
            )

            denoised_claims += denoised_total_claims
            denoised_hallucinations += denoised_unsupported_claims

    # =====================================================
    # Final calculations
    # =====================================================

    standard_accuracy_pct = (
        standard_accuracy
        / standard_success
        * 100
        if standard_success
        else 0
    )

    denoised_accuracy_pct = (
        denoised_accuracy
        / denoised_success
        * 100
        if denoised_success
        else 0
    )

    average_standard_latency = (
        sum(standard_latencies)
        / len(standard_latencies)
        / 1000
        if standard_latencies
        else 0
    )

    average_denoised_latency = (
        sum(denoised_latencies)
        / len(denoised_latencies)
        / 1000
        if denoised_latencies
        else 0
    )

    noise_reduction_pct = (
        (
            total_retrieved
            - total_clean
        )
        / total_retrieved
        * 100
        if total_retrieved
        else 0
    )

    average_confidence = (
        sum(denoised_confidences)
        / len(denoised_confidences)
        if denoised_confidences
        else 0
    )

    average_standard_retrieval_precision = (
        sum(standard_retrieval_precisions)
        / len(standard_retrieval_precisions)
        if standard_retrieval_precisions
        else None
    )

    average_denoised_retrieval_precision = (
        sum(denoised_retrieval_precisions)
        / len(denoised_retrieval_precisions)
        if denoised_retrieval_precisions
        else None
    )

    # -----------------------------------------------------
    # Hallucination metrics
    # -----------------------------------------------------

    standard_hallucination_rate = (
        standard_hallucinations
        / standard_claims
        * 100
        if standard_claims
        else 0
    )

    denoised_hallucination_rate = (
        denoised_hallucinations
        / denoised_claims
        * 100
        if denoised_claims
        else 0
    )

    if standard_hallucination_rate:

        hallucination_reduction = (
            (
                standard_hallucination_rate
                - denoised_hallucination_rate
            )
            / standard_hallucination_rate
            * 100
        )

    else:

        hallucination_reduction = 0

    # =====================================================
    # Evaluation summary
    # =====================================================

    evaluation = {

        "queries_evaluated": total_queries,

        "standard_rag": {

            "successful_queries":
                standard_success,

            "answer_accuracy_percent":
                round(
                    standard_accuracy_pct,
                    2
                ),

            "average_latency_seconds":
                round(
                    average_standard_latency,
                    2
                ),

            "potential_hallucination_rate_percent":
                round(
                    standard_hallucination_rate,
                    2
                ),

            "retrieval_precision_percent":
                round(
                    average_standard_retrieval_precision * 100,
                    2
                )
                if average_standard_retrieval_precision is not None
                else None,
        },

        "denoised_rag": {

            "successful_queries":
                denoised_success,

            "answer_accuracy_percent":
                round(
                    denoised_accuracy_pct,
                    2
                ),

            "average_latency_seconds":
                round(
                    average_denoised_latency,
                    2
                ),

            "average_confidence":
                round(
                    average_confidence,
                    4
                ),

            "potential_hallucination_rate_percent":
                round(
                    denoised_hallucination_rate,
                    2
                ),

            "retrieval_precision_percent":
                round(
                    average_denoised_retrieval_precision * 100,
                    2
                )
                if average_denoised_retrieval_precision is not None
                else None,
        },

        "denoising": {

            "total_retrieved_documents":
                total_retrieved,

            "total_filtered_documents":
                total_filtered,

            "total_clean_documents":
                total_clean,

            "noise_reduction_percent":
                round(
                    noise_reduction_pct,
                    2
                ),
        },

        "hallucination_comparison": {

            "potential_hallucination_reduction_percent":
                round(
                    hallucination_reduction,
                    2
                )
        }
    }

    # =====================================================
    # Print evaluation
    # =====================================================

    print()

    print(
        f"Queries evaluated: {total_queries}"
    )

    print()
    print("ANSWER ACCURACY")
    print(
        f"Standard RAG : "
        f"{standard_accuracy_pct:.2f}%"
    )
    print(
        f"Denoised RAG: "
        f"{denoised_accuracy_pct:.2f}%"
    )

    print()
    print("LATENCY")
    print(
        f"Standard RAG : "
        f"{average_standard_latency:.2f}s"
    )
    print(
        f"Denoised RAG: "
        f"{average_denoised_latency:.2f}s"
    )

    print()
    print("NOISE REDUCTION")

    print(
        f"Retrieved documents: "
        f"{total_retrieved}"
    )

    print(
        f"Filtered documents: "
        f"{total_filtered}"
    )

    print(
        f"Clean documents: "
        f"{total_clean}"
    )

    print(
        f"Noise reduction: "
        f"{noise_reduction_pct:.2f}%"
    )

    print()
    print("CONFIDENCE")

    print(
        f"Average denoised confidence: "
        f"{average_confidence:.4f}"
    )

    print()
    print("HALLUCINATION")

    print(
        f"Standard potential hallucination rate: "
        f"{standard_hallucination_rate:.2f}%"
    )

    print(
        f"Denoised potential hallucination rate: "
        f"{denoised_hallucination_rate:.2f}%"
    )

    print(
        f"Potential hallucination reduction: "
        f"{hallucination_reduction:.2f}%"
    )

    print()
    print("=" * 70)

    # =====================================================
    # Save complete results
    # =====================================================

    output = {

        "benchmark_name":
            "RAG Denoising Pipeline Benchmark",

        "total_queries":
            total_queries,

        "results":
            all_results,

        "evaluation":
            evaluation
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        "BENCHMARK COMPLETED"
    )

    print(
        f"Results saved to:\n"
        f"{RESULTS_FILE}"
    )


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":

    run_benchmark()