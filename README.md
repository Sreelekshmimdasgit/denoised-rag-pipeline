-Denoised Multi-Agent RAG Pipeline-

An evidence-first Retrieval-Augmented Generation system that intelligently filters, verifies, and denoises retrieved context before LLM answer generation.

This project implements a Multi-Agent RAG architecture designed to improve answer quality, reduce noisy context, control hallucinations, and provide transparent evidence-backed responses.

It also includes a Standard RAG vs Denoised RAG benchmark and RAGAS-based evaluation to measure the impact of the denoising pipeline.

-Project Highlights-

5 specialized AI agents working as a coordinated RAG pipeline.

Intelligent document relevance scoring and filtering.

Evidence verification before information reaches the LLM.

Cross-document contradiction detection.

Source-aware conflict resolution.

Grounded answer generation using only the final clean evidence.

Document-level citations for generated answers.

Confidence scoring for every final response.

Complete Standard RAG vs Denoised RAG benchmarking.

RAGAS evaluation for RAG-specific quality assessment.

Detailed pipeline timing and latency monitoring.

FastAPI backend with a frontend evaluation interface.

Transparent API output exposing the complete denoising process.

1. Project Overview

In a conventional RAG system, retrieved documents are often passed directly to the LLM.

The quality of the final answer therefore depends heavily on the quality of the retrieved context.

This project introduces an additional denoising layer between retrieval and generation.

Instead of:

Query → Retrieval → LLM → Answer

the system follows:

Query
  ↓
Retrieval
  ↓
Relevance Scoring
  ↓
Relevance Filtering
  ↓
Evidence Verification
  ↓
Contradiction Detection
  ↓
Clean Evidence
  ↓
Answer Generation
  ↓
Answer + Citations + Confidence

The central design principle is:

Only evidence that survives the denoising pipeline should be used for final answer generation.

2. System Architecture

Multi-Agent Architecture

                         USER QUERY
                              |
                              v
                  +-----------------------+
                  |   Retrieval Agent     |
                  +-----------------------+
                              |
                              v
                  +-----------------------+
                  | Relevance Scoring     |
                  |       Agent           |
                  +-----------------------+
                              |
                              v
                  +-----------------------+
                  | Relevance Filtering   |
                  +-----------------------+
                              |
                              v
                  +-----------------------+
                  | Evidence Verification |
                  |       Agent           |
                  +-----------------------+
                              |
                              v
                  +-----------------------+
                  | Contradiction         |
                  | Detection Agent       |
                  +-----------------------+
                              |
                              v
                  +-----------------------+
                  |  Clean / Denoised     |
                  |      Documents        |
                  +-----------------------+
                              |
                              v
                  +-----------------------+
                  | Answer Generation     |
                  |       Agent           |
                  +-----------------------+
                              |
                              v
                +---------------------------+
                | Final Answer              |
                | Citations                 |
                | Confidence Score           |
                +---------------------------+

Each agent has a focused responsibility, making the system modular, transparent, and easier to evaluate.

3. Agents

3.1 Retrieval Agent

The Retrieval Agent is responsible for obtaining candidate documents for the user query.

Responsibilities

Query the configured search/retrieval source.

Retrieve candidate documents.

Preserve document metadata.

Return retrieval scores.

Provide the initial context for downstream agents.

Output

Retrieved Documents
Document ID
Title
URL / Source
Content
Retrieval Score

3.2 Relevance Scoring Agent

The Relevance Scoring Agent determines how closely each retrieved document relates to the user's query.

It combines signals including:

Semantic similarity

Query alignment

Retrieval score

Each document receives a normalized relevance score.

Default threshold

0.55

Documents that do not meet the configured threshold are removed before evidence verification.

This provides the first major noise-reduction stage.

3.3 Evidence Verification Agent

After relevance filtering, the remaining documents are evaluated for evidence quality.

The agent considers:

Semantic support

Source trust

Content evidence

Cross-document support

Default threshold

0.60

Only documents that pass evidence verification proceed to contradiction detection.

This creates an evidence-first generation workflow.

3.4 Contradiction Detection Agent

The Contradiction Detection Agent compares semantically related documents to identify potential factual conflicts.

The implementation combines multiple signals:

Sentence-transformer embeddings

Semantic similarity

Explicit negation detection

Numeric and date comparison

Contradiction-language heuristics

Source priority

Retrieval score

Default thresholds

Similarity Threshold:       0.70
Contradiction Threshold:    0.70

When a genuine conflict is detected, the system selects the preferred document using source authority and retrieval relevance.

The result is a cleaner evidence set for final generation.

3.5 Answer Generation Agent

The Answer Generation Agent receives only the final clean document set.

It is responsible for:

Constructing the final evidence context.

Generating an evidence-grounded answer.

Attaching document citations.

Validating citation IDs.

Producing a confidence score.

Handling insufficient evidence safely.

The generation prompt explicitly instructs the LLM to avoid unsupported facts and outside knowledge.

4. End-to-End Denoising Pipeline

The complete pipeline consists of the following stages:

Stage 1 — Retrieval

Retrieve the top-K candidate documents.

Stage 2 — Relevance Scoring

Assign relevance scores and reasoning to each document.

Stage 3 — Relevance Filtering

Remove documents that do not satisfy the relevance threshold.

Stage 4 — Evidence Verification

Verify the evidentiary strength of the remaining documents.

Stage 5 — Contradiction Detection

Compare verified documents and identify conflicting claims.

Stage 6 — Conflict Resolution

Use source priority and retrieval relevance to select preferred evidence.

Stage 7 — Clean Context Creation

Build the final denoised document set.

Stage 8 — Grounded Answer Generation

Generate the final response using only clean evidence.

Stage 9 — Evaluation

Measure answer quality, noise reduction, hallucination behavior, confidence, and latency.

5. Standard RAG vs Denoised RAG

A key part of this project is the direct comparison between a conventional RAG pipeline and the proposed denoised architecture.

Standard RAG

User Query
    ↓
Retrieve Documents
    ↓
LLM
    ↓
Final Answer

Denoised Multi-Agent RAG

User Query
    ↓
Retrieve Documents
    ↓
Relevance Scoring
    ↓
Evidence Verification
    ↓
Contradiction Detection
    ↓
Clean Documents
    ↓
LLM
    ↓
Final Answer

Both approaches are evaluated using the same benchmark query set, allowing a direct comparison of the effect of context denoising.

6. Evaluation & Benchmarking

The project includes a benchmarking layer for measuring the performance of both pipelines.

Evaluation Metrics

Metric

Purpose

Retrieval Precision

Measures how many retrieved documents are genuinely relevant

Noise Reduction

Measures the reduction of irrelevant context

Answer Accuracy

Measures correctness against benchmark ground truth

Hallucination Reduction

Measures reduction in unsupported claims

Latency

Measures end-to-end response time

RAGAS Metrics

Provides RAG-specific quality evaluation

The evaluation dashboard presents Standard RAG and Denoised RAG results side by side.

Example:

                    Standard RAG     Denoised RAG
--------------------------------------------------
Precision               ...               ...
Noise Reduction          —                ...
Answer Accuracy         ...               ...
Hallucination Rate      ...               ...
Latency                 ...               ...

7. RAGAS Evaluation

The project also integrates RAGAS as an independent RAG evaluation layer.

RAGAS is used to evaluate important aspects of the RAG workflow, including:

Answer quality

Context relevance

Faithfulness / groundedness

Answer relevance

This provides an additional quantitative perspective beyond the custom pipeline metrics.

The custom benchmark evaluates the system-level denoising objective, while RAGAS provides RAG-specific quality measurements.

8. API

Endpoint

POST /api/denoised-rag

Request

{
  "query": "What is Mathematics?",
  "top_k": 3
}

Response

The API returns the complete pipeline trace:

{
  "query": "...",
  "retrieved_documents": [],
  "relevance_scores": [],
  "filtered_documents": [],
  "evidence_verification": [],
  "verified_documents": [],
  "contradiction_results": [],
  "clean_documents": [],
  "final_answer": "...",
  "citations": [],
  "confidence_score": 0.0,
  "latency_ms": 0.0
}

This makes the internal decision-making process observable instead of exposing only the final LLM answer.

9. Confidence Scoring

The system produces a confidence score between:

0.0 → 1.0

The confidence mechanism considers factors such as:

Availability of verified evidence

Evidence retained after denoising

Citation coverage

Contradiction effects

Insufficient-evidence responses

This provides an additional signal about the strength of the generated answer.

10. Citation & Grounding

The final answer is designed to remain grounded in the clean evidence set.

The Answer Generation Agent is instructed to:

Use only supplied verified documents.

Avoid outside knowledge.

Avoid unsupported assumptions.

Attach document IDs to factual statements.

Use only valid document IDs.

Avoid citing removed documents.

Return an insufficient-evidence response when appropriate.

Citation IDs are validated against the final clean document set before being returned by the API.

11. Performance Monitoring

The pipeline measures the execution time of individual stages:

Retrieval
Relevance Scoring
Evidence Verification
Contradiction Detection
Answer Generation
Total Latency

This allows performance bottlenecks to be identified and provides a clear basis for Standard RAG vs Denoised RAG comparison.

The target defined in the assignment is approximately:

< 10 seconds under typical conditions

12. Technology Stack

Backend

Python

FastAPI

Pydantic

AI / NLP

Sentence Transformers

Semantic embeddings

all-MiniLM-L6-v2

LLM

Groq API

openai/gpt-oss-20b

Evaluation

Custom benchmark framework

Standard RAG baseline

Denoised RAG evaluation

RAGAS

Frontend

Web-based evaluation interface

13. Project Structure

rag-denoising-pipeline/
│
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   │   ├── retrieval_agent.py
│   │   │   ├── relevance_agent.py
│   │   │   ├── evidence_agent.py
│   │   │   ├── contradiction_agent.py
│   │   │   └── answer_agent.py
│   │   │
│   │   ├── retrieval/
│   │   │   └── search_client.py
│   │   │
│   │   ├── services/
│   │   │   ├── denoised_rag.py
│   │   │   └── llm_service.py
│   │   │
│   │   ├── models/
│   │   │   └── schemas.py
│   │   │
│   │   └── config/
│   │       └── settings.py
│   │
│   └── requirements.txt
│
├── frontend/
│   └── ...
│
├── README.md
├── .gitignore
└── .env.example

The exact structure may vary slightly according to the final implementation.

14. Installation

Clone the Repository

git clone <YOUR_GITHUB_REPOSITORY_URL>
cd rag-denoising-pipeline

Create Virtual Environment

Windows PowerShell:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

Install Backend Dependencies

cd backend
pip install -r requirements.txt

Configure Environment Variables

Create a .env file and configure:

GROQ_API_KEY=your_groq_api_key_here

For security, never commit the actual API key.

A .env.example file should contain only placeholder values.

15. Running the Backend

From the backend directory:

uvicorn app.main:app --reload

Use the project's configured FastAPI entry point if it differs from the example above.

The API can then be tested through the configured API URL or FastAPI documentation.

16. Running the Frontend

Open a separate terminal and move to:

frontend/

Install the frontend dependencies and run the development server using the project's configured command.

The frontend provides an interface for querying the RAG system and viewing evaluation results.

17. Example Workflow

For a query such as:

What is Mathematics?

the system processes the request as:

Query
 ↓
Retrieve candidate documents
 ↓
Calculate relevance scores
 ↓
Remove irrelevant documents
 ↓
Verify evidence
 ↓
Detect contradictions
 ↓
Resolve conflicts
 ↓
Build clean context
 ↓
Generate grounded answer
 ↓
Attach citations
 ↓
Calculate confidence

The API also exposes intermediate results so the complete denoising workflow can be inspected.

18. Key Design Strengths

Modular Multi-Agent Design

Each stage is isolated into a specialized agent with a clearly defined responsibility.

Evidence-First Generation

The LLM does not receive the complete raw retrieval result. It receives the evidence that survives the denoising stages.

Multi-Signal Filtering

Relevance and contradiction decisions are based on multiple signals rather than a single score.

Source-Aware Conflict Resolution

Conflicting documents can be resolved using source priority and retrieval relevance.

Grounded Answer Generation

The answer generation stage is explicitly constrained to the clean document set.

Transparent Evaluation

Intermediate pipeline outputs, confidence, citations, and latency are exposed for inspection and benchmarking.

Measurable Improvement

The project does not rely only on qualitative claims. It includes benchmark metrics and RAGAS evaluation to measure the impact of denoising.

19. Future Enhancements

Potential extensions include:

Claim-level contradiction verification.

Advanced reranking models.

Hybrid vector + keyword retrieval.

Automatic retrieval retry for low-confidence answers.

Post-generation hallucination detection.

Claim-level citation mapping.

Parallel execution of independent verification stages.

Expanded benchmark datasets.

Persistent experiment tracking.

Further latency optimization.

20. Project Deliverables

This repository contains the implementation of:

Multi-Agent RAG architecture

Retrieval Agent

Relevance Scoring Agent

Evidence Verification Agent

Contradiction Detection Agent

Answer Generation Agent

Citation generation

Confidence scoring

Standard RAG baseline

Denoised RAG pipeline

Benchmark evaluation

RAGAS evaluation

Performance monitoring

Frontend evaluation interface



21. Conclusion

This project demonstrates an evidence-first, denoising-oriented approach to Retrieval-Augmented Generation.

The system introduces multiple intelligent filtering and verification stages between retrieval and generation, allowing the final LLM response to be based on a cleaner and more carefully evaluated evidence set.

The combination of:

Retrieval
+ Relevance Scoring
+ Evidence Verification
+ Contradiction Detection
+ Grounded Generation
+ Citations
+ Confidence
+ Benchmarking
+ RAGAS

creates a transparent and measurable RAG architecture focused on reliability, evidence grounding, and reduction of noisy context.

Author

Sreelekshmi M Das
