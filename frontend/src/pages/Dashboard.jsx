import { useState } from "react";

import QueryInput from "../components/QueryInput";

import ComparisonDashboard from "../components/ComparisonDashboard";

import {
  runStandardRAG,
  runDenoisedRAG,
  getBenchmarkResults,
} from "../services/api";

function Dashboard() {
  const [standardResult, setStandardResult] = useState(null);
  const [denoisedResult, setDenoisedResult] = useState(null);
  const [benchmarkResults, setBenchmarkResults] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSearch = async (query) => {
    setLoading(true);
    setError("");

    setStandardResult(null);
    setDenoisedResult(null);

    try {
      console.log("Running RAG pipelines for:", query);

      const [standard, denoised, benchmark] = await Promise.all([
        runStandardRAG(query),
        runDenoisedRAG(query),
        getBenchmarkResults(),
      ]);

      console.log("Standard RAG:", standard);
      console.log("Denoised RAG:", denoised);

      setStandardResult(standard);
      setDenoisedResult(denoised);
      setBenchmarkResults(benchmark);

    } catch (error) {
      console.error("RAG request failed:", error);

      setError(
        error.message ||
        "Unable to connect to the RAG backend."
      );

    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="dashboard">

      <header className="hero">

        <div className="hero-badge">
          Multi-Agent AI System
        </div>

        <h1>
          RAG Denoising Pipeline
        </h1>

        <p>
          Standard RAG vs Multi-Agent Denoised RAG
        </p>

      </header>

      <QueryInput
        onSearch={handleSearch}
        loading={loading}
      />

      {error && (
        <div className="error-message">
          <strong>Request failed</strong>
          <span>{error}</span>
        </div>
      )}

      {loading && (
        <div className="loading-card">

          <div className="loader"></div>

          <div>
            <strong>
              Processing your query
            </strong>

            <p>
              Running retrieval, relevance scoring,
              verification and answer generation...
            </p>
          </div>

        </div>
      )}

      {standardResult && denoisedResult && (
        <ComparisonDashboard
          standardResult={standardResult}
          denoisedResult={denoisedResult}
          benchmarkResults={benchmarkResults}
        />
      )}

    </main>
  );
}

export default Dashboard;