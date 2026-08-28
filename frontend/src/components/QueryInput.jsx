import { useState } from "react";

function QueryInput({ onSearch, loading }) {
  const [query, setQuery] = useState("");

  const handleSubmit = (event) => {
    event.preventDefault();

    const trimmedQuery = query.trim();

    if (!trimmedQuery || loading) {
      return;
    }

    onSearch(trimmedQuery);
  };

  return (
    <form className="query-form" onSubmit={handleSubmit}>
      <div className="search-box">

        <input
          type="text"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Ask a question..."
          disabled={loading}
        />

        <button
          type="submit"
          disabled={loading || !query.trim()}
        >
          {loading ? "Searching..." : "Search"}
        </button>

      </div>

      <p className="query-hint">
        Compare Standard RAG with Multi-Agent Denoised RAG
      </p>
    </form>
  );
}

export default QueryInput;