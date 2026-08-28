const API_BASE_URL = "/api";

async function postRequest(endpoint, query, top_k) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method: "POST",

    headers: {
      "Content-Type": "application/json",
    },

    body: JSON.stringify({
      query,
      top_k,
    }),
  });

  if (!response.ok) {
    const errorText = await response.text();

    throw new Error(
      `${endpoint} failed: ${response.status} ${errorText}`
    );
  }

  return response.json();
}

export function runStandardRAG(query) {
  return postRequest("/rag", query, 5);
}

export function runDenoisedRAG(query) {
  return postRequest("/denoised-rag", query, 5);
}

export function getBenchmarkResults() {
  return fetch(`${API_BASE_URL}/benchmark-results`).then(
    (response) => {
      if (!response.ok) {
        throw new Error(
          `benchmark-results failed: ${response.status}`
        );
      }

      return response.json();
    }
  );
}