from app.models.schemas import RetrievedDocument
from app.retrieval.result_normalizer import normalize_results
from app.retrieval.search_client import SearchClient


class RetrievalAgent:
    """
    Retrieves candidate documents for a user query.

    Responsibility:
        Retrieve and normalize candidate documents.

    It does NOT:
        - score semantic relevance
        - verify evidence
        - detect contradictions
        - generate answers
    """

    def __init__(
        self,
        search_client: SearchClient,
    ) -> None:

        self.search_client = search_client

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedDocument]:

        raw_results = self.search_client.search(
            query=query,
            top_k=top_k,
        )

        documents = normalize_results(raw_results)

        return documents