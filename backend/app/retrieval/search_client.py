from tavily import TavilyClient

from app.config.settings import settings


class SearchClient:
    """Client responsible only for external search."""

    def __init__(self) -> None:
        self.client = TavilyClient(
            api_key=settings.tavily_api_key
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:

        response = self.client.search(
            query=query,
            max_results=top_k,
            search_depth="advanced",
        )

        return response.get("results", [])