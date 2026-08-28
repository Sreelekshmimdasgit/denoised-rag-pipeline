from urllib.parse import urlparse

from app.models.schemas import RetrievedDocument


def normalize_results(
    raw_results: list[dict],
) -> list[RetrievedDocument]:
    """Convert search-provider results into our internal format."""

    documents: list[RetrievedDocument] = []

    for index, result in enumerate(raw_results, start=1):

        url = result.get("url", "")

        parsed_url = urlparse(url)

        source = parsed_url.netloc

        document = RetrievedDocument(
            document_id=f"doc_{index:03d}",
            title=result.get("title", "Untitled"),
            url=url,
            content=result.get("content", ""),
            source=source,
            retrieval_score=result.get("score"),
        )

        documents.append(document)

    return documents