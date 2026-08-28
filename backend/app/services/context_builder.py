from app.models.schemas import RetrievedDocument


def build_context(
    documents: list[RetrievedDocument],
) -> str:
    """
    Convert retrieved documents into a context string
    that can be passed to the LLM.
    """

    context_parts = []

    for document in documents:

        context_parts.append(
            f"""
SOURCE ID: {document.document_id}
TITLE: {document.title}
SOURCE: {document.source}
URL: {document.url}

CONTENT:
{document.content}
"""
        )

    return "\n\n".join(context_parts)