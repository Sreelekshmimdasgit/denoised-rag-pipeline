function RetrievedDocuments({ documents }) {
  if (!documents.length) {
    return (
      <p>
        No documents retrieved yet.
      </p>
    );
  }

  return (
    <section>
      <h2>Retrieved Documents</h2>

      {documents.map((document) => (
        <article key={document.document_id}>
          <h3>{document.title}</h3>

          <p>
            <strong>Document ID:</strong>{" "}
            {document.document_id}
          </p>

          <p>
            <strong>Source:</strong>{" "}
            {document.source}
          </p>

          <p>
            <strong>Retrieval Score:</strong>{" "}
            {document.retrieval_score}
          </p>

          <p>{document.content}</p>

          <a
            href={document.url}
            target="_blank"
            rel="noreferrer"
          >
            View Source
          </a>
        </article>
      ))}
    </section>
  );
}

export default RetrievedDocuments;