function ComparisonDashboard({
  standardResult = {},
  denoisedResult = {},
  benchmarkResults = {},
}) {

  /* =====================================================
     NORMALIZE BACKEND DATA
  ===================================================== */

  const standardDocs =
    standardResult.retrieved_documents ||
    standardResult.documents ||
    [];

  const denoisedRetrievedDocs =
    denoisedResult.retrieved_documents ||
    denoisedResult.documents ||
    [];

  const cleanDocs =
    denoisedResult.clean_documents ||
    denoisedResult.filtered_documents ||
    [];

  const relevanceScores =
    denoisedResult.relevance_scores ||
    [];

  const verifiedDocs =
    denoisedResult.verified_documents ||
    [];

  const unverifiedDocs = cleanDocs.filter((cleanDoc) => {
    const cleanId = String(
      cleanDoc.document_id ??
      cleanDoc.id ??
      ""
    );

    return !verifiedDocs.some((verifiedDoc) => {
      const verifiedId = String(
        typeof verifiedDoc === "string"
          ? verifiedDoc
          : verifiedDoc.document_id ??
            verifiedDoc.id ??
            ""
      );

      return cleanId === verifiedId;
    });
  });

  const contradictions =
    denoisedResult.contradictions ||
    [];

  const citations =
    denoisedResult.citations ||
    [];

  const standardAnswer =
    standardResult.answer ||
    standardResult.final_answer ||
    "No answer available.";

  const denoisedAnswer =
    denoisedResult.final_answer ||
    denoisedResult.answer ||
    "No answer available.";

  const benchmarkStandard =
    benchmarkResults.standard_rag || {};

  const benchmarkDenoised =
    benchmarkResults.denoised_rag || {};

  const benchmarkDenoising =
    benchmarkResults.denoising || {};

  /* =====================================================
     NUMERIC VALUES
  ===================================================== */

  const standardLatency =
    Number(
      standardResult.latency_ms ??
      standardResult.latency ??
      0
    );

  const denoisedLatency =
    Number(
      denoisedResult.latency_ms ??
      denoisedResult.latency ??
      0
    );

  let confidence =
    Number(
      denoisedResult.confidence_score ??
      denoisedResult.confidence ??
      0
    );

  if (confidence > 1) {
    confidence = confidence / 100;
  }

  let noiseReduction = Number(
    denoisedResult.noise_reduction ??
    denoisedResult.noise_reduction_percentage ??
    denoisedResult.noise_reduction_percent ??
    0
  );

  if (noiseReduction > 0 && noiseReduction <= 1) {
    noiseReduction *= 100;
  }

  /* =====================================================
     RELEVANCE SCORE
  ===================================================== */

  const getScore = (item) => {

    let score = Number(
      item.score ??
      item.relevance_score ??
      item.final_score ??
      0
    );

    if (score > 1) {
      score = score / 100;
    }

    return Math.max(
      0,
      Math.min(1, score)
    );
  };

  /* =====================================================
     DOCUMENT FINDER
  ===================================================== */

  const findDocument = (documentId) => {

    const allDocuments = [
      ...cleanDocs,
      ...denoisedRetrievedDocs,
      ...standardDocs,
    ];

    return allDocuments.find(
      (doc) =>
        String(
          doc.document_id ??
          doc.id ??
          ""
        ) === String(documentId)
    );
  };

  /* =====================================================
     DOCUMENT ID
  ===================================================== */

  const getDocumentId = (doc) => {

    return (
      doc.document_id ||
      doc.id ||
      "Unknown"
    );
  };

  /* =====================================================
     RENDER
  ===================================================== */

  return (
    <div className="results-container">

      {/* =================================================
          EVALUATION
      ================================================= */}

      <section className="section">

        <div className="section-heading">
          <div>
            <span className="eyebrow">
              PERFORMANCE
            </span>

            <h2>
              Pipeline Evaluation
            </h2>
          </div>
        </div>

        <div className="metrics-grid">

          <MetricCard
            label="Standard Retrieved"
            value={standardDocs.length}
            description="Baseline documents"
          />

          <MetricCard
            label="Denoised Retrieved"
            value={denoisedRetrievedDocs.length}
            description="Candidate documents"
          />

          <MetricCard
            label="Clean Documents"
            value={cleanDocs.length}
            description="After denoising"
          />

          <MetricCard
            label="Noise Reduction"
            value={`${noiseReduction.toFixed(1)}%`}
            description="Irrelevant context removed"
          />

          <MetricCard
            label="Confidence"
            value={`${(
              confidence * 100
            ).toFixed(1)}%`}
            description="Model estimated confidence"
          />

          <MetricCard
            label="Latency"
            value={`${(
              denoisedLatency / 1000
            ).toFixed(2)}s`}
            description="Denoised pipeline"
          />

        </div>

      </section>

      <section className="section">

        <div className="section-title-row">

          <div>
            <span className="eyebrow">
              EVALUATION SUMMARY
            </span>

            <h2>
              Standard RAG vs Denoised RAG
            </h2>
          </div>

        </div>

        <div className="comparison-table-wrapper">

          <table className="comparison-table">

            <thead>
              <tr>
                <th scope="col">Metric</th>
                <th scope="col">Standard RAG</th>
                <th scope="col">Denoised RAG</th>
              </tr>
            </thead>

            <tbody>
              <tr>
                <th scope="row">Precision</th>
                <td>{formatPercent(benchmarkStandard.retrieval_precision_percent)}</td>
                <td>{formatPercent(benchmarkDenoised.retrieval_precision_percent)}</td>
              </tr>

              <tr>
                <th scope="row">Noise Reduction</th>
                <td>—</td>
                <td>{formatPercent(benchmarkDenoising.noise_reduction_percent ?? noiseReduction)}</td>
              </tr>

              <tr>
                <th scope="row">Answer Accuracy</th>
                <td>{formatPercent(benchmarkStandard.answer_accuracy_percent)}</td>
                <td>{formatPercent(benchmarkDenoised.answer_accuracy_percent)}</td>
              </tr>

              <tr>
                <th scope="row">Hallucination Reduction</th>
                <td>{formatPercent(benchmarkStandard.potential_hallucination_rate_percent)}</td>
                <td>{formatPercent(benchmarkDenoised.potential_hallucination_rate_percent)}</td>
              </tr>

              <tr>
                <th scope="row">Latency</th>
                <td>{formatSeconds(benchmarkStandard.average_latency_seconds ?? standardLatency / 1000)}</td>
                <td>{formatSeconds(benchmarkDenoised.average_latency_seconds ?? denoisedLatency / 1000)}</td>
              </tr>
            </tbody>

          </table>

        </div>

      </section>


      {/* =================================================
          COMPARISON
      ================================================= */}

      <section className="section">

        <div className="section-title-row">

          <div>
            <span className="eyebrow">
              SIDE-BY-SIDE ANALYSIS
            </span>

            <h2>
              Standard RAG vs Denoised RAG
            </h2>
          </div>

        </div>

        <div className="comparison-grid">

          {/* STANDARD */}

          <div className="pipeline-card">

            <div className="pipeline-header">

              <div>

                <span className="pipeline-icon standard-icon">
                  S
                </span>

                <div>
                  <h3>
                    Standard RAG
                  </h3>

                  <span>
                    Baseline Pipeline
                  </span>
                </div>

              </div>

              <span className="badge">
                BASELINE
              </span>

            </div>

            <div className="answer-box">

              <p>
                {standardAnswer}
              </p>

            </div>

            <div className="pipeline-stats">

              <Stat
                label="Documents"
                value={standardDocs.length}
              />

              <Stat
                label="Latency"
                value={`${(
                  standardLatency / 1000
                ).toFixed(2)}s`}
              />

            </div>

          </div>


          {/* DENOISED */}

          <div className="pipeline-card highlighted">

            <div className="pipeline-header">

              <div>

                <span className="pipeline-icon denoised-icon">
                  D
                </span>

                <div>
                  <h3>
                    Denoised RAG
                  </h3>

                  <span>
                    Multi-Agent Pipeline
                  </span>
                </div>

              </div>

              <span className="badge success">
                DENOISED
              </span>

            </div>

            <div className="answer-box">

              <p>
                {denoisedAnswer}
              </p>

            </div>

            <div className="pipeline-stats">

              <Stat
                label="Clean Documents"
                value={cleanDocs.length}
              />

              <Stat
                label="Confidence"
                value={`${(
                  confidence * 100
                ).toFixed(1)}%`}
              />

              <Stat
                label="Latency"
                value={`${(
                  denoisedLatency / 1000
                ).toFixed(2)}s`}
              />

            </div>

          </div>

        </div>

      </section>


      {/* =================================================
          RETRIEVED DOCUMENTS
      ================================================= */}

      <section className="section">

        <SectionHeader
          eyebrow="RETRIEVAL"
          title="Retrieved Documents"
          description="Documents returned before denoising."
        />

        <div className="document-grid">

          {denoisedRetrievedDocs.length === 0 ? (

            <EmptyState text="No documents retrieved." />

          ) : (

            denoisedRetrievedDocs.map(
              (doc, index) => (

                <DocumentCard
                  key={
                    getDocumentId(doc) ||
                    index
                  }
                  doc={doc}
                  index={index}
                />

              )
            )

          )}

        </div>

      </section>


      {/* =================================================
          CLEAN DOCUMENTS
      ================================================= */}

      <section className="section">

        <SectionHeader
          eyebrow="DENOISING"
          title="Clean Documents"
          description="Documents that survived the denoising pipeline."
        />

        <div className="document-grid">

          {cleanDocs.length === 0 ? (

            <EmptyState
              text="No documents survived the denoising pipeline."
            />

          ) : (

            cleanDocs.map(
              (doc, index) => (

                <DocumentCard
                  key={
                    getDocumentId(doc) ||
                    index
                  }
                  doc={doc}
                  index={index}
                  clean
                />

              )
            )

          )}

        </div>

      </section>


      {/* =================================================
          RELEVANCE
      ================================================= */}

      <section className="section">

        <SectionHeader
          eyebrow="RELEVANCE SCORING"
          title="Document Relevance"
          description="Semantic and query-alignment scoring used for filtering."
        />

        {relevanceScores.length === 0 ? (

          <EmptyState
            text="Relevance score information is not available."
          />

        ) : (

          <div className="relevance-list">

            {relevanceScores.map(
              (item, index) => {

                const score =
                  getScore(item);

                const documentId =
                  item.document_id ||
                  item.id ||
                  `Document ${index + 1}`;

                return (
                  <div
                    className="relevance-card"
                    key={
                      documentId
                    }
                  >

                    <div className="relevance-top">

                      <div>

                        <strong>
                          {documentId}
                        </strong>

                        {item.reason && (
                          <p>
                            {item.reason}
                          </p>
                        )}

                      </div>

                      <span className="score">
                        {(score * 100).toFixed(1)}%
                      </span>

                    </div>

                    <div className="progress-track">

                      <div
                        className="progress-fill"
                        style={{
                          width: `${score * 100}%`,
                        }}
                      />

                    </div>

                  </div>
                );
              }
            )}

          </div>

        )}

      </section>


      {/* =================================================
          VERIFICATION + CONTRADICTIONS
      ================================================= */}

      <section className="section">

        <div className="verification-grid">

          {/* VERIFICATION */}

          <div className="info-card">

            <span className="eyebrow">
              EVIDENCE
            </span>

            <h2>
              Evidence Verification
            </h2>

            {verifiedDocs.length > 0 ? (

              <>

                <div className="status success-status">
                  <span>✓</span>
                  Evidence verified
                </div>

                <p>
                  Clean documents:
                  <strong>
                    {" "}
                    {cleanDocs.length}
                  </strong>
                </p>

                <p>
                  Verified documents:
                  <strong>
                    {" "}
                    {verifiedDocs.length}
                  </strong>
                </p>

                <p>
                  Not verified:
                  <strong>
                    {" "}
                    {unverifiedDocs.length}
                  </strong>
                </p>

                {unverifiedDocs.length > 0 && (
                  <p>
                    Unverified document IDs:
                    <strong>
                      {" "}
                      {unverifiedDocs
                        .map(
                          (doc) =>
                            doc.document_id ??
                            doc.id ??
                            "Unknown"
                        )
                        .join(", ")}
                    </strong>
                  </p>
                )}

              </>

            ) : (

              <div className="status neutral-status">
                Evidence verification completed.
              </div>

            )}

          </div>


          {/* CONTRADICTION */}

          <div className="info-card">

            <span className="eyebrow">
              CONSISTENCY
            </span>

            <h2>
              Contradiction Detection
            </h2>

            {contradictions.length === 0 ? (

              <div className="status success-status">
                <span>✓</span>
                No contradictions detected
              </div>

            ) : (

              <div className="contradiction-list">

                {contradictions.map(
                  (item, index) => (

                    <div
                      className="contradiction"
                      key={index}
                    >

                      <strong>
                        Contradiction {index + 1}
                      </strong>

                      <p>
                        {typeof item === "string"
                          ? item
                          : JSON.stringify(item)}
                      </p>

                    </div>

                  )
                )}

              </div>

            )}

          </div>

        </div>

      </section>


      {/* =================================================
          FINAL ANSWER
      ================================================= */}

      <section className="section">

        <div className="final-answer-card">

          <div className="final-header">

            <div>

              <span className="eyebrow">
                FINAL OUTPUT
              </span>

              <h2>
                Final Denoised Answer
              </h2>

            </div>

            <div className="confidence">

              <span>
                Confidence
              </span>

              <strong>
                {(confidence * 100).toFixed(1)}%
              </strong>

            </div>

          </div>

          <div className="final-answer">
            {denoisedAnswer}
          </div>

        </div>

      </section>


      {/* =================================================
          CITATIONS
      ================================================= */}

      <section className="section">

        <SectionHeader
          eyebrow="SOURCE TRACEABILITY"
          title="Sources & Citations"
          description="Source documents supporting the generated answer."
        />

        {citations.length === 0 ? (

          <EmptyState
            text="No citations available."
          />

        ) : (

          <div className="citation-list">

            {citations.map(
              (citation, index) => {

                const documentId =
                  typeof citation === "string"
                    ? citation
                    : citation.document_id ||
                      citation.id ||
                      citation.source_id ||
                      "";

                const sourceDocument =
                  findDocument(
                    documentId
                  );

                return (

                  <div
                    className="citation-card"
                    key={`${documentId}-${index}`}
                  >

                    <div className="citation-number">
                      [{index + 1}]
                    </div>

                    <div className="citation-content">

                      <div className="citation-title">

                        <strong>
                          {documentId ||
                            `Source ${index + 1}`}
                        </strong>

                        {sourceDocument && (
                          <span>
                            Verified source
                          </span>
                        )}

                      </div>

                      {sourceDocument ? (

                        <>
                          <h3>
                            {sourceDocument.title ||
                              `Source ${documentId}`}
                          </h3>

                          <p>
                            {sourceDocument.content ||
                              sourceDocument.text ||
                              "Source content unavailable."}
                          </p>

                          <small>
                            Source ID: {documentId}
                          </small>
                        </>

                      ) : (

                        <p>
                          Source document:{" "}
                          {documentId}
                        </p>

                      )}

                    </div>

                  </div>

                );
              }
            )}

          </div>

        )}

      </section>

    </div>
  );
}


/* =====================================================
   COMPONENTS
===================================================== */

function formatPercent(value) {
  return value == null ? "N/A" : `${Number(value).toFixed(1)}%`;
}

function formatSeconds(value) {
  return value == null ? "N/A" : `${Number(value).toFixed(2)}s`;
}

function MetricCard({
  label,
  value,
  description,
}) {
  return (
    <div className="metric-card">

      <span>
        {label}
      </span>

      <strong>
        {value}
      </strong>

      <small>
        {description}
      </small>

    </div>
  );
}


function Stat({
  label,
  value,
}) {
  return (
    <div className="stat">

      <span>
        {label}
      </span>

      <strong>
        {value}
      </strong>

    </div>
  );
}


function SectionHeader({
  eyebrow,
  title,
  description,
}) {
  return (
    <div className="section-heading">

      <div>

        <span className="eyebrow">
          {eyebrow}
        </span>

        <h2>
          {title}
        </h2>

        {description && (
          <p>
            {description}
          </p>
        )}

      </div>

    </div>
  );
}


function DocumentCard({
  doc,
  index,
  clean = false,
}) {

  const documentId =
    doc.document_id ||
    doc.id ||
    `DOC-${index + 1}`;

  const title =
    doc.title ||
    `Document ${index + 1}`;

  const content =
    doc.content ||
    doc.text ||
    "No document content available.";

  return (
    <article
      className={`document-card ${
        clean ? "clean-document" : ""
      }`}
    >

      <div className="document-card-header">

        <span className="document-number">
          {String(index + 1).padStart(2, "0")}
        </span>

        {clean && (
          <span className="clean-badge">
            ✓ CLEAN
          </span>
        )}

      </div>

      <h3>
        {title}
      </h3>

      <p>
        {content}
      </p>

      <footer>
        Document ID:
        <strong>
          {documentId}
        </strong>
      </footer>

    </article>
  );
}


function EmptyState({
  text,
}) {
  return (
    <div className="empty-state">
      {text}
    </div>
  );
}

export default ComparisonDashboard;