import type { FormEvent } from "react";
import type {
  Collection,
  EvaluationRun,
  EvaluationSet,
  RAGDocument,
  RetrievalResult,
} from "../../shared/types";

export function RagLibraryDialog({
  collection,
  documents,
  results,
  evaluations,
  runs,
  query,
  metadata,
  rerank,
  evaluationName,
  evaluationQuery,
  evaluationDocumentID,
  onClose,
  onInspect,
  onRename,
  onReplace,
  onReindex,
  onRefreshURL,
  onRemove,
  setQuery,
  setMetadata,
  setRerank,
  setEvaluationName,
  setEvaluationQuery,
  setEvaluationDocumentID,
  onCreateEvaluation,
  onRunEvaluation,
}: {
  collection: Collection;
  documents: RAGDocument[];
  results: RetrievalResult[];
  evaluations: EvaluationSet[];
  runs: EvaluationRun[];
  query: string;
  metadata: string;
  rerank: boolean;
  evaluationName: string;
  evaluationQuery: string;
  evaluationDocumentID: string;
  onClose: () => void;
  onInspect: (event: FormEvent) => void;
  onRename: (document: RAGDocument) => void;
  onReplace: (document: RAGDocument) => void;
  onReindex: (document: RAGDocument) => void;
  onRefreshURL: (document: RAGDocument) => void;
  onRemove: (document: RAGDocument) => void;
  setQuery: (value: string) => void;
  setMetadata: (value: string) => void;
  setRerank: (value: boolean) => void;
  setEvaluationName: (value: string) => void;
  setEvaluationQuery: (value: string) => void;
  setEvaluationDocumentID: (value: string) => void;
  onCreateEvaluation: (event: FormEvent) => void;
  onRunEvaluation: (evaluation: EvaluationSet) => void;
}) {
  return (
    <div className="modal-layer" role="presentation" onMouseDown={onClose}>
      <section
        className="modal rag-library-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="rag-library-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <p>RAG collection</p>
            <h2 id="rag-library-title">Document library · {collection.name}</h2>
          </div>
          <button
            type="button"
            aria-label="Close document library"
            onClick={onClose}
          >
            ×
          </button>
        </div>
        <p className="hint">
          Every source is independently inspectable and re-indexable. Existing
          chunks stay available if a URL refresh or replacement fails.
        </p>
        <div className="rag-document-list">
          {documents.map((document) => (
            <article key={document.id} className="rag-document-row">
              <div>
                <strong>{document.name}</strong>
                <small>
                  {document.contentType || "document"} · {document.chunkCount}{" "}
                  chunks · extraction: {document.extractionStatus}
                  {document.nextRefreshAt
                    ? ` · refreshes ${new Date(document.nextRefreshAt).toLocaleString()}`
                    : ""}
                </small>
                {document.extractionError && (
                  <small className="error-text">
                    {document.extractionError}
                  </small>
                )}
              </div>
              <div className="rag-document-actions">
                <button type="button" onClick={() => onRename(document)}>
                  Rename
                </button>
                <button type="button" onClick={() => onReplace(document)}>
                  Replace
                </button>
                <button type="button" onClick={() => onReindex(document)}>
                  Re-index
                </button>
                {document.url && (
                  <button type="button" onClick={() => onRefreshURL(document)}>
                    Refresh URL
                  </button>
                )}
                <button
                  type="button"
                  className="danger"
                  onClick={() => onRemove(document)}
                >
                  Remove
                </button>
              </div>
            </article>
          ))}
        </div>
        {!documents.length && (
          <p className="empty">
            No documents found. Add one from the RAG editor.
          </p>
        )}
        <form className="rag-inspector" onSubmit={onInspect}>
          <h3>Source preview</h3>
          <label>
            Test query
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Ask a retrieval question"
            />
          </label>
          <div className="rag-controls">
            <label>
              Metadata filters{" "}
              <input
                value={metadata}
                onChange={(event) => setMetadata(event.target.value)}
                placeholder="department=legal, year=2026"
              />
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={rerank}
                onChange={(event) => setRerank(event.target.checked)}
              />{" "}
              Local reranking
            </label>
            <button>Inspect retrieval</button>
          </div>
        </form>
        <div className="rag-results">
          {results.map((result) => (
            <article key={result.chunk.id} className="rag-result">
              <header>
                <strong>{result.document?.name || result.chunk.source}</strong>
                <span>
                  score {result.score.toFixed(3)} · semantic{" "}
                  {result.semanticScore.toFixed(3)} · lexical{" "}
                  {result.lexicalScore.toFixed(3)} · {result.location}
                </span>
              </header>
              <p>{result.chunk.content}</p>
              {result.previous && (
                <details>
                  <summary>Previous chunk</summary>
                  <p>{result.previous.content}</p>
                </details>
              )}
              {result.next && (
                <details>
                  <summary>Next chunk</summary>
                  <p>{result.next.content}</p>
                </details>
              )}
            </article>
          ))}
        </div>
        <form className="rag-evaluation" onSubmit={onCreateEvaluation}>
          <h3>Retrieval evaluation</h3>
          <div className="rag-controls">
            <label>
              Set name
              <input
                required
                value={evaluationName}
                onChange={(event) => setEvaluationName(event.target.value)}
                placeholder="Support retrieval checks"
              />
            </label>
            <label>
              Query
              <input
                required
                value={evaluationQuery}
                onChange={(event) => setEvaluationQuery(event.target.value)}
                placeholder="Known-answer query"
              />
            </label>
            <label>
              Relevant document
              <select
                required
                value={evaluationDocumentID}
                onChange={(event) =>
                  setEvaluationDocumentID(event.target.value)
                }
              >
                <option value="">Choose source</option>
                {documents.map((document) => (
                  <option value={document.id} key={document.id}>
                    {document.name}
                  </option>
                ))}
              </select>
            </label>
            <button>Create set</button>
          </div>
        </form>
        {evaluations.map((evaluation) => (
          <div className="rag-evaluation-row" key={evaluation.id}>
            <span>
              {evaluation.name} · {evaluation.cases.length} case
              {evaluation.cases.length === 1 ? "" : "s"}
            </span>
            <button type="button" onClick={() => onRunEvaluation(evaluation)}>
              Run @5
            </button>
          </div>
        ))}
        {runs.map((run) => (
          <p className="hint" key={run.id}>
            Latest evaluation: hit rate {(run.metrics.hitRate * 100).toFixed(1)}
            %, recall@K {(run.metrics.recallAtK * 100).toFixed(1)}%, precision@K{" "}
            {(run.metrics.precisionAtK * 100).toFixed(1)}%, MRR{" "}
            {run.metrics.mrr.toFixed(3)}.
          </p>
        ))}
      </section>
    </div>
  );
}
