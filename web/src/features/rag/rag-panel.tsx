import { useState } from "react";
import type { FormEvent } from "react";
import { api, list } from "../../shared/api";
import { RagCatalogView } from "./rag-catalog-view";
import { RagDocumentDialogs } from "./rag-document-dialogs";
import { RagLibraryDialog } from "./rag-library-dialog";
import type {
  Chat,
  Collection,
  EvaluationRun,
  EvaluationSet,
  RAGDocument,
  RetrievalResult,
} from "../../shared/types";

export function RagPanel({
  collections,
  chats,
  openEditor,
  openChat,
  createRAGChat,
  onChanged,
  done,
  fail,
}: {
  collections: Collection[];
  chats: Chat[];
  openEditor: (collection?: Collection) => void;
  openChat: (chat: Chat) => Promise<void>;
  createRAGChat: (collectionID: string) => Promise<void>;
  onChanged: () => Promise<void>;
  done: (message: string) => void;
  fail: (message: string) => void;
}) {
  const [selected, setSelected] = useState<Collection>();
  const [documents, setDocuments] = useState<RAGDocument[]>([]);
  const [query, setQuery] = useState("");
  const [metadata, setMetadata] = useState("");
  const [rerank, setRerank] = useState(true);
  const [results, setResults] = useState<RetrievalResult[]>([]);
  const [rename, setRename] = useState<RAGDocument>();
  const [renameValue, setRenameValue] = useState("");
  const [removeCandidate, setRemoveCandidate] = useState<RAGDocument>();
  const [replaceCandidate, setReplaceCandidate] = useState<RAGDocument>();
  const [replaceFile, setReplaceFile] = useState<File>();
  const [evaluationName, setEvaluationName] = useState("");
  const [evaluationQuery, setEvaluationQuery] = useState("");
  const [evaluationDocumentID, setEvaluationDocumentID] = useState("");
  const [evaluations, setEvaluations] = useState<EvaluationSet[]>([]);
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const loadLibrary = async (collection: Collection) => {
    setSelected(collection);
    setResults([]);
    try {
      const [nextDocuments, nextEvaluations] = await Promise.all([
        api<RAGDocument[]>(`rag/collections/${collection.id}/documents`),
        api<EvaluationSet[]>(
          `rag/evaluations?collectionId=${encodeURIComponent(collection.id)}`,
        ),
      ]);
      setDocuments(list(nextDocuments));
      setEvaluations(list(nextEvaluations));
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const refreshLibrary = async () => {
    if (selected) await loadLibrary(selected);
    await onChanged();
  };
  const removeDocument = async () => {
    if (!removeCandidate) return;
    try {
      await api(`rag/documents/${removeCandidate.id}`, { method: "DELETE" });
      setRemoveCandidate(undefined);
      await refreshLibrary();
      done("Document removed from the RAG index.");
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const reindex = async (document: RAGDocument) => {
    try {
      await api(`rag/documents/${document.id}/reindex`, {
        method: "POST",
        body: JSON.stringify({}),
      });
      await refreshLibrary();
      done(`${document.name} re-indexed.`);
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const replaceDocument = async (event: FormEvent) => {
    event.preventDefault();
    if (!replaceCandidate || !replaceFile) return;
    try {
      const upload = new FormData();
      upload.append("file", replaceFile);
      const source = await api<{ source: string; path: string }>(
        "rag/documents/upload",
        { method: "POST", body: upload },
      );
      await api(`rag/documents/${replaceCandidate.id}/reindex`, {
        method: "POST",
        body: JSON.stringify({ document: source }),
      });
      setReplaceCandidate(undefined);
      setReplaceFile(undefined);
      await refreshLibrary();
      done(`${replaceCandidate.name} replaced and re-indexed.`);
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const saveRename = async () => {
    if (!rename || !renameValue.trim()) return;
    try {
      await api(`rag/documents/${rename.id}`, {
        method: "PATCH",
        body: JSON.stringify({ name: renameValue.trim() }),
      });
      setRename(undefined);
      await refreshLibrary();
      done("Document renamed.");
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const inspect = async (event: FormEvent) => {
    event.preventDefault();
    if (!selected || !query.trim()) return;
    try {
      const filters = metadata.trim()
        ? Object.fromEntries(
            metadata
              .split(",")
              .map((value) => value.split("=").map((item) => item.trim()))
              .filter((pair) => pair.length === 2),
          )
        : undefined;
      const response = await api<{ results: RetrievalResult[] }>("rag/query", {
        method: "POST",
        body: JSON.stringify({
          collectionID: selected.id,
          query,
          limit: 6,
          metadata: filters,
          rerank,
          includeNeighbors: true,
        }),
      });
      setResults(list(response.results));
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const createEvaluation = async (event: FormEvent) => {
    event.preventDefault();
    if (
      !selected ||
      !evaluationName.trim() ||
      !evaluationQuery.trim() ||
      !evaluationDocumentID
    )
      return;
    try {
      const set = await api<EvaluationSet>("rag/evaluations", {
        method: "POST",
        body: JSON.stringify({
          collectionID: selected.id,
          name: evaluationName,
          cases: [
            {
              query: evaluationQuery,
              relevantDocumentIds: [evaluationDocumentID],
            },
          ],
        }),
      });
      setEvaluations((current) => [...current, set]);
      setEvaluationName("");
      setEvaluationQuery("");
      done("RAG evaluation set created.");
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const runEvaluation = async (evaluation: EvaluationSet) => {
    try {
      const run = await api<EvaluationRun>(
        `rag/evaluations/${evaluation.id}/run`,
        { method: "POST", body: JSON.stringify({ limit: 5, rerank }) },
      );
      setRuns((current) => [run, ...current]);
      done(
        `Evaluation complete: ${(run.metrics.hitRate * 100).toFixed(0)}% hit rate.`,
      );
    } catch (error) {
      fail((error as Error).message);
    }
  };
  return (
    <div className="grid rag-catalog">
      <RagCatalogView
        collections={collections}
        chats={chats}
        openEditor={openEditor}
        loadLibrary={(collection) => void loadLibrary(collection)}
        createRAGChat={(collectionID) => void createRAGChat(collectionID)}
        openChat={(chat) => void openChat(chat)}
      />
      {selected && (
        <RagLibraryDialog
          collection={selected}
          documents={documents}
          results={results}
          evaluations={evaluations}
          runs={runs}
          query={query}
          metadata={metadata}
          rerank={rerank}
          evaluationName={evaluationName}
          evaluationQuery={evaluationQuery}
          evaluationDocumentID={evaluationDocumentID}
          onClose={() => setSelected(undefined)}
          onInspect={inspect}
          onRename={(document) => {
            setRename(document);
            setRenameValue(document.name);
          }}
          onReplace={(document) => {
            setReplaceCandidate(document);
            setReplaceFile(undefined);
          }}
          onReindex={(document) => void reindex(document)}
          onRefreshURL={(document) =>
            void api(`rag/documents/${document.id}/refresh`, {
              method: "POST",
              body: JSON.stringify({}),
            })
              .then(() => refreshLibrary())
              .catch((error) => fail((error as Error).message))
          }
          onRemove={(document) => setRemoveCandidate(document)}
          setQuery={setQuery}
          setMetadata={setMetadata}
          setRerank={setRerank}
          setEvaluationName={setEvaluationName}
          setEvaluationQuery={setEvaluationQuery}
          setEvaluationDocumentID={setEvaluationDocumentID}
          onCreateEvaluation={createEvaluation}
          onRunEvaluation={(evaluation) => void runEvaluation(evaluation)}
        />
      )}
      <RagDocumentDialogs
        rename={rename}
        renameValue={renameValue}
        setRenameValue={setRenameValue}
        closeRename={() => setRename(undefined)}
        saveRename={() => void saveRename()}
        removeCandidate={removeCandidate}
        closeRemove={() => setRemoveCandidate(undefined)}
        removeDocument={() => void removeDocument()}
        replaceCandidate={replaceCandidate}
        replaceFile={replaceFile}
        setReplaceFile={setReplaceFile}
        closeReplace={() => setReplaceCandidate(undefined)}
        replaceDocument={replaceDocument}
      />
    </div>
  );
}
