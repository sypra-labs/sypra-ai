import type { Dispatch, FormEventHandler, SetStateAction } from "react";
import type { RAGDocument } from "../../shared/types";

type Props = {
  rename?: RAGDocument;
  renameValue: string;
  setRenameValue: Dispatch<SetStateAction<string>>;
  closeRename: () => void;
  saveRename: () => void;
  removeCandidate?: RAGDocument;
  closeRemove: () => void;
  removeDocument: () => void;
  replaceCandidate?: RAGDocument;
  replaceFile?: File;
  setReplaceFile: Dispatch<SetStateAction<File | undefined>>;
  closeReplace: () => void;
  replaceDocument: FormEventHandler<HTMLFormElement>;
};

export function RagDocumentDialogs({
  rename,
  renameValue,
  setRenameValue,
  closeRename,
  saveRename,
  removeCandidate,
  closeRemove,
  removeDocument,
  replaceCandidate,
  replaceFile,
  setReplaceFile,
  closeReplace,
  replaceDocument,
}: Props) {
  return (
    <>
      {rename && (
        <div
          className="modal-layer"
          role="presentation"
          onMouseDown={() => closeRename()}
        >
          <section
            className="modal small-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Rename document"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="modal-heading">
              <h2>Rename document</h2>
              <button type="button" onClick={() => closeRename()}>
                ×
              </button>
            </div>
            <label>
              Name
              <input
                autoFocus
                value={renameValue}
                onChange={(event) => setRenameValue(event.target.value)}
              />
            </label>
            <div className="modal-actions">
              <button
                type="button"
                className="secondary"
                onClick={() => closeRename()}
              >
                Cancel
              </button>
              <button type="button" onClick={() => void saveRename()}>
                Save
              </button>
            </div>
          </section>
        </div>
      )}
      {removeCandidate && (
        <div
          className="modal-layer"
          role="presentation"
          onMouseDown={() => closeRemove()}
        >
          <section
            className="modal small-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Remove document"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="modal-heading">
              <h2>Remove document</h2>
              <button
                type="button"
                onClick={() => closeRemove()}
              >
                ×
              </button>
            </div>
            <p className="modal-copy">
              Remove {removeCandidate.name} and its {removeCandidate.chunkCount}{" "}
              indexed chunks? This cannot be undone from the library.
            </p>
            <div className="modal-actions">
              <button
                type="button"
                className="secondary"
                onClick={() => closeRemove()}
              >
                Cancel
              </button>
              <button
                type="button"
                className="danger"
                onClick={() => void removeDocument()}
              >
                Remove
              </button>
            </div>
          </section>
        </div>
      )}
      {replaceCandidate && (
        <div
          className="modal-layer"
          role="presentation"
          onMouseDown={() => closeReplace()}
        >
          <section
            className="modal small-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Replace document"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="modal-heading">
              <h2>Replace document</h2>
              <button
                type="button"
                onClick={() => closeReplace()}
              >
                ×
              </button>
            </div>
            <p className="modal-copy">
              The new file replaces {replaceCandidate.name}; prior chunks and
              vectors are removed only after the replacement has been indexed.
            </p>
            <form onSubmit={replaceDocument}>
              <label>
                Replacement file
                <input
                  required
                  type="file"
                  onChange={(event) => setReplaceFile(event.target.files?.[0])}
                />
              </label>
              <div className="modal-actions">
                <button
                  type="button"
                  className="secondary"
                  onClick={() => closeReplace()}
                >
                  Cancel
                </button>
                <button disabled={!replaceFile}>Replace and index</button>
              </div>
            </form>
          </section>
        </div>
      )}
    </>
  );
}
