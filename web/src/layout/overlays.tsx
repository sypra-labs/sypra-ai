import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { api } from "../shared/api";
import type { Chat, Collection, Overlay } from "../shared/types";

type Feedback = {
  done: (message: string) => void;
  fail: (message: string) => void;
};

export function AppOverlay({
  overlay,
  onClose,
  onDelete,
  onProject,
  onRename,
}: {
  overlay?: Overlay;
  onClose: () => void;
  onDelete: () => void;
  onProject: (name: string, chat?: Chat) => void;
  onRename: (chatID: string, title: string) => void;
}) {
  const [name, setName] = useState("");
  useEffect(() => {
    setName(overlay?.kind === "rename" ? overlay.chat.title : "");
  }, [overlay]);
  if (!overlay) return null;
  const deleting = overlay.kind === "delete";
  const title = deleting
    ? `Delete ${overlay.target === "rag" ? "RAG collection" : overlay.target}?`
    : overlay.kind === "rename"
      ? "Rename chat"
      : overlay.kind === "profile"
        ? "Local profile"
        : overlay.kind === "settings"
          ? "Settings"
          : overlay.chat
            ? "Create project and move chat"
            : "Create project";
  const message = deleting
    ? overlay.target === "project"
      ? "This deletes the project only. Its chats will remain in your main Chats list and their messages will be kept."
      : "This removes it from the workspace. This action cannot be undone."
    : overlay.kind === "rename"
      ? "Choose a clear title that will be easier to find in your chat history."
      : overlay.kind === "profile"
        ? "This workspace runs locally. Chats, RAG collections, models, and training data remain on this machine unless you explicitly enable a cloud integration."
        : overlay.kind === "settings"
          ? "Workspace preferences and local runtime information are managed here."
          : overlay.chat
            ? `Create a project and move “${overlay.chat.title}” into it.`
            : "Projects keep related chats organized in one workspace.";
  return (
    <div className="modal-layer" role="presentation" onMouseDown={onClose}>
      <section
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="modal-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <p>Workspace</p>
            <h2 id="modal-title">{title}</h2>
          </div>
          <button type="button" aria-label="Close dialog" onClick={onClose}>
            ×
          </button>
        </div>
        <p className="modal-copy">{message}</p>
        {deleting ? (
          <div className="modal-actions">
            <button type="button" className="secondary" onClick={onClose}>
              Cancel
            </button>
            <button type="button" className="danger" onClick={onDelete}>
              Delete
            </button>
          </div>
        ) : overlay.kind === "project" ? (
          <form
            onSubmit={(event) => {
              event.preventDefault();
              onProject(name, overlay.chat);
            }}
          >
            <label>
              Project name
              <input
                autoFocus
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="e.g. Customer support"
              />
            </label>
            <div className="modal-actions">
              <button type="button" className="secondary" onClick={onClose}>
                Cancel
              </button>
              <button disabled={!name.trim()}>
                {overlay.chat ? "Create and move" : "Create project"}
              </button>
            </div>
          </form>
        ) : overlay.kind === "rename" ? (
          <form
            onSubmit={(event) => {
              event.preventDefault();
              onRename(overlay.chat.id, name);
            }}
          >
            <label>
              Chat title
              <input
                autoFocus
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="Give this chat a name"
              />
            </label>
            <div className="modal-actions">
              <button type="button" className="secondary" onClick={onClose}>
                Cancel
              </button>
              <button disabled={!name.trim()}>Save</button>
            </div>
          </form>
        ) : (
          <div className="modal-actions">
            <button type="button" onClick={onClose}>
              Done
            </button>
          </div>
        )}
      </section>
    </div>
  );
}

export function RagEditorOverlay({
  editing,
  onClose,
  onCreated,
  done,
  fail,
}: {
  editing?: Collection;
  onClose: () => void;
  onCreated: () => void;
} & Feedback) {
  const [name, setName] = useState("");
  const [routingTags, setRoutingTags] = useState("");
  const [text, setText] = useState("");
  const [source, setSource] = useState("notes.txt");
  const [folder, setFolder] = useState("");
  const [url, setURL] = useState("");
  const [refreshMinutes, setRefreshMinutes] = useState(0);
  const [files, setFiles] = useState<File[]>([]);
  const [mode, setMode] = useState<"paste" | "files" | "folder" | "url">(
    "paste",
  );
  const [busy, setBusy] = useState(false);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    try {
      const documents =
        mode === "paste"
          ? [{ source, text }]
          : mode === "folder"
            ? [{ folder }]
            : mode === "url"
              ? [{ url, refreshIntervalMinutes: refreshMinutes }]
              : await Promise.all(
                  files.map(async (file) => {
                    const upload = new FormData();
                    upload.append("file", file);
                    return api<{ source: string; path: string }>(
                      "rag/documents/upload",
                      { method: "POST", body: upload },
                    );
                  }),
                );
      if (editing) {
        await api(`rag/collections/${editing.id}/documents`, {
          method: "POST",
          body: JSON.stringify({ documents }),
        });
        done(`Added documents to ${editing.name}.`);
      } else {
        await api("rag/collections", {
          method: "POST",
          body: JSON.stringify({
            name,
            embeddingModel: "all-minilm-l6-v2-token-mean",
            chunkSize: 192,
            chunkOverlap: 32,
            routingTags: routingTags
              .split(",")
              .map((tag) => tag.trim())
              .filter(Boolean),
            documents,
          }),
        });
        done("RAG collection indexed with local MiniLM embeddings.");
        onCreated();
      }
      onClose();
    } catch (error) {
      fail((error as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="modal-layer" role="presentation" onMouseDown={onClose}>
      <section
        className="modal rag-editor-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="rag-editor-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <p>RAG collection</p>
            <h2 id="rag-editor-title">
              {editing ? `Edit ${editing.name}` : "Create RAG collection"}
            </h2>
          </div>
          <button type="button" aria-label="Close dialog" onClick={onClose}>
            ×
          </button>
        </div>
        <p className="modal-copy">
          {editing
            ? "Add documents without replacing existing knowledge or embeddings."
            : "Uses local MiniLM embeddings, vector retrieval, and lexical tie-breaking."}
        </p>
        <form onSubmit={submit}>
          {!editing && (
            <>
              <label>
                Name
                <input
                  autoFocus
                  required
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  placeholder="e.g. Product documentation"
                />
              </label>
              <label>
                Routing tags (optional)
                <input
                  value={routingTags}
                  onChange={(event) => setRoutingTags(event.target.value)}
                  placeholder="support, product, legal"
                />
              </label>
            </>
          )}
          <label>
            Source type
            <select
              value={mode}
              onChange={(event) => setMode(event.target.value as typeof mode)}
            >
              <option value="paste">Paste text</option>
              <option value="files">Upload files</option>
              <option value="folder">Trusted local folder</option>
              <option value="url">Web URL</option>
            </select>
          </label>
          {mode === "paste" && (
            <>
              <label>
                Source label
                <input
                  value={source}
                  onChange={(event) => setSource(event.target.value)}
                />
              </label>
              <label>
                Text
                <textarea
                  required
                  value={text}
                  onChange={(event) => setText(event.target.value)}
                />
              </label>
            </>
          )}
          {mode === "files" && (
            <label>
              Files
              <input
                type="file"
                multiple
                required
                accept=".docx,.txt,.md,.markdown,.csv,.tsv,.json,.jsonl,.html,.htm,.xml,.yaml,.yml,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                onChange={(event) =>
                  setFiles(Array.from(event.target.files || []))
                }
              />
            </label>
          )}
          {mode === "folder" && (
            <label>
              Folder path
              <input
                required
                value={folder}
                onChange={(event) => setFolder(event.target.value)}
                placeholder="D:\\knowledge-base"
              />
            </label>
          )}
          {mode === "url" && (
            <div className="rag-url-fields">
              <label>
                Web URL
                <input
                  required
                  type="url"
                  value={url}
                  onChange={(event) => setURL(event.target.value)}
                  placeholder="https://docs.example.com/page"
                />
              </label>
              <label>
                Refresh every (minutes, optional)
                <input
                  type="number"
                  min="0"
                  value={refreshMinutes}
                  onChange={(event) =>
                    setRefreshMinutes(Number(event.target.value))
                  }
                />
              </label>
            </div>
          )}
          <div className="modal-actions">
            <button type="button" className="secondary" onClick={onClose}>
              Cancel
            </button>
            <button disabled={busy}>
              {busy ? "Indexing…" : editing ? "Add to RAG" : "Set up RAG"}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
