import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { API_ORIGIN, api } from "../../shared/api";
import { Card } from "../../shared/primitives";
import type { MediaJob } from "../../shared/types";

export function MediaPanel({
  jobs,
  onChanged,
  done,
  fail,
}: {
  jobs: MediaJob[];
  onChanged: () => Promise<void>;
  done: (message: string) => void;
  fail: (message: string) => void;
}) {
  const [kind, setKind] = useState<MediaJob["kind"]>("image_generation");
  const [prompt, setPrompt] = useState("");
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [busy, setBusy] = useState(false);
  const [composerOpen, setComposerOpen] = useState(false);
  const requiresInput = kind !== "image_generation";
  const chooseFile = (next?: File) => {
    setFile(next);
    if (preview) URL.revokeObjectURL(preview);
    setPreview(
      next?.type.startsWith("image/") ? URL.createObjectURL(next) : "",
    );
  };
  useEffect(
    () => () => {
      if (preview) URL.revokeObjectURL(preview);
    },
    [preview],
  );
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (requiresInput && !file) {
      fail("Choose an input file for this workflow.");
      return;
    }
    setBusy(true);
    try {
      let inputPath = "",
        inputName = "";
      if (file) {
        const upload = new FormData();
        upload.append("file", file);
        const saved = await api<{ path: string; name: string }>(
          "media/upload",
          { method: "POST", body: upload },
        );
        inputPath = saved.path;
        inputName = saved.name;
      }
      await api<MediaJob>("media/jobs", {
        method: "POST",
        body: JSON.stringify({ kind, prompt, inputPath, inputName }),
      });
      setPrompt("");
      chooseFile(undefined);
      setComposerOpen(false);
      await onChanged();
      done("Media workflow queued.");
    } catch (error) {
      fail((error as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const cancel = async (job: MediaJob) => {
    try {
      await api(`media/jobs/${job.id}/cancel`, { method: "POST" });
      await onChanged();
      done("Media workflow cancelled.");
    } catch (error) {
      fail((error as Error).message);
    }
  };
  return (
    <div className="grid media-workspace">
      <Card title="Media workflows">
        <div className="panel-heading">
          <p className="hint">
            Generate, edit, extract, or transcribe without leaving the
            workspace.
          </p>
          <button type="button" onClick={() => setComposerOpen(true)}>
            New workflow
          </button>
        </div>
        <p className="hint">
          Workflows run locally and continue in the background once queued.
        </p>
      </Card>
      {composerOpen && (
        <div
          className="modal-layer"
          role="presentation"
          onMouseDown={() => setComposerOpen(false)}
        >
          <section
            className="modal media-workflow-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="media-workflow-title"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="modal-heading">
              <div>
                <p>Media workflow</p>
                <h2 id="media-workflow-title">Create or process media</h2>
              </div>
              <button
                type="button"
                aria-label="Close media workflow"
                onClick={() => setComposerOpen(false)}
              >
                ×
              </button>
            </div>
            <p className="modal-copy">
              All workflows are local. Image generation/editing and
              transcription commands are configured in the API environment; OCR
              uses local Tesseract when installed.
            </p>
            <form onSubmit={submit}>
              <label>
                Workflow
                <select
                  value={kind}
                  onChange={(event) =>
                    setKind(event.target.value as MediaJob["kind"])
                  }
                >
                  <option value="image_generation">Generate image</option>
                  <option value="image_edit">Edit image</option>
                  <option value="ocr">OCR image or document</option>
                  <option value="transcription">
                    Transcribe audio or video
                  </option>
                </select>
              </label>
              {(kind === "image_generation" || kind === "image_edit") && (
                <label>
                  Prompt
                  <textarea
                    required
                    value={prompt}
                    onChange={(event) => setPrompt(event.target.value)}
                    placeholder={
                      kind === "image_edit"
                        ? "Describe the edit to apply"
                        : "Describe the image to generate"
                    }
                  />
                </label>
              )}
              <label>
                {requiresInput ? "Input file" : "Optional reference image"}
                <input
                  type="file"
                  required={requiresInput}
                  accept={
                    kind === "transcription"
                      ? "audio/*,video/*"
                      : kind === "ocr"
                        ? "image/*,.pdf"
                        : "image/*"
                  }
                  onChange={(event) => chooseFile(event.target.files?.[0])}
                />
              </label>
              {preview && (
                <img
                  className="media-input-preview"
                  src={preview}
                  alt="Selected input preview"
                />
              )}
              <div className="modal-actions">
                <button
                  type="button"
                  className="secondary"
                  onClick={() => setComposerOpen(false)}
                >
                  Cancel
                </button>
                <button disabled={busy}>
                  {busy ? "Queueing…" : "Start workflow"}
                </button>
              </div>
            </form>
          </section>
        </div>
      )}
      <Card title="Media jobs">
        <div className="media-jobs">
          {jobs.length ? (
            jobs.map((job) => (
              <article className={`media-job ${job.status}`} key={job.id}>
                <header>
                  <strong>{job.kind.replace("_", " ")}</strong>
                  <span>
                    {job.status} · {Math.round(job.progress * 100)}%
                  </span>
                </header>
                {job.prompt && <p>{job.prompt}</p>}
                {job.inputName && <small>Input: {job.inputName}</small>}
                {job.error && <small className="error-text">{job.error}</small>}
                {job.text && (
                  <details>
                    <summary>Extracted text</summary>
                    <pre>{job.text}</pre>
                  </details>
                )}
                {job.outputUrl && job.outputMime?.startsWith("image/") && (
                  <img
                    src={`${API_ORIGIN}${job.outputUrl}`}
                    alt={`${job.kind} output`}
                  />
                )}
                {job.outputUrl && !job.outputMime?.startsWith("image/") && (
                  <a href={`${API_ORIGIN}${job.outputUrl}`} download>
                    Download output
                  </a>
                )}
                {(job.status === "queued" || job.status === "running") && (
                  <button type="button" onClick={() => void cancel(job)}>
                    Cancel
                  </button>
                )}
              </article>
            ))
          ) : (
            <p className="empty">No media jobs yet.</p>
          )}
        </div>
      </Card>
    </div>
  );
}
