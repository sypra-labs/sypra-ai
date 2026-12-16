import type { ReactNode } from "react";
import { Card, Table } from '../../shared/primitives';
import type { LocalCatalogEntry, Model, RunnerStatus } from '../../shared/types';

type Props = { models: Model[]; baseModels: Model[]; fineTunedModels: Model[]; catalogDirectory: string; catalogEntries: LocalCatalogEntry[]; catalogBusy: boolean; setCatalogDirectory: (value: string) => void; scanCatalog: () => void; openSetup: (kind: "local") => void; registerCatalogEntry: (entry: LocalCatalogEntry) => void; runnerFor: (modelID: string) => RunnerStatus | undefined; runnerControl: (model: Model) => ReactNode; setDefaultBaseModel: (modelID: string) => void };

export function ModelCatalogView({ models, baseModels, fineTunedModels, catalogDirectory, catalogEntries, catalogBusy, setCatalogDirectory, scanCatalog, openSetup, registerCatalogEntry, runnerFor, runnerControl, setDefaultBaseModel }: Props) {
  return (<div className="grid">
        <Card title="Model catalog">
          <div className="panel-heading">
            <p className="hint">
              Scan a trusted local directory to catalog downloaded checkpoints.
              Sypra detects SafeTensors directories with{" "}
              <code>config.json</code> plus <code>.gguf</code> and{" "}
              <code>.onnx</code> model files.
            </p>
            <button type="button" onClick={() => openSetup("local")}>
              Add model
            </button>
          </div>
          <form
            className="catalog-directory"
            onSubmit={(event) => {
              event.preventDefault();
              void scanCatalog();
            }}
          >
            <label>
              Downloaded-model directory
              <input
                value={catalogDirectory}
                onChange={(event) => setCatalogDirectory(event.target.value)}
                placeholder="C:\models"
              />
            </label>
            <button disabled={!catalogDirectory.trim() || catalogBusy}>
              {catalogBusy ? "Scanning…" : "Scan directory"}
            </button>
          </form>
          {catalogEntries.length ? (
            <div className="model-catalog">
              {catalogEntries.map((entry) => (
                <article key={entry.path} className="model-catalog-item">
                  <div>
                    <h3>{entry.name}</h3>
                    <p>
                      {entry.family} · {entry.format} · {entry.path}
                    </p>
                  </div>
                  <div className="model-catalog-meta">
                    <span
                      className={
                        entry.registered
                          ? "model-status production"
                          : "model-status archived"
                      }
                    >
                      {entry.registered ? "Registered" : "Downloaded"}
                    </span>
                    {!entry.registered && (
                      <button
                        type="button"
                        className="make-default"
                        onClick={() => void registerCatalogEntry(entry)}
                      >
                        Register
                      </button>
                    )}
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <p className="empty">
              {catalogDirectory
                ? "No model directories found here."
                : "Choose the parent folder that contains your downloaded Qwen directory."}
            </p>
          )}
        </Card>
        <Card title="Base models">
          <p className="hint">
            The default base model is selected automatically for every new chat.
            Fine-tuned models remain explicit selections because they carry
            their own adapter and parent-model binding.
          </p>
          {baseModels.length ? (
            <div className="model-catalog">
              {baseModels.map((model) => (
                <article key={model.id} className="model-catalog-item">
                  <div>
                    <h3>{model.name}</h3>
                    <p>
                      {model.provider
                        ? `${model.provider} cloud model`
                        : model.format || "Local model"}
                      {model.family ? ` · ${model.family}` : ""}
                    </p>
                    {runnerFor(model.id)?.error && (
                      <p className="runner-error">
                        {runnerFor(model.id)?.error}
                      </p>
                    )}
                  </div>
                  <div className="model-catalog-meta">
                    {model.default ? (
                      <span className="model-status production">Default</span>
                    ) : (
                      <button
                        type="button"
                        className="make-default"
                        onClick={() => void setDefaultBaseModel(model.id)}
                      >
                        Make default
                      </button>
                    )}
                    {runnerControl(model)}
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <p className="empty">
              No base models yet. The first base model you add becomes the
              workspace default.
            </p>
          )}
        </Card>
        <Card title="Fine-tuned models">
          <p className="hint">
            Fine-tuned models are deployable SLMs. Each is shown with its parent
            model, adapter method, deployment status, and validation result.
          </p>
          {fineTunedModels.length ? (
            <div className="model-catalog">
              {fineTunedModels.map((model) => (
                <article key={model.id} className="model-catalog-item">
                  <div>
                    <h3>{model.name}</h3>
                    <p>
                      {model.parentModel || "Parent model unavailable"} ·{" "}
                      {model.method?.toUpperCase() || "Adapter"} ·{" "}
                      {model.format || "adapter"}
                    </p>
                    {runnerFor(model.id)?.error && (
                      <p className="runner-error">
                        {runnerFor(model.id)?.error}
                      </p>
                    )}
                  </div>
                  <div className="model-catalog-meta">
                    <span
                      className={`model-status ${model.status || "candidate"}`}
                    >
                      {model.status || "candidate"}
                    </span>
                    <span>
                      {model.metrics?.validationLoss !== undefined
                        ? `Validation loss ${model.metrics.validationLoss.toFixed(4)}`
                        : "No validation metric recorded"}
                    </span>
                    <span>
                      {model.version
                        ? `Version ${model.version}`
                        : "Unversioned"}
                    </span>
                    {runnerControl(model)}
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <p className="empty">
              No fine-tuned models yet. Completed LoRA or QLoRA runs appear here
              as deployable SLMs.
            </p>
          )}
        </Card>
        <Card title="Registered model details">
          <Table
            rows={models}
            cols={[
              "name",
              "family",
              "modalities",
              "provider",
              "remoteId",
              "kind",
              "parentModel",
              "method",
              "status",
              "version",
              "format",
              "path",
              "endpoint",
            ]}
          />
        </Card>
      </div>
  );
}
