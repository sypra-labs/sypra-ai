import type { Dispatch, FormEventHandler, SetStateAction } from "react";

type SetupKind = 'local' | 'endpoint' | 'upload' | 'cloud';
type LocalForm = { name: string; path: string; family: string };
type ExternalForm = { name: string; endpoint: string; family: string };
type CloudForm = { provider: 'openai' | 'xai' | 'gemini'; name: string; remoteId: string; modalities: string };
type Props = { open: boolean; onClose: () => void; setupKind: SetupKind; setSetupKind: Dispatch<SetStateAction<SetupKind>>; local: LocalForm; setLocal: Dispatch<SetStateAction<LocalForm>>; external: ExternalForm; setExternal: Dispatch<SetStateAction<ExternalForm>>; cloud: CloudForm; setCloud: Dispatch<SetStateAction<CloudForm>>; name: string; setName: Dispatch<SetStateAction<string>>; kind: 'base' | 'slm'; setKind: Dispatch<SetStateAction<'base' | 'slm'>>; endpoint: string; setEndpoint: Dispatch<SetStateAction<string>>; family: string; setFamily: Dispatch<SetStateAction<string>>; modalities: string; setModalities: Dispatch<SetStateAction<string>>; setFile: Dispatch<SetStateAction<File | undefined>>; addLocal: FormEventHandler<HTMLFormElement>; addExternal: FormEventHandler<HTMLFormElement>; submit: FormEventHandler<HTMLFormElement>; addCloud: FormEventHandler<HTMLFormElement> };

export function ModelSetupDialog({ open, onClose, setupKind, setSetupKind, local, setLocal, external, setExternal, cloud, setCloud, name, setName, kind, setKind, endpoint, setEndpoint, family, setFamily, modalities, setModalities, setFile, addLocal, addExternal, submit, addCloud }: Props) {
  if (!open) return null;
  return (<div
          className="modal-layer"
          role="presentation"
          onMouseDown={() => onClose()}
        >
          <section
            className="modal model-setup-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="model-setup-title"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="modal-heading">
              <div>
                <p>Model catalog</p>
                <h2 id="model-setup-title">Add a model</h2>
              </div>
              <button
                type="button"
                aria-label="Close model setup"
                onClick={() => onClose()}
              >
                ×
              </button>
            </div>
            <div className="setup-tabs">
              <button
                type="button"
                className={setupKind === "local" ? "selected" : ""}
                onClick={() => setSetupKind("local")}
              >
                Downloaded
              </button>
              <button
                type="button"
                className={setupKind === "endpoint" ? "selected" : ""}
                onClick={() => setSetupKind("endpoint")}
              >
                Local endpoint
              </button>
              <button
                type="button"
                className={setupKind === "upload" ? "selected" : ""}
                onClick={() => setSetupKind("upload")}
              >
                Upload
              </button>
              <button
                type="button"
                className={setupKind === "cloud" ? "selected" : ""}
                onClick={() => setSetupKind("cloud")}
              >
                Cloud
              </button>
            </div>
            {setupKind === "local" && (
              <form onSubmit={addLocal}>
                <label>
                  Display name
                  <input
                    required
                    value={local.name}
                    onChange={(event) =>
                      setLocal({ ...local, name: event.target.value })
                    }
                    placeholder="e.g. Qwen3 0.6B"
                  />
                </label>
                <label>
                  Model directory
                  <input
                    required
                    value={local.path}
                    onChange={(event) =>
                      setLocal({ ...local, path: event.target.value })
                    }
                    placeholder="C:\\models\\Qwen3-0.6B"
                  />
                </label>
                <label>
                  Model family
                  <select
                    value={local.family}
                    onChange={(event) =>
                      setLocal({ ...local, family: event.target.value })
                    }
                  >
                    <option value="qwen">Qwen</option>
                    <option value="llama">Llama</option>
                    <option value="mistral">Mistral / Mixtral</option>
                    <option value="gemma">Gemma</option>
                    <option value="phi">Phi</option>
                    <option value="generic">Generic</option>
                  </select>
                </label>
                <div className="modal-actions">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => onClose()}
                  >
                    Cancel
                  </button>
                  <button>Register model</button>
                </div>
              </form>
            )}
            {setupKind === "endpoint" && (
              <form onSubmit={addExternal}>
                <label>
                  Display name
                  <input
                    required
                    value={external.name}
                    onChange={(event) =>
                      setExternal({ ...external, name: event.target.value })
                    }
                    placeholder="Local test model"
                  />
                </label>
                <label>
                  Endpoint
                  <input
                    required
                    value={external.endpoint}
                    onChange={(event) =>
                      setExternal({ ...external, endpoint: event.target.value })
                    }
                    placeholder="http://127.0.0.1:8082/v1"
                  />
                </label>
                <label>
                  Model family
                  <select
                    value={external.family}
                    onChange={(event) =>
                      setExternal({ ...external, family: event.target.value })
                    }
                  >
                    <option value="generic">Generic OpenAI-compatible</option>
                    <option value="qwen">Qwen</option>
                    <option value="llama">Llama</option>
                    <option value="mistral">Mistral / Mixtral</option>
                    <option value="gemma">Gemma</option>
                    <option value="phi">Phi</option>
                  </select>
                </label>
                <div className="modal-actions">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => onClose()}
                  >
                    Cancel
                  </button>
                  <button>Connect endpoint</button>
                </div>
              </form>
            )}
            {setupKind === "upload" && (
              <form onSubmit={submit}>
                <label>
                  Model role
                  <select
                    value={kind}
                    onChange={(e) => setKind(e.target.value as "base" | "slm")}
                  >
                    <option value="base">Base model</option>
                    <option value="slm">Fine-tuned SLM</option>
                  </select>
                </label>
                <label>
                  Display name
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                  />
                </label>
                <label>
                  Model file
                  <input
                    required
                    type="file"
                    onChange={(e) => setFile(e.target.files?.[0])}
                  />
                </label>
                <label>
                  Runner endpoint (optional)
                  <input
                    value={endpoint}
                    onChange={(e) => setEndpoint(e.target.value)}
                    placeholder="http://127.0.0.1:8081/v1"
                  />
                </label>
                <label>
                  Model family
                  <select
                    value={family}
                    onChange={(e) => setFamily(e.target.value)}
                  >
                    <option value="generic">Generic OpenAI-compatible</option>
                    <option value="qwen">Qwen</option>
                    <option value="llama">Llama</option>
                    <option value="mistral">Mistral / Mixtral</option>
                    <option value="gemma">Gemma</option>
                    <option value="phi">Phi</option>
                  </select>
                </label>
                <label>
                  Capabilities
                  <input
                    value={modalities}
                    onChange={(e) => setModalities(e.target.value)}
                    placeholder="text,image,audio,video,file"
                  />
                </label>
                <div className="modal-actions">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => onClose()}
                  >
                    Cancel
                  </button>
                  <button>Upload model</button>
                </div>
              </form>
            )}
            {setupKind === "cloud" && (
              <form onSubmit={addCloud}>
                <p className="modal-copy">
                  The API key stays in the server’s local <code>.env</code> file
                  and is never entered or stored in this UI.
                </p>
                <label>
                  Provider
                  <select
                    value={cloud.provider}
                    onChange={(e) =>
                      setCloud({
                        ...cloud,
                        provider: e.target.value as typeof cloud.provider,
                      })
                    }
                  >
                    <option value="openai">OpenAI</option>
                    <option value="xai">xAI Grok</option>
                    <option value="gemini">Google Gemini</option>
                  </select>
                </label>
                <label>
                  Display name
                  <input
                    value={cloud.name}
                    onChange={(e) =>
                      setCloud({ ...cloud, name: e.target.value })
                    }
                    placeholder="Optional"
                  />
                </label>
                <label>
                  Provider model ID
                  <input
                    required
                    value={cloud.remoteId}
                    onChange={(e) =>
                      setCloud({ ...cloud, remoteId: e.target.value })
                    }
                    placeholder="Provider model ID"
                  />
                </label>
                <label>
                  Capabilities
                  <input
                    value={cloud.modalities}
                    onChange={(e) =>
                      setCloud({ ...cloud, modalities: e.target.value })
                    }
                    placeholder="text,image,audio,video,file"
                  />
                </label>
                <div className="modal-actions">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => onClose()}
                  >
                    Cancel
                  </button>
                  <button>Connect cloud model</button>
                </div>
              </form>
            )}
          </section>
        </div>
  );
}
