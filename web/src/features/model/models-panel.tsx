import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { api } from "../../shared/api";
import type {
  LocalCatalogEntry,
  Model,
  RunnerStatus,
} from "../../shared/types";
import { ModelCatalogView } from "./model-catalog-view";
import { ModelSetupDialog } from "./model-setup-dialog";

export function ModelsPanel({
  models,
  runners,
  setDefaultBaseModel,
  startModel,
  stopModel,
  done,
  fail,
}: {
  models: Model[];
  runners: RunnerStatus[];
  setDefaultBaseModel: (modelID: string) => Promise<void>;
  startModel: (modelID: string) => Promise<void>;
  stopModel: (modelID: string) => Promise<void>;
  done: (message: string) => void;
  fail: (message: string) => void;
}) {
  const fineTunedModels = models.filter((model) => model.kind === "slm");
  const baseModels = models.filter((model) => model.kind === "base");
  const [local, setLocal] = useState({ name: "", path: "", family: "qwen" });
  const [catalogDirectory, setCatalogDirectory] = useState("");
  const [catalogEntries, setCatalogEntries] = useState<LocalCatalogEntry[]>([]);
  const [catalogBusy, setCatalogBusy] = useState(false);
  const runnerFor = (modelID: string) =>
    runners.find((runner) => runner.modelId === modelID);
  const runnerControl = (model: Model) => {
    if (model.provider)
      return <span className="model-status external">Cloud</span>;
    if (model.endpoint)
      return <span className="model-status external">Endpoint</span>;
    const runner = runnerFor(model.id);
    if (runner?.state === "running" || runner?.state === "starting")
      return (
        <>
          <span className={`model-status ${runner.state}`}>
            {runner.state}
            {runner.runtime ? ` · ${runner.runtime}` : ""}
          </span>
          <button
            type="button"
            className="make-default"
            onClick={() => void stopModel(model.id)}
          >
            Stop
          </button>
        </>
      );
    return (
      <button
        type="button"
        className="make-default"
        onClick={() => void startModel(model.id)}
      >
        Start
      </button>
    );
  };
  const [name, setName] = useState(""),
    [kind, setKind] = useState<"base" | "slm">("base"),
    [endpoint, setEndpoint] = useState(""),
    [family, setFamily] = useState("generic"),
    [modalities, setModalities] = useState("text"),
    [file, setFile] = useState<File>();
  const [external, setExternal] = useState({
    name: "",
    endpoint: "",
    family: "generic",
  });
  const [cloud, setCloud] = useState<{
    provider: "openai" | "xai" | "gemini";
    name: string;
    remoteId: string;
    modalities: string;
  }>({ provider: "openai", name: "", remoteId: "", modalities: "text" });
  const [setupOpen, setSetupOpen] = useState(false);
  const [setupKind, setSetupKind] = useState<
    "local" | "endpoint" | "upload" | "cloud"
  >("local");
  const openSetup = (kind: typeof setupKind) => {
    setSetupKind(kind);
    setSetupOpen(true);
  };
  const scanCatalog = async () => {
    if (!catalogDirectory.trim()) return;
    setCatalogBusy(true);
    try {
      setCatalogEntries(
        await api<LocalCatalogEntry[]>(
          `models/catalog?directory=${encodeURIComponent(catalogDirectory.trim())}`,
        ),
      );
    } catch (e) {
      fail((e as Error).message);
    } finally {
      setCatalogBusy(false);
    }
  };
  useEffect(() => {
    if (!catalogDirectory) {
      const localBase = baseModels.find((model) => !model.provider);
      if (localBase) setCatalogDirectory(localBase.path);
    }
  }, [catalogDirectory, models]);
  useEffect(() => {
    void scanCatalog();
  }, [catalogDirectory, models.length]);
  const registerCatalogEntry = async (entry: LocalCatalogEntry) => {
    try {
      await api("models", {
        method: "POST",
        body: JSON.stringify({
          name: entry.name,
          path: entry.path,
          format: entry.format,
          family: entry.family,
          modalities: ["text"],
          kind: "base",
        }),
      });
      done(
        `${entry.name} registered. Start it from the Base models catalog when ready.`,
      );
    } catch (e) {
      fail((e as Error).message);
    }
  };
  const addLocal = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api("models", {
        method: "POST",
        body: JSON.stringify({
          name: local.name,
          path: local.path,
          format: "safetensors",
          family: local.family,
          modalities: ["text"],
          kind: "base",
        }),
      });
      setLocal({ name: "", path: "", family: "qwen" });
      setSetupOpen(false);
      done(
        "Local model registered. Start it from the Base models catalog when ready.",
      );
    } catch (e) {
      fail((e as Error).message);
    }
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!file) return fail("Choose a model file.");
    try {
      const data = new FormData();
      data.append("file", file);
      data.append("name", name || file.name);
      data.append("kind", kind);
      data.append("endpoint", endpoint);
      data.append("family", family);
      data.append("modalities", modalities);
      await api("models/upload", { method: "POST", body: data });
      setName("");
      setFile(undefined);
      setSetupOpen(false);
      done("Model uploaded.");
    } catch (e) {
      fail((e as Error).message);
    }
  };
  const addCloud = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api("models", {
        method: "POST",
        body: JSON.stringify({
          name: cloud.name,
          kind: "base",
          provider: cloud.provider,
          remoteId: cloud.remoteId,
          modalities: cloud.modalities.split(","),
        }),
      });
      setCloud((current) => ({ ...current, name: "", remoteId: "" }));
      setSetupOpen(false);
      done("Cloud model added. Its API key stays in .env.");
    } catch (e) {
      fail((e as Error).message);
    }
  };
  const addExternal = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api("models", {
        method: "POST",
        body: JSON.stringify({
          name: external.name,
          endpoint: external.endpoint,
          family: external.family,
          format: "api",
          modalities: ["text"],
          kind: "base",
        }),
      });
      setExternal({ name: "", endpoint: "", family: "generic" });
      setSetupOpen(false);
      done(
        "Local endpoint registered. It is ready once its runner is healthy.",
      );
    } catch (error) {
      fail((error as Error).message);
    }
  };
  return (
    <>
      <ModelCatalogView models={models} baseModels={baseModels} fineTunedModels={fineTunedModels} catalogDirectory={catalogDirectory} catalogEntries={catalogEntries} catalogBusy={catalogBusy} setCatalogDirectory={setCatalogDirectory} scanCatalog={() => void scanCatalog()} openSetup={openSetup} registerCatalogEntry={entry => void registerCatalogEntry(entry)} runnerFor={runnerFor} runnerControl={runnerControl} setDefaultBaseModel={modelID => void setDefaultBaseModel(modelID)} />
      <ModelSetupDialog open={setupOpen} onClose={() => setSetupOpen(false)} setupKind={setupKind} setSetupKind={setSetupKind} local={local} setLocal={setLocal} external={external} setExternal={setExternal} cloud={cloud} setCloud={setCloud} name={name} setName={setName} kind={kind} setKind={setKind} endpoint={endpoint} setEndpoint={setEndpoint} family={family} setFamily={setFamily} modalities={modalities} setModalities={setModalities} setFile={setFile} addLocal={addLocal} addExternal={addExternal} submit={submit} addCloud={addCloud} />
    </>
  );
}
