import { useState } from "react";
import type { FormEvent } from "react";
import { api } from "../../shared/api";
import { Card, Table } from "../../shared/primitives";
import type { Job, Model } from "../../shared/types";

export function TrainingPanel({
  jobs,
  baseModels,
  setupOnly = false,
  onQueued,
  done,
  fail,
}: {
  jobs: Job[];
  baseModels: Model[];
  setupOnly?: boolean;
  onQueued?: () => void;
  done: (message: string) => void;
  fail: (message: string) => void;
}) {
  const [form, setForm] = useState({
      name: "",
      baseModel: "",
      method: "lora",
      computeBackend: "auto",
      gpuDevices: "",
      workerEndpoints: "",
      epochs: 3,
      batchSize: 1,
      learningRate: 0.0002,
      loraRank: 16,
      loraAlpha: 32,
      checkpointEvery: 1,
      earlyStoppingPatience: 0,
      targets: "all",
      weightDecay: 0.01,
      maxGradientNorm: 1,
      maxSequenceLength: 0,
    }),
    [dataset, setDataset] = useState<File>();
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!dataset) return fail("Upload a CSV dataset.");
    try {
      const upload = new FormData();
      upload.append("file", dataset);
      const stored = await api<{
        path: string;
      }>("training/datasets/upload", { method: "POST", body: upload });
      const base = baseModels.find((model) => model.id === form.baseModel);
      const targetModules =
        form.targets.trim() === "" ||
        form.targets.trim().toLowerCase() === "all"
          ? []
          : form.targets
              .split(",")
              .map((target) => target.trim())
              .filter(Boolean);
      const gpuDevices = form.gpuDevices
        .split(",")
        .map((value) => Number(value.trim()))
        .filter((value) => Number.isInteger(value) && value >= 0);
      const workerEndpoints = form.workerEndpoints
        .split(",")
        .map((value) => value.trim())
        .filter(Boolean);
      await api("training/jobs", {
        method: "POST",
        body: JSON.stringify({
          name: form.name,
          baseModel: base?.path || form.baseModel,
          datasetPath: stored.path,
          method: form.method,
          parameters: {
            computeBackend: form.computeBackend,
            gpuDevices,
            workerEndpoints,
            epochs: form.epochs,
            batchSize: form.batchSize,
            learningRate: form.learningRate,
            loraRank: form.loraRank,
            loraAlpha: form.loraAlpha,
            checkpointEvery: form.checkpointEvery,
            earlyStoppingPatience: form.earlyStoppingPatience,
            targetModules,
            weightDecay: form.weightDecay,
            maxGradientNorm: form.maxGradientNorm,
            maxSequenceLength: form.maxSequenceLength,
          },
        }),
      });
      done("Training job queued.");
      onQueued?.();
    } catch (e) {
      fail((e as Error).message);
    }
  };
  return (
    <div className={`grid${setupOnly ? " training-setup-grid" : ""}`}>
      <Card title="Fine-tune an SLM">
        <p className="hint">
          Upload CSV with instruction/response columns, or JSONL using
          instruction/response, prompt/completion, or chat messages ending in an
          assistant response.
        </p>
        <form onSubmit={submit}>
          <label>
            Run name
            <input
              required
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
            />
          </label>
          <label>
            Base model
            <select
              required
              value={form.baseModel}
              onChange={(e) => setForm({ ...form, baseModel: e.target.value })}
            >
              <option value="">Select a base model</option>
              {baseModels.map((model) => (
                <option value={model.id} key={model.id}>
                  {model.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Training dataset
            <input
              required
              type="file"
              accept=".csv,.jsonl,.json,text/csv,application/json"
              onChange={(e) => setDataset(e.target.files?.[0])}
            />
          </label>
          <label>
            Method
            <select
              value={form.method}
              onChange={(e) => setForm({ ...form, method: e.target.value })}
            >
              <option value="lora">LoRA</option>
              <option value="qlora">QLoRA</option>
            </select>
          </label>
          <label>
            Compute backend
            <select
              value={form.computeBackend}
              onChange={(e) =>
                setForm({ ...form, computeBackend: e.target.value })
              }
            >
              <option value="auto">Auto (GPU if available)</option>
              <option value="cpu">CPU</option>
              <option value="cuda">NVIDIA CUDA</option>
            </select>
          </label>
          <label>
            Local GPU device IDs
            <input
              value={form.gpuDevices}
              onChange={(e) => setForm({ ...form, gpuDevices: e.target.value })}
              placeholder="0,1"
            />
          </label>
          <label>
            Remote worker URLs
            <input
              value={form.workerEndpoints}
              onChange={(e) =>
                setForm({ ...form, workerEndpoints: e.target.value })
              }
              placeholder="http://node-a:8091,http://node-b:8091"
            />
          </label>
          <label>
            Epochs
            <input
              type="number"
              min="1"
              value={form.epochs}
              onChange={(e) => setForm({ ...form, epochs: +e.target.value })}
            />
          </label>
          <label>
            Batch size
            <input
              type="number"
              min="1"
              value={form.batchSize}
              onChange={(e) => setForm({ ...form, batchSize: +e.target.value })}
            />
          </label>
          <label>
            Learning rate
            <input
              type="number"
              step="0.00001"
              value={form.learningRate}
              onChange={(e) =>
                setForm({ ...form, learningRate: +e.target.value })
              }
            />
          </label>
          <label>
            LoRA targets
            <input
              value={form.targets}
              onChange={(e) => setForm({ ...form, targets: e.target.value })}
              placeholder="all or q_proj,v_proj,down_proj"
            />
          </label>
          <label>
            LoRA rank
            <input
              type="number"
              min="1"
              value={form.loraRank}
              onChange={(e) => setForm({ ...form, loraRank: +e.target.value })}
            />
          </label>
          <label>
            LoRA alpha
            <input
              type="number"
              min="1"
              value={form.loraAlpha}
              onChange={(e) => setForm({ ...form, loraAlpha: +e.target.value })}
            />
          </label>
          <label>
            Weight decay
            <input
              type="number"
              min="0"
              step="0.001"
              value={form.weightDecay}
              onChange={(e) =>
                setForm({ ...form, weightDecay: +e.target.value })
              }
            />
          </label>
          <label>
            Gradient clipping norm
            <input
              type="number"
              min="0"
              step="0.1"
              value={form.maxGradientNorm}
              onChange={(e) =>
                setForm({ ...form, maxGradientNorm: +e.target.value })
              }
            />
          </label>
          <label>
            Max sequence tokens (0 = model context)
            <input
              type="number"
              min="0"
              value={form.maxSequenceLength}
              onChange={(e) =>
                setForm({ ...form, maxSequenceLength: +e.target.value })
              }
            />
          </label>
          <label>
            Checkpoint every epoch(s)
            <input
              type="number"
              min="1"
              value={form.checkpointEvery}
              onChange={(e) =>
                setForm({ ...form, checkpointEvery: +e.target.value })
              }
            />
          </label>
          <label>
            Early stopping patience
            <input
              type="number"
              min="0"
              value={form.earlyStoppingPatience}
              onChange={(e) =>
                setForm({ ...form, earlyStoppingPatience: +e.target.value })
              }
            />
          </label>
          <button>Start fine-tuning</button>
        </form>
      </Card>
      <Card title="Runs & validation">
        <Table
          rows={jobs}
          cols={[
            "name",
            "method",
            "status",
            "phase",
            "progress",
            "epoch",
            "step",
            "tokens",
            "tokensPerSecond",
            "trainLoss",
            "evalLoss",
            "error",
          ]}
        />
      </Card>
    </div>
  );
}
