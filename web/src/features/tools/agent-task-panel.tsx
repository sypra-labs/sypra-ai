import { useState } from "react";
import type { FormEvent } from "react";
import { api } from "../../shared/api";
import { Card } from "../../shared/primitives";
import type { AgentTask, Automation, Model, Project } from "../../shared/types";

type Feedback = {
  done: (message: string) => void;
  fail: (message: string) => void;
};

export function AgentTaskPanel({
  tasks,
  automations,
  models,
  projects,
  onChanged,
  done,
  fail,
}: {
  tasks: AgentTask[];
  automations: Automation[];
  models: Model[];
  projects: Project[];
  onChanged: () => Promise<void>;
} & Feedback) {
  const [goal, setGoal] = useState("");
  const [modelID, setModelID] = useState("");
  const [projectID, setProjectID] = useState("");
  const [maxSteps, setMaxSteps] = useState(8);
  const [busy, setBusy] = useState(false);
  const [automationName, setAutomationName] = useState("");
  const [automationGoal, setAutomationGoal] = useState("");
  const [automationInterval, setAutomationInterval] = useState(60);
  const [editingAutomationID, setEditingAutomationID] = useState("");

  const createTask = async (event: FormEvent) => {
    event.preventDefault();
    if (!goal.trim()) return;
    setBusy(true);
    try {
      await api<AgentTask>("agents/tasks", {
        method: "POST",
        body: JSON.stringify({
          goal: goal.trim(),
          modelID,
          projectID,
          maxSteps,
        }),
      });
      setGoal("");
      await onChanged();
      done("Agent task queued.");
    } catch (error) {
      fail((error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const controlTask = async (
    task: AgentTask,
    action: "start" | "cancel" | "resume",
  ) => {
    try {
      await api<AgentTask>(`agents/tasks/${task.id}/${action}`, {
        method: "POST",
        body: "{}",
      });
      await onChanged();
      done(
        action === "start"
          ? "Agent task started."
          : action === "cancel"
            ? "Agent task cancelled."
            : "Agent task queued.",
      );
    } catch (error) {
      fail((error as Error).message);
    }
  };

  const createAutomation = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api<Automation>(editingAutomationID ? `automations/${editingAutomationID}` : "automations", { method: editingAutomationID ? "PATCH" : "POST", body: JSON.stringify({ name: automationName, goal: automationGoal, modelID, projectID, intervalMinutes: automationInterval }) });
      setAutomationName("");
      setAutomationGoal("");
      setEditingAutomationID("");
      await onChanged();
      done(editingAutomationID ? "Automation updated." : "Automation created.");
    } catch (error) { fail((error as Error).message); }
  };

  const editAutomation = (automation: Automation) => {
    setEditingAutomationID(automation.id);
    setAutomationName(automation.name);
    setAutomationGoal(automation.goal);
    setAutomationInterval(automation.intervalMinutes);
    setModelID(automation.modelId || "");
    setProjectID(automation.projectId || "");
  };

  const automationAction = async (automation: Automation, action: "run" | "delete") => {
    try {
      await api(`automations/${automation.id}${action === "run" ? "/run" : ""}`, { method: action === "run" ? "POST" : "DELETE", body: action === "run" ? "{}" : undefined });
      await onChanged();
      done(action === "run" ? "Automation started." : "Automation removed.");
    } catch (error) { fail((error as Error).message); }
  };

  return (
    <Card title="Agent tasks">
      <p className="hint">
        Tasks are durable across API restarts. The harness records every plan,
        action, observation, and approval in the task timeline.
      </p>
      <form onSubmit={createTask}>
        <label>
          Goal
          <textarea
            required
            value={goal}
            onChange={(event) => setGoal(event.target.value)}
            placeholder="e.g. Research competing products and prepare a cited summary"
          />
        </label>
        <div className="tool-policy-grid">
          <label>
            Model
            <select value={modelID} onChange={(event) => setModelID(event.target.value)}>
              <option value="">Use the task default</option>
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Project
            <select value={projectID} onChange={(event) => setProjectID(event.target.value)}>
              <option value="">No project scope</option>
              {projects.map((project) => (
                <option key={project.id} value={project.id}>
                  {project.name}
                </option>
              ))}
            </select>
          </label>
        </div>
        <label>
          Step budget
          <input
            min={1}
            max={100}
            type="number"
            value={maxSteps}
            onChange={(event) => setMaxSteps(Number(event.target.value) || 1)}
          />
        </label>
        <button disabled={busy || !goal.trim()}>
          {busy ? "Queueing…" : "Queue task"}
        </button>
      </form>
      <div className="agent-task-list">
        {tasks.map((task) => (
          <details key={task.id} open={task.status === "running" || task.status === "awaiting_approval"}>
            <summary>
              <span>{task.goal}</span>
              <small>
                {task.status} · {task.stepCount}/{task.maxSteps} steps
              </small>
            </summary>
            <ol className="agent-task-timeline">
              {(task.steps || []).map((step) => (
                <li key={step.id} data-status={step.status}>
                  <strong>{step.kind}</strong>
                  <span>{step.summary}</span>
                  {step.output && <pre>{step.output}</pre>}
                  {step.error && <p className="error-text">{step.error}</p>}
                </li>
              ))}
            </ol>
            {task.error && <p className="error-text">{task.error}</p>}
            {task.output && <pre>{task.output}</pre>}
            <div className="modal-actions">
              {task.status === "queued" && (
                <button type="button" onClick={() => void controlTask(task, "start")}>
                  Run task
                </button>
              )}
              {task.status !== "completed" && task.status !== "cancelled" && (
                <button type="button" className="secondary" onClick={() => void controlTask(task, "cancel")}>
                  Cancel
                </button>
              )}
              {(task.status === "cancelled" || task.status === "failed") && (
                <button type="button" onClick={() => void controlTask(task, "resume")}>
                  Re-queue
                </button>
              )}
            </div>
          </details>
        ))}
        {!tasks.length && <p className="empty">No agent tasks have been queued.</p>}
      </div>
      <form onSubmit={createAutomation} className="automation-form">
        <h3>Automations</h3>
        <label>Name<input required value={automationName} onChange={(event) => setAutomationName(event.target.value)} placeholder="Weekly knowledge review" /></label>
        <label>Goal<textarea required value={automationGoal} onChange={(event) => setAutomationGoal(event.target.value)} placeholder="Review the project knowledge base and report gaps" /></label>
        <label>Repeat every (minutes)<input required min={1} type="number" value={automationInterval} onChange={(event) => setAutomationInterval(Number(event.target.value) || 1)} /></label>
        <button disabled={!automationName.trim() || !automationGoal.trim()}>{editingAutomationID ? "Save automation" : "Create automation"}</button>
      </form>
      <div className="agent-task-list">
        {automations.map((automation) => (
          <details key={automation.id}>
            <summary><span>{automation.name}</span><small>every {automation.intervalMinutes} min · next {new Date(automation.nextRunAt).toLocaleString()}</small></summary>
            <p>{automation.goal}</p>
            <div className="modal-actions"><button type="button" onClick={() => editAutomation(automation)}>Edit</button><button type="button" onClick={() => void automationAction(automation, "run")}>Run now</button><button type="button" className="danger" onClick={() => void automationAction(automation, "delete")}>Delete</button></div>
          </details>
        ))}
        {!automations.length && <p className="empty">No automations configured.</p>}
      </div>
    </Card>
  );
}
