import { useState } from "react";
import type { FormEvent } from "react";
import { api } from "../../shared/api";
import { Card } from "../../shared/primitives";
import type {
  AgentRun,
  AgentTask,
  Automation,
  Model,
  Project,
  ToolConnection,
  ToolDefinition,
  ToolPermission,
} from "../../shared/types";
import { AgentTaskPanel } from "./agent-task-panel";

export function ToolsPanel({
  tools,
  connections,
  permissions,
  runs,
  tasks,
  automations,
  models,
  projects,
  onChanged,
  done,
  fail,
}: {
  tools: ToolDefinition[];
  connections: ToolConnection[];
  permissions: ToolPermission[];
  runs: AgentRun[];
  tasks: AgentTask[];
  automations: Automation[];
  models: Model[];
  projects: Project[];
  onChanged: () => Promise<void>;
  done: (message: string) => void;
  fail: (message: string) => void;
}) {
  const [connectionName, setConnectionName] = useState("");
  const [connectionKind, setConnectionKind] = useState<"mcp" | "pipeline">(
    "mcp",
  );
  const [command, setCommand] = useState("");
  const [args, setArgs] = useState("");
  const [pipelineTools, setPipelineTools] = useState<string[]>([]);
  const [policyTool, setPolicyTool] = useState("");
  const [policyModel, setPolicyModel] = useState("");
  const [policyProject, setPolicyProject] = useState("");
  const [requiresApproval, setRequiresApproval] = useState(true);
  const [runTool, setRunTool] = useState("");
  const [runModel, setRunModel] = useState("");
  const [runProject, setRunProject] = useState("");
  const [runArguments, setRunArguments] = useState("{\n  \n}");
  const [approved, setApproved] = useState(false);
  const extensionTools = tools.filter((tool) => tool.source !== "builtin");
  const submitConnection = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api("tools/connections", {
        method: "POST",
        body: JSON.stringify({
          name: connectionName,
          kind: connectionKind,
          command,
          args: args.split(/\s+/).filter(Boolean),
          toolIds: pipelineTools,
          enabled: true,
        }),
      });
      setConnectionName("");
      setCommand("");
      setArgs("");
      setPipelineTools([]);
      await onChanged();
      done(
        `${connectionKind === "mcp" ? "MCP connection" : "Pipeline"} added.`,
      );
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const submitPolicy = async (event: FormEvent) => {
    event.preventDefault();
    if (!policyTool) {
      fail("Choose a tool first.");
      return;
    }
    try {
      await api("tools/permissions", {
        method: "POST",
        body: JSON.stringify({
          toolID: policyTool,
          modelID: policyModel,
          projectID: policyProject,
          enabled: true,
          requireApproval: requiresApproval,
        }),
      });
      await onChanged();
      done("Tool permission added.");
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const execute = async (event: FormEvent) => {
    event.preventDefault();
    let argumentsValue: Record<string, unknown>;
    try {
      argumentsValue = JSON.parse(runArguments) as Record<string, unknown>;
    } catch {
      fail("Tool arguments must be valid JSON.");
      return;
    }
    try {
      const run = await api<AgentRun>("agents/runs", {
        method: "POST",
        body: JSON.stringify({
          toolID: runTool,
          modelID: runModel,
          projectID: runProject,
          arguments: argumentsValue,
          approved,
        }),
      });
      await onChanged();
      done(
        run.status === "completed"
          ? "Agent tool completed."
          : "Agent tool finished.",
      );
    } catch (error) {
      fail((error as Error).message);
    }
  };
  const approveRun = async (run: AgentRun) => {
    try {
      await api<AgentRun>(`agents/runs/${run.id}/approve`, {
        method: "POST",
        body: "{}",
      });
      await onChanged();
      done("Tool execution approved.");
    } catch (error) {
      fail((error as Error).message);
    }
  };
  return (
    <div className="grid tools-workspace">
      <AgentTaskPanel
        tasks={tasks}
        automations={automations}
        models={models}
        projects={projects}
        onChanged={onChanged}
        done={done}
        fail={fail}
      />
      <Card title="Pending approvals">
        <p className="hint">
          Approval preserves the exact recorded model, project, tool, and
          arguments. Review before approving.
        </p>
        <div className="agent-run-list">
          {runs
            .filter((run) => run.status === "awaiting_approval")
            .map((run) => (
              <article key={run.id}>
                <strong>{run.toolId}</strong>
                <pre>{JSON.stringify(run.arguments, null, 2)}</pre>
                <button type="button" onClick={() => void approveRun(run)}>
                  Approve recorded request
                </button>
              </article>
            ))}
          {!runs.some((run) => run.status === "awaiting_approval") && (
            <p className="empty">No tool calls are awaiting approval.</p>
          )}
        </div>
      </Card>
      <Card title="Connected tools">
        <p className="hint">
          MCP and pipeline tools appear here after you add an extension. Built-in
          agent capabilities are configured separately and are not listed.
        </p>
        <div className="tool-catalog">
          {extensionTools.map((tool) => (
            <article key={tool.id}>
              <strong>{tool.name}</strong>
              <small>
                {tool.id} · {tool.source}
              </small>
              <p>{tool.description}</p>
            </article>
          ))}
          {!extensionTools.length && (
            <p className="empty">No connected tools yet.</p>
          )}
        </div>
      </Card>
      <Card title="MCP connections & pipelines">
        <form onSubmit={submitConnection}>
          <label>
            Name
            <input
              required
              value={connectionName}
              onChange={(event) => setConnectionName(event.target.value)}
              placeholder="e.g. Local filesystem MCP"
            />
          </label>
          <label>
            Extension type
            <select
              value={connectionKind}
              onChange={(event) =>
                setConnectionKind(event.target.value as "mcp" | "pipeline")
              }
            >
              <option value="mcp">MCP stdio server</option>
              <option value="pipeline">Pipeline</option>
            </select>
          </label>
          {connectionKind === "mcp" ? (
            <>
              <label>
                Command
                <input
                  required
                  value={command}
                  onChange={(event) => setCommand(event.target.value)}
                  placeholder="npx or mcp-server-filesystem"
                />
              </label>
              <label>
                Arguments
                <input
                  value={args}
                  onChange={(event) => setArgs(event.target.value)}
                  placeholder="-y package-name C:\approved-folder"
                />
              </label>
            </>
          ) : (
            <fieldset className="tool-checkboxes">
              <legend>Pipeline tools</legend>
              {extensionTools.map((tool) => (
                <label key={tool.id}>
                  <input
                    type="checkbox"
                    checked={pipelineTools.includes(tool.id)}
                    onChange={() =>
                      setPipelineTools((current) =>
                        current.includes(tool.id)
                          ? current.filter((id) => id !== tool.id)
                          : [...current, tool.id],
                      )
                    }
                  />{" "}
                  {tool.name}
                </label>
              ))}
            </fieldset>
          )}
          <button>Add extension</button>
        </form>
        <div className="tool-connection-list">
          {connections.map((connection) => (
            <div key={connection.id}>
              <strong>{connection.name}</strong>
              <small>
                {connection.kind} ·{" "}
                {connection.enabled ? "enabled" : "disabled"}
                {connection.command ? ` · ${connection.command}` : ""}
              </small>
              <button
                type="button"
                className="danger"
                onClick={() =>
                  void api(`tools/connections/${connection.id}`, {
                    method: "DELETE",
                  })
                    .then(onChanged)
                    .then(() => done("Connection removed."))
                    .catch((error) => fail((error as Error).message))
                }
              >
                Remove
              </button>
            </div>
          ))}
        </div>
      </Card>
      <Card title="Tool permissions">
        <form onSubmit={submitPolicy}>
          <label>
            Tool
            <select
              value={policyTool}
              onChange={(event) => setPolicyTool(event.target.value)}
            >
              <option value="">Choose tool</option>
              {tools.map((tool) => (
                <option value={tool.id} key={tool.id}>
                  {tool.name}
                </option>
              ))}
            </select>
          </label>
          <div className="tool-policy-grid">
            <label>
              Model
              <select
                value={policyModel}
                onChange={(event) => setPolicyModel(event.target.value)}
              >
                <option value="">Any model</option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Project
              <select
                value={policyProject}
                onChange={(event) => setPolicyProject(event.target.value)}
              >
                <option value="">Any project</option>
                {projects.map((project) => (
                  <option key={project.id} value={project.id}>
                    {project.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label className="check">
            <input
              type="checkbox"
              checked={requiresApproval}
              onChange={(event) => setRequiresApproval(event.target.checked)}
            />{" "}
            Require explicit run approval
          </label>
          <button>Add permission</button>
        </form>
        <div className="tool-permission-list">
          {permissions.map((permission) => (
            <p key={permission.id}>
              <strong>{permission.toolId}</strong> ·{" "}
              {models.find((model) => model.id === permission.modelId)?.name ||
                "any model"}{" "}
              ·{" "}
              {projects.find((project) => project.id === permission.projectId)
                ?.name || "any project"}{" "}
              ·{" "}
              {permission.requireApproval
                ? "approval required"
                : "auto-approved"}
            </p>
          ))}
        </div>
      </Card>
      <Card title="Agent task runner">
        <p className="hint">
          This invokes a configured function with an explicit model/project
          scope. Use it to validate permissions and extension results before
          enabling an autonomous model workflow.
        </p>
        <form onSubmit={execute}>
          <label>
            Tool
            <select
              required
              value={runTool}
              onChange={(event) => setRunTool(event.target.value)}
            >
              <option value="">Choose tool</option>
              {tools.map((tool) => (
                <option value={tool.id} key={tool.id}>
                  {tool.name}
                </option>
              ))}
            </select>
          </label>
          <div className="tool-policy-grid">
            <label>
              Model
              <select
                value={runModel}
                onChange={(event) => setRunModel(event.target.value)}
              >
                <option value="">No model scope</option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Project
              <select
                value={runProject}
                onChange={(event) => setRunProject(event.target.value)}
              >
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
            Function arguments (JSON)
            <textarea
              value={runArguments}
              onChange={(event) => setRunArguments(event.target.value)}
            />
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={approved}
              onChange={(event) => setApproved(event.target.checked)}
            />{" "}
            I approve this tool execution
          </label>
          <button>Run agent tool</button>
        </form>
        <div className="agent-run-list">
          {runs.map((run) => (
            <details key={run.id}>
              <summary>
                {run.toolId} · {run.status}
              </summary>
              {run.output && <pre>{run.output}</pre>}
              {run.error && <p className="error-text">{run.error}</p>}
            </details>
          ))}
        </div>
      </Card>
    </div>
  );
}
