import { useCallback, useEffect, useMemo, useState } from "react";
import { API_ORIGIN, api, list } from "../shared/api";
import type {
  AgentRun,
  AgentTask,
  Automation,
  Chat,
  ChatStreamEvent,
  Collection,
  Job,
  MediaJob,
  Message,
  Metrics,
  Model,
  Overlay,
  Project,
  RunnerStatus,
  ToolConnection,
  ToolDefinition,
  ToolPermission,
} from "../shared/types";

export function useWorkspace() {
  const [tab, setTab] = useState<
    "chat" | "rag" | "training" | "models" | "media" | "tools"
  >("chat");
  const [models, setModels] = useState<Model[]>([]);
  const [runners, setRunners] = useState<RunnerStatus[]>([]);
  const [collections, setCollections] = useState<Collection[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [chats, setChats] = useState<Chat[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [mediaJobs, setMediaJobs] = useState<MediaJob[]>([]);
  const [toolCatalog, setToolCatalog] = useState<ToolDefinition[]>([]);
  const [toolConnections, setToolConnections] = useState<ToolConnection[]>([]);
  const [toolPermissions, setToolPermissions] = useState<ToolPermission[]>([]);
  const [agentRuns, setAgentRuns] = useState<AgentRun[]>([]);
  const [agentTasks, setAgentTasks] = useState<AgentTask[]>([]);
  const [automations, setAutomations] = useState<Automation[]>([]);
  const [metrics, setMetrics] = useState<Metrics>();
  const [active, setActive] = useState<Chat>();
  const [draft, setDraft] = useState<
    Partial<
      Pick<
        Chat,
        | "projectId"
        | "modelId"
        | "collectionId"
        | "ragMode"
        | "ragTopK"
        | "ragEnabled"
        | "webEnabled"
      >
    >
  >({});
  const [draftVersion, setDraftVersion] = useState(0);
  const [histories, setHistories] = useState<Record<string, Message[]>>({});
  const [filter, setFilter] = useState("");
  const [chatSearchOpen, setChatSearchOpen] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [ragEditor, setRagEditor] = useState<Collection | "new">();
  const [trainingSetupOpen, setTrainingSetupOpen] = useState(false);
  const [navigationOpen, setNavigationOpen] = useState(false);
  const [overlay, setOverlay] = useState<Overlay>();
  const [apiOnline, setAPIOnline] = useState(false);

  useEffect(() => {
    let icon = document.querySelector<HTMLLinkElement>('link[rel="icon"]');
    if (!icon) {
      icon = document.createElement("link");
      icon.rel = "icon";
      document.head.append(icon);
    }
    icon.href = "/sypra.ico";
  }, []);

  useEffect(() => {
    if (!notice && !error) return;
    const timeout = window.setTimeout(() => {
      setNotice("");
      setError("");
    }, 1000);
    return () => window.clearTimeout(timeout);
  }, [notice, error]);

  const refresh = async () => {
    try {
      const [
        modelsResponse,
        runnersResponse,
        collectionsResponse,
        projectsResponse,
        chatsResponse,
        jobsResponse,
        mediaJobsResponse,
        toolsResponse,
        connectionsResponse,
        permissionsResponse,
        agentRunsResponse,
        agentTasksResponse,
        automationsResponse,
        metricsResponse,
      ] = await Promise.all([
        api<Model[] | null>("models"),
        api<RunnerStatus[] | null>("runners"),
        api<Collection[] | null>("rag/collections"),
        api<Project[] | null>("projects"),
        api<Chat[] | null>("chats"),
        api<Job[] | null>("training/jobs"),
        api<MediaJob[] | null>("media/jobs"),
        api<ToolDefinition[] | null>("tools/catalog"),
        api<ToolConnection[] | null>("tools/connections"),
        api<ToolPermission[] | null>("tools/permissions"),
        api<AgentRun[] | null>("agents/runs"),
        api<AgentTask[] | null>("agents/tasks"),
        api<Automation[] | null>("automations"),
        api<Metrics>("metrics"),
      ]);
      const nextChats = list(chatsResponse);
      setModels(list(modelsResponse));
      setRunners(list(runnersResponse));
      setCollections(list(collectionsResponse));
      setProjects(list(projectsResponse));
      setChats(nextChats);
      setJobs(list(jobsResponse));
      setMediaJobs(list(mediaJobsResponse));
      setToolCatalog(list(toolsResponse));
      setToolConnections(list(connectionsResponse));
      setToolPermissions(list(permissionsResponse));
      setAgentRuns(list(agentRunsResponse));
      setAgentTasks(list(agentTasksResponse));
      setAutomations(list(automationsResponse));
      setMetrics(metricsResponse);
      setAPIOnline(true);
      setActive((current) =>
        current
          ? nextChats.find((chat) => chat.id === current.id) || current
          : current,
      );
    } catch (e) {
      setAPIOnline(false);
      setError((e as Error).message);
    }
  };

  const checkAPIHealth = async () => {
    try {
      const response = await fetch(`${API_ORIGIN}/healthz`, {
        cache: "no-store",
      });
      setAPIOnline(response.ok);
    } catch {
      setAPIOnline(false);
    }
  };

  const loadHistory = async (chatID: string) => {
    const serverHistory = list(
      await api<Message[] | null>(`chats/${chatID}/messages`),
    );
    setHistories((current) => {
      const localPending = (current[chatID] || []).filter(
        (message) => message.pending,
      );
      const pendingUser = localPending.find(
        (message) => message.role === "user",
      );
      const requestIsPersisted = Boolean(
        pendingUser &&
        serverHistory.some(
          (message) =>
            message.role === "user" && message.content === pendingUser.content,
        ),
      );
      const pending =
        requestIsPersisted ||
        serverHistory.some((message) => message.status === "working")
          ? []
          : localPending;
      return { ...current, [chatID]: [...serverHistory, ...pending] };
    });
  };

  const open = async (chat: Chat, updateURL = true) => {
    setActive(chat);
    setDraft({});
    setTab("chat");
    if (updateURL && window.location.pathname !== `/chat/${chat.id}`) {
      window.history.pushState({}, "", `/chat/${chat.id}`);
    }
    try {
      await loadHistory(chat.id);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    void refresh();
    void checkAPIHealth();
    const refreshTimer = window.setInterval(refresh, 5000);
    const healthTimer = window.setInterval(checkAPIHealth, 5000);
    return () => {
      window.clearInterval(refreshTimer);
      window.clearInterval(healthTimer);
    };
  }, []);

  useEffect(() => {
    const followURL = () => {
      const match = /^\/chat\/([0-9a-f-]{36})$/i.exec(window.location.pathname);
      const chat = match && chats.find((item) => item.id === match[1]);
      if (chat && chat.id !== active?.id) {
        void open(chat, false);
      }
    };
    followURL();
    window.addEventListener("popstate", followURL);
    return () => window.removeEventListener("popstate", followURL);
  }, [chats, active?.id]);

  const create = (projectId = "", initial: Partial<Chat> = {}) => {
    setActive(undefined);
    setDraft({ ...initial, projectId });
    setDraftVersion((current) => current + 1);
    setTab("chat");
    window.history.pushState({}, "", "/");
  };
  const bind = async (
    kind:
      | "modelId"
      | "collectionId"
      | "ragMode"
      | "ragTopK"
      | "ragEnabled"
      | "webEnabled",
    value: string | number | boolean,
  ) => {
    try {
      if (!active) {
        setDraft((current) => ({ ...current, [kind]: value }));
        return;
      }
      const bindingChange = kind === "collectionId";
      if (
        bindingChange &&
        active.collectionId &&
        value !== active.collectionId
      ) {
        setError(
          "This chat is permanently bound to its RAG collection. Start a new chat to use different knowledge.",
        );
        return;
      }
      const chat = await api<Chat>(`chats/${active.id}`, {
        method: "PATCH",
        body: JSON.stringify({ [kind]: value }),
      });
      setActive(chat);
      setChats((current) =>
        current.map((item) => (item.id === chat.id ? chat : item)),
      );
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const append = (chatID: string, messages: Message[]) => {
    const createdAt = new Date().toISOString();
    setHistories((current) => ({
      ...current,
      [chatID]: [
        ...(current[chatID] || []),
        ...messages.map((message) => ({
          ...message,
          createdAt: message.createdAt || createdAt,
        })),
      ],
    }));
  };
  const settle = (chatID: string, response: string, sources?: string[]) => {
    setHistories((current) => ({
      ...current,
      [chatID]: (current[chatID] || []).map((message) =>
        message.pending
          ? {
              ...message,
              pending: false,
              content:
                message.role === "assistant" ? response : message.content,
              sources: message.role === "assistant" ? sources : message.sources,
            }
          : message,
      ),
    }));
    void loadHistory(chatID).catch(() => undefined);
  };
  const applyChatStream = useCallback(
    (chatID: string, event: ChatStreamEvent) => {
      setHistories((current) => {
        const history = current[chatID] || [];
        let applied = false;
        const next = history.map((message) => {
          const isPendingAssistant =
            !applied &&
            message.role === "assistant" &&
            (message.pending || message.status === "working");
          if (message.id !== event.messageID && !isPendingAssistant)
            return message;
          applied = true;
          return {
            ...message,
            id: event.messageID,
            content: event.content,
            parts: event.parts || message.parts,
            status: event.status,
            pending: false,
            sources: event.sources || message.sources,
            latencyMs: event.latencyMs || message.latencyMs,
          };
        });
        return { ...current, [chatID]: next };
      });
    },
    [],
  );
  const done = (message: string) => {
    setNotice(message);
    setError("");
    void refresh();
  };
  const remove = (kind: "chat" | "rag" | "model", id: string) =>
    setOverlay({ kind: "delete", target: kind, id });
  const updateChat = async (
    chatID: string,
    patch: Partial<Pick<Chat, "title" | "projectId" | "pinned">>,
  ) => {
    const updated = await api<Chat>(`chats/${chatID}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
    setChats((current) =>
      current.map((item) => (item.id === updated.id ? updated : item)),
    );
    setActive((current) => (current?.id === updated.id ? updated : current));
    return updated;
  };
  const renameChat = async (chatID: string, title: string) => {
    if (!title.trim()) return;
    try {
      await updateChat(chatID, { title: title.trim() });
      setOverlay(undefined);
      done("Chat renamed.");
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const togglePinnedChat = async (chat: Chat) => {
    try {
      await updateChat(chat.id, { pinned: !chat.pinned });
      done(chat.pinned ? "Chat unpinned." : "Chat pinned.");
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const moveChatToProject = async (chat: Chat, projectID: string) => {
    try {
      await updateChat(chat.id, { projectId: projectID });
      const project = projects.find((item) => item.id === projectID);
      done(project ? `Moved to ${project.name}.` : "Removed from project.");
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const confirmDelete = async () => {
    if (!overlay || overlay.kind !== "delete") return;
    const { target: kind, id } = overlay;
    setOverlay(undefined);
    try {
      const path =
        kind === "chat"
          ? `chats/${id}`
          : kind === "rag"
            ? `rag/collections/${id}`
            : kind === "project"
              ? `projects/${id}`
              : `models/${id}`;
      await api(path, { method: "DELETE" });
      if (kind === "chat" && active?.id === id) {
        setActive(undefined);
        window.history.pushState({}, "", "/");
      }
      if (kind === "project") {
        setProjects((current) => current.filter((project) => project.id !== id));
        setChats((current) =>
          current.map((chat) =>
            chat.projectId === id ? { ...chat, projectId: "" } : chat,
          ),
        );
        setActive((current) =>
          current?.projectId === id
            ? { ...current, projectId: "" }
            : current,
        );
      }
      done(`${kind === "rag" ? "RAG collection" : kind} deleted.`);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const createProject = async (name: string, chat?: Chat) => {
    setOverlay(undefined);
    if (!name.trim()) return;
    try {
      const project = await api<Project>("projects", {
        method: "POST",
        body: JSON.stringify({ name: name.trim() }),
      });
      setProjects((current) => [project, ...current]);
      if (chat) await moveChatToProject(chat, project.id);
      else done(`Created ${project.name}.`);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const createRAGChat = async (collectionId: string) => {
    create("", { collectionId });
  };
  const setDefaultBaseModel = async (modelID: string) => {
    try {
      const updated = await api<Model>(`models/${modelID}/default`, {
        method: "POST",
      });
      setModels((current) =>
        current.map((model) =>
          model.kind === "base"
            ? { ...model, default: model.id === updated.id }
            : model,
        ),
      );
      done(`${updated.name} is now the default base model.`);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const startModel = async (modelID: string) => {
    try {
      await api<RunnerStatus>(`models/${modelID}/start`, { method: "POST" });
      done("Model runner is starting. It will become selectable when healthy.");
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const stopModel = async (modelID: string) => {
    try {
      await api<RunnerStatus>(`models/${modelID}/stop`, { method: "POST" });
      done("Model runner stopped.");
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const visibleChats = useMemo(
    () =>
      chats
        .filter((chat) =>
          chat.title.toLowerCase().includes(filter.toLowerCase()),
        )
        .sort((left, right) => {
          if (left.pinned !== right.pinned) return left.pinned ? -1 : 1;
          return 0;
        }),
    [chats, filter],
  );
  const ungroupedChats = visibleChats.filter((chat) => !chat.projectId);
  const baseModels = models.filter(
    (model) => model.kind !== "slm" && !model.provider,
  );
  const cloudModels = models.filter(
    (model) => model.kind !== "slm" && model.provider,
  );
  const slms = models.filter((model) => model.kind === "slm");
  const activeModelIDs = new Set(
    runners
      .filter((runner) => runner.state === "running")
      .map((runner) => runner.modelId),
  );
  const selectableModels = models.filter(
    (model) =>
      Boolean(model.provider) ||
      Boolean(model.endpoint) ||
      activeModelIDs.has(model.id),
  );
  return {
    tab,
    setTab,
    models,
    runners,
    collections,
    projects,
    chats,
    jobs,
    mediaJobs,
    toolCatalog,
    toolConnections,
    toolPermissions,
    agentRuns,
    agentTasks,
    automations,
    metrics,
    active,
    draft,
    draftVersion,
    histories,
    filter,
    setFilter,
    chatSearchOpen,
    setChatSearchOpen,
    error,
    setError,
    notice,
    ragEditor,
    setRagEditor,
    trainingSetupOpen,
    setTrainingSetupOpen,
    navigationOpen,
    setNavigationOpen,
    overlay,
    setOverlay,
    apiOnline,
    refresh,
    loadHistory,
    open,
    create,
    bind,
    append,
    settle,
    applyChatStream,
    done,
    remove,
    renameChat,
    togglePinnedChat,
    moveChatToProject,
    confirmDelete,
    createProject,
    createRAGChat,
    setDefaultBaseModel,
    startModel,
    stopModel,
    visibleChats,
    ungroupedChats,
    baseModels,
    cloudModels,
    slms,
    activeModelIDs,
    selectableModels,
  };
}
