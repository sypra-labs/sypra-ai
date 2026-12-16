export type Model = {
  id: string;
  name: string;
  path: string;
  format: string;
  endpoint: string;
  provider?: "openai" | "xai" | "gemini";
  remoteId?: string;
  family?: string;
  modalities?: string[];
  kind?: "base" | "slm";
  default?: boolean;
  parentModel?: string;
  method?: string;
  version?: string;
  status?: "candidate" | "production" | "archived";
  metrics?: Record<string, number>;
};

export type RunnerStatus = {
  modelId: string;
  baseModelId?: string;
  runtime?: string;
  state: "stopped" | "starting" | "running" | "failed" | "unsupported";
  endpoint?: string;
  pid?: number;
  error?: string;
};
export type LocalCatalogEntry = {
  name: string;
  path: string;
  family: string;
  format: string;
  registered: boolean;
};
export type Collection = {
  id: string;
  name: string;
  embeddingModel?: string;
  chunkUnit?: string;
  embeddingVersion?: string;
  chunkSize: number;
  documentCount: number;
  routingTags?: string[];
};
export type RAGDocument = {
  id: string;
  collectionId: string;
  name: string;
  source: string;
  path?: string;
  url?: string;
  contentType?: string;
  metadata?: Record<string, string>;
  extractionStatus: "complete" | "pending" | "failed" | string;
  extractionError?: string;
  extractor?: string;
  chunkCount: number;
  refreshIntervalMinutes?: number;
  lastRefreshedAt?: string;
  nextRefreshAt?: string;
};
export type RetrievalResult = {
  chunk: {
    id: string;
    documentId?: string;
    source: string;
    content: string;
    position: number;
    metadata?: Record<string, string>;
  };
  score: number;
  semanticScore: number;
  lexicalScore: number;
  previous?: { content: string; position: number };
  next?: { content: string; position: number };
  document?: RAGDocument;
  location: string;
};
export type EvaluationSet = {
  id: string;
  collectionId: string;
  name: string;
  cases: {
    id: string;
    query: string;
    relevantDocumentIds?: string[];
    relevantChunkIds?: string[];
  }[];
};
export type EvaluationRun = {
  id: string;
  metrics: Record<string, number>;
  createdAt: string;
};
export type Project = { id: string; name: string };
export type Chat = {
  id: string;
  title: string;
  projectId?: string;
  modelId?: string;
  collectionId?: string;
  ragMode?: "focused" | "full";
  ragTopK?: number;
  ragEnabled?: boolean;
  webEnabled?: boolean;
  pinned?: boolean;
  workspacePath?: string;
  cliSessionActive?: boolean;
};
export type ContentPart = {
  type:
    | "text"
    | "markdown"
    | "diagram"
    | "image_url"
    | "image"
    | "video_url"
    | "video"
    | "input_audio"
    | "audio"
    | "file"
    | "artifact";
  text?: string;
  url?: string;
  data?: string;
  name?: string;
  mimeType?: string;
};
export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  parts?: ContentPart[];
  sources?: string[];
  status?: "working" | "completed" | "failed" | "cancelled";
  createdAt?: string;
  latencyMs?: number;
  pending?: boolean;
};
export type ChatStreamEvent = {
  messageID: string;
  content: string;
  parts?: ContentPart[];
  status: "working" | "completed" | "failed" | "cancelled";
  sources?: string[];
  latencyMs?: number;
};
export type MediaJob = {
  id: string;
  kind: "ocr" | "transcription" | "image_generation" | "image_edit";
  prompt?: string;
  inputName?: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  phase?: string;
  progress: number;
  outputUrl?: string;
  outputMime?: string;
  text?: string;
  error?: string;
  createdAt: string;
};
export type ToolDefinition = {
  id: string;
  name: string;
  description: string;
  source: string;
  inputSchema: Record<string, unknown>;
};
export type ToolConnection = {
  id: string;
  name: string;
  kind: "mcp" | "pipeline";
  command?: string;
  args?: string[];
  toolIds?: string[];
  enabled: boolean;
  status?: string;
  error?: string;
};
export type ToolPermission = {
  id: string;
  toolId: string;
  modelId?: string;
  projectId?: string;
  enabled: boolean;
  requireApproval: boolean;
};
export type AgentRun = {
  id: string;
  modelId?: string;
  projectId?: string;
  toolId: string;
  arguments: Record<string, unknown>;
  status: string;
  output?: string;
  error?: string;
  createdAt: string;
};
export type AgentTaskStep = {
  id: string;
  taskId: string;
  index: number;
  kind: string;
  status: string;
  summary: string;
  input?: Record<string, unknown>;
  output?: string;
  error?: string;
  createdAt: string;
  updatedAt: string;
};
export type AgentTask = {
  id: string;
  goal: string;
  modelId?: string;
  projectId?: string;
  chatId?: string;
  status: "queued" | "running" | "awaiting_approval" | "completed" | "failed" | "cancelled";
  maxSteps: number;
  stepCount: number;
  output?: string;
  error?: string;
  createdAt: string;
  updatedAt: string;
  finishedAt?: string;
  steps?: AgentTaskStep[];
};
export type Automation = {
  id: string;
  name: string;
  goal: string;
  modelId?: string;
  projectId?: string;
  intervalMinutes: number;
  enabled: boolean;
  lastRunAt?: string;
  nextRunAt: string;
};
export type Job = {
  id: string;
  name: string;
  method: string;
  status: string;
  progress: number;
  phase?: string;
  epoch?: number;
  epochs?: number;
  step?: number;
  steps?: number;
  tokens?: number;
  tokensPerSecond?: number;
  trainLoss?: number;
  evalLoss?: number;
  error?: string;
};
export type Metrics = {
  requests: number;
  trainingJobs: number;
  activeChats: number;
};
export type Overlay =
  | { kind: "delete"; target: "chat" | "rag" | "model" | "project"; id: string }
  | { kind: "rename"; chat: Chat }
  | { kind: "project"; chat?: Chat }
  | { kind: "profile" }
  | { kind: "settings" };
export type ChatBinding =
  | "modelId"
  | "collectionId"
  | "ragMode"
  | "ragTopK"
  | "ragEnabled"
  | "webEnabled";
export type MenuPosition = { top: number; left: number };
