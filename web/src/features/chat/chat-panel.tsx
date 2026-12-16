import { useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import { API, api, attachmentParts } from "../../shared/api";
import {
  ArrowUpIcon,
  GlobeIcon,
  PaperclipIcon,
  RAGIcon,
  ToolsIcon,
} from "../../shared/icons";
import { MediaPart, RichText } from "./message-content";
import {
  MessageTimestamp,
  PromptCopyAction,
  ResponseActions,
  WorkedFor,
} from "./response-actions";
import type {
  Chat,
  ChatStreamEvent,
  Collection,
  ContentPart,
  Message,
  Model,
} from "../../shared/types";
export function ChatPanel({
  chat,
  draft,
  messages,
  models,
  activeModelIDs,
  collections,
  bind,
  created,
  append,
  settle,
  reload,
  onStream,
  done,
  fail,
}: {
  chat?: Chat;
  draft: Partial<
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
  >;
  messages: Message[];
  models: Model[];
  activeModelIDs: Set<string>;
  collections: Collection[];
  bind: (
    kind:
      | "modelId"
      | "collectionId"
      | "ragMode"
      | "ragTopK"
      | "ragEnabled"
      | "webEnabled",
    value: string | number | boolean,
  ) => Promise<void>;
  created: (chat: Chat) => Promise<void>;
  append: (id: string, messages: Message[]) => void;
  settle: (id: string, response: string, sources?: string[]) => void;
  reload: (chatID: string) => Promise<void>;
  onStream: (chatID: string, event: ChatStreamEvent) => void;
  done: (message: string) => void;
  fail: (message: string) => void;
}) {
  const [prompt, setPrompt] = useState(""),
    [attachments, setAttachments] = useState<ContentPart[]>([]),
    [busy, setBusy] = useState(false),
    [picker, setPicker] = useState(false),
    [ragPicker, setRagPicker] = useState(false),
    [toolsEnabled, setToolsEnabled] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const binding = chat || draft;
  const selected = models.find((model) => model.id === binding.modelId);
  const attachedRAG = collections.find(
    (collection) => collection.id === binding.collectionId,
  );
  const defaultModel = models.find((model) => model.default);
  const effectiveModel = selected || defaultModel;
  const modelAvailable = Boolean(
    effectiveModel &&
    (effectiveModel.provider ||
      effectiveModel.endpoint ||
      activeModelIDs.has(effectiveModel.id)),
  );
  const isWorking = messages.some(
    (message) => message.pending || message.status === "working",
  );
  const cliLocked = Boolean(chat?.cliSessionActive);
  const hasPrompt = Boolean(prompt.trim());
  const cancel = async () => {
    if (!chat || !isWorking) return;
    try {
      await api(`chats/${chat.id}/cancel`, { method: "POST" });
      await reload(chat.id);
    } catch (e) {
      fail((e as Error).message);
    }
  };
  useEffect(() => {
    const element = scrollRef.current;
    if (element)
      element.scrollTo({ top: element.scrollHeight, behavior: "smooth" });
  }, [messages.length, messages.at(-1)?.content]);
  useEffect(() => {
    if (!chat || !isWorking) return;
    const events = new EventSource(`${API}chats/${chat.id}/events`);
    events.onmessage = (event) => {
      try {
        onStream(chat.id, JSON.parse(event.data) as ChatStreamEvent);
      } catch {
        // A malformed event must not tear down a running chat; polling below
        // remains a durable recovery path.
      }
    };
    return () => events.close();
  }, [chat?.id, isWorking, onStream]);
  useEffect(() => {
    if (!chat || !isWorking) return;
    const timer = window.setInterval(() => {
      void reload(chat.id).catch(() => undefined);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [chat, isWorking, reload]);
  useEffect(() => {
    const key = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape" && isWorking) {
        event.preventDefault();
        void cancel();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [isWorking, chat?.id]);
  const send = async (event: FormEvent) => {
    event.preventDefault();
    const text = prompt.trim();
    if (!text || busy || isWorking || cliLocked || !modelAvailable) return;
    setBusy(true);
    let target = chat;
    try {
      if (!target) {
        target = await api<Chat>("chats", {
          method: "POST",
          body: JSON.stringify(draft),
        });
        await created(target);
      }
      const stamp = Date.now();
      append(target.id, [
        {
          id: `pending-user-${stamp}`,
          role: "user",
          content: text,
          pending: true,
        },
        {
          id: `pending-assistant-${stamp}`,
          role: "assistant",
          content: "Working…",
          pending: true,
        },
      ]);
      setPrompt("");
      setAttachments([]);
      await api<{
        status: string;
      }>("chat", {
        method: "POST",
        body: JSON.stringify({
          chatID: target.id,
          prompt: text,
          parts: attachments,
          temperature: 0.2,
          ragEnabled: binding.ragEnabled ?? true,
          webSearch: binding.webEnabled ? true : undefined,
          toolsEnabled,
          async: true,
        }),
      });
      await reload(target.id);
    } catch (e) {
      if (target)
        settle(target.id, `Unable to get a response: ${(e as Error).message}`);
      fail((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const keyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  };
  const useRAG = (collectionID: string) => {
    void bind("collectionId", collectionID);
    setRagPicker(false);
  };
  return (
    <div className="chat-view">
      <div className="conversation" ref={scrollRef}>
        {messages.length ? (
          messages.map((message) => (
            <article
              className={`message ${message.role}${message.pending || message.status === "working" ? " pending" : ""}`}
              key={message.id}
            >
              <div>
                {message.role === "assistant" &&
                  !message.pending &&
                  message.status === "completed" && (
                    <WorkedFor latencyMs={message.latencyMs} />
                  )}
                <RichText value={message.content} />
                {message.parts?.length ? (
                  <div className="content-parts">
                    {message.parts.map((part, index) => (
                      <MediaPart key={index} part={part} />
                    ))}
                  </div>
                ) : null}
                {message.sources?.length ? (
                  <div className="sources">
                    Sources:{" "}
                    {message.sources.map((source) => (
                      <span key={source}>{source.split(/[\\/]/).pop()}</span>
                    ))}
                  </div>
                ) : null}
                <div className="message-footer">
                  <MessageTimestamp value={message.createdAt} />
                  {message.role === "user" && (
                    <PromptCopyAction
                      value={message.content}
                      done={done}
                      fail={fail}
                    />
                  )}
                  {message.role === "assistant" &&
                    !message.pending &&
                    message.status !== "working" && (
                      <ResponseActions
                        message={message}
                        done={done}
                        fail={fail}
                      />
                    )}
                </div>
              </div>
            </article>
          ))
        ) : (
          <div className="welcome">
            <img
              className="welcome-mark logo-mark"
              src="/sypra.ico"
              alt="Sypra logo"
            />
            <h1>How can I help you today?</h1>
            <p>
              Choose a model below, attach knowledge when needed, and start a
              conversation.
            </p>
          </div>
        )}
      </div>
      <form className="composer" onSubmit={send}>
        <textarea
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          onKeyDown={keyDown}
          placeholder={
            cliLocked
              ? "This chat is active in the CLI session."
              : isWorking
                ? "This chat is generating a response..."
                : "Message Sypra..."
          }
          aria-label="Message"
          disabled={isWorking || cliLocked}
        />
        <div className="composer-tools">
          <label
            className="chip icon-button attachment-button"
            title="Attach files"
            aria-label="Attach files"
          >
            <PaperclipIcon />
            <input
              disabled={cliLocked}
              type="file"
              multiple
              onChange={async (event) => {
                try {
                  setAttachments(
                    await attachmentParts(Array.from(event.target.files || [])),
                  );
                } catch (error) {
                  fail(error instanceof Error ? error.message : String(error));
                }
              }}
            />
          </label>
          <button
            type="button"
            className="chip"
            disabled={isWorking || cliLocked}
            title={
              cliLocked
                ? "This chat is active in the CLI session"
                : isWorking
                  ? "Wait for the active generation to complete before changing models"
                  : "Choose a model"
            }
            onClick={() => setPicker((value) => !value)}
          >
            {selected?.name || defaultModel?.name || "No active model"}{" "}
            <span>⌄</span>
          </button>
          <button
            type="button"
            className={`chip rag-binding toggle-button ${attachedRAG && binding.ragEnabled !== false ? "enabled" : ""}`}
            disabled={isWorking || (!attachedRAG && !collections.length)}
            aria-label={
              attachedRAG
                ? binding.ragEnabled !== false
                  ? `Disable ${attachedRAG.name}`
                  : `Enable ${attachedRAG.name}`
                : "Attach a RAG collection"
            }
            title={
              attachedRAG
                ? binding.ragEnabled !== false
                  ? `${attachedRAG.name} is enabled — click to disable for the next message`
                  : `${attachedRAG.name} is disabled — click to enable for the next message`
                : "Attach a RAG collection"
            }
            onClick={() =>
              attachedRAG
                ? void bind("ragEnabled", binding.ragEnabled === false)
                : setRagPicker((value) => !value)
            }
          >
            <RAGIcon />
            <span>{attachedRAG ? attachedRAG.name : "Add RAG"}</span>
          </button>
          <button
            type="button"
            className={`chip icon-button toggle-button ${binding.webEnabled ? "enabled" : ""}`}
            disabled={isWorking}
            aria-label={
              binding.webEnabled ? "Disable web access" : "Enable web access"
            }
            title={
              binding.webEnabled
                ? "Web access enabled — click to disable"
                : "Web access disabled — click to enable"
            }
            onClick={() => void bind("webEnabled", !binding.webEnabled)}
          >
            <GlobeIcon />
          </button>
          <button
            type="button"
            className={`chip icon-button toggle-button ${toolsEnabled ? "enabled" : ""}`}
            disabled={isWorking}
            aria-label={
              toolsEnabled ? "Disable model tools" : "Enable model tools"
            }
            title={
              toolsEnabled
                ? "Model tools enabled — click to disable"
                : "Model tools disabled — click to enable"
            }
            onClick={() => setToolsEnabled((value) => !value)}
          >
            <ToolsIcon />
          </button>
        </div>
        {attachments.length > 0 && (
          <div className="attachment-previews">
            {attachments.map((part, index) => (
              <div
                className="attachment-preview"
                key={`${part.name || part.type}-${index}`}
              >
                {part.type === "image_url" ? (
                  <img
                    src={part.data || part.url}
                    alt={part.name || "Attached image"}
                  />
                ) : (
                  <span>
                    {part.type === "input_audio"
                      ? "Audio"
                      : part.type === "video_url"
                        ? "Video"
                        : "Document"}{" "}
                    · {part.name || "attachment"}
                  </span>
                )}
                <button
                  type="button"
                  aria-label={`Remove ${part.name || "attachment"}`}
                  onClick={() =>
                    setAttachments((current) =>
                      current.filter(
                        (_, attachmentIndex) => attachmentIndex !== index,
                      ),
                    )
                  }
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}
        {picker && (
          <div className="model-picker">
            {defaultModel &&
              (defaultModel.provider ||
                defaultModel.endpoint ||
                activeModelIDs.has(defaultModel.id)) && (
                <button
                  type="button"
                  onClick={() => {
                    void bind("modelId", "");
                    setPicker(false);
                  }}
                >
                  Use default: {defaultModel.name}
                </button>
              )}
            {models
              .filter(
                (model) =>
                  Boolean(model.provider) ||
                  Boolean(model.endpoint) ||
                  activeModelIDs.has(model.id),
              )
              .map((model) => (
                <button
                  type="button"
                  onClick={() => {
                    void bind("modelId", model.id);
                    setPicker(false);
                  }}
                  key={model.id}
                >
                  {model.name}
                  <small>
                    {model.kind === "base" ? "Base model" : "Fine-tuned model"}
                  </small>
                </button>
              ))}
          </div>
        )}
        {ragPicker && (
          <div className="rag-picker">
            <p className="rag-picker-title">Attach a RAG collection</p>
            {collections.length ? (
              collections.map((collection) => (
                <button
                  type="button"
                  key={collection.id}
                  onClick={() => useRAG(collection.id)}
                >
                  <b>{collection.name}</b>
                  <small>Attach this collection to the current chat</small>
                </button>
              ))
            ) : (
              <p>No RAG collections yet.</p>
            )}
          </div>
        )}
        {isWorking && (
          <button
            type="button"
            className="cancel-generation"
            onClick={() => void cancel()}
          >
            Stop (Esc)
          </button>
        )}
        <button
          className="send"
          aria-label="Send message"
          title="Send message"
          disabled={
            !hasPrompt || busy || isWorking || cliLocked || !modelAvailable
          }
        >
          <ArrowUpIcon />
        </button>
        <small
          className={`composer-hint${isWorking || cliLocked || !modelAvailable ? " generation-lock" : ""}`}
        >
          {cliLocked
            ? `CLI session is active in ${chat?.workspacePath}. Run sypra chat --session ${chat?.id} --close from that folder to unlock this chat.`
            : isWorking
              ? "Generation in progress - this chat is locked until the response completes."
              : attachedRAG
                ? `${attachedRAG.name} is attached; retrieval is ${binding.ragEnabled !== false ? "on" : "off"} for the next message.`
                : !modelAvailable
                  ? "Start a local model from the Models catalog before sending a chat."
                  : "Enter to send - Shift+Enter for a new line"}
        </small>
      </form>
    </div>
  );
}
