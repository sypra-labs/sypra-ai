import { createRoot } from "react-dom/client";
import "./style.css";
import { NewChatIcon, SearchIcon, SettingsIcon } from "./shared/icons";
import {
  AppOverlay as WorkspaceOverlay,
  RagEditorOverlay,
} from "./layout/overlays";
import {
  ChatSidebarEntry,
  Group,
  ProjectSidebarEntry,
  RAGSidebarEntry,
  SidebarEntry,
} from "./layout/sidebar";
import { ChatPanel } from "./features/chat/chat-panel";
import { MediaPanel } from "./features/media/media-panel";
import { RagPanel } from "./features/rag/rag-panel";
import { ToolsPanel } from "./features/tools/tools-panel";
import { ModelsPanel } from "./features/model/models-panel";
import { TrainingPanel } from "./features/training/training-panel";
import { useWorkspace } from "./hooks/use-workspace";
function App() {
  const {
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
  } = useWorkspace();
  const connectedToolCount = toolCatalog.filter(
    (tool) => tool.source !== "builtin",
  ).length;
  return (
    <main className="app-shell">
      <aside className={`sidebar${navigationOpen ? " open" : ""}`}>
        <div className="brand">
          <img className="brand-mark" src="/sypra.ico" alt="Sypra logo" />
          <span>Sypra</span>
          <button
            type="button"
            className="sidebar-search"
            aria-label="Search chats"
            aria-pressed={chatSearchOpen}
            title="Search chats"
            onClick={() => setChatSearchOpen((value) => !value)}
          >
            <SearchIcon />
          </button>
        </div>
        <button
          type="button"
          className="new-chat"
          onClick={() => void create()}
        >
          <NewChatIcon /> New chat
        </button>
        {chatSearchOpen && (
          <label className="chat-filter">
            <span>Search chats</span>
            <input
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
              placeholder="Search chats"
            />
          </label>
        )}
        <Group title="Chats">
          {ungroupedChats.map((chat) => (
            <ChatSidebarEntry
              key={chat.id}
              selected={active?.id === chat.id}
              chat={chat}
              projects={projects}
              choose={() => void open(chat)}
              remove={() => void remove("chat", chat.id)}
              rename={() => setOverlay({ kind: "rename", chat })}
              togglePin={() => void togglePinnedChat(chat)}
              move={(projectID) => void moveChatToProject(chat, projectID)}
              createProject={() => setOverlay({ kind: "project", chat })}
            />
          ))}
        </Group>
        <Group title="Projects" action={() => setOverlay({ kind: "project" })}>
          {projects.map((project) => (
            <ProjectSidebarEntry
              key={project.id}
              project={project}
              chats={visibleChats.filter(
                (chat) => chat.projectId === project.id,
              )}
              projects={projects}
              selectedChatID={active?.id}
              choose={(chat) => void open(chat)}
              createChat={() => void create(project.id)}
              deleteProject={() =>
                setOverlay({ kind: "delete", target: "project", id: project.id })
              }
              remove={(chat) => void remove("chat", chat.id)}
              rename={(chat) => setOverlay({ kind: "rename", chat })}
              togglePin={(chat) => void togglePinnedChat(chat)}
              move={(chat, projectID) =>
                void moveChatToProject(chat, projectID)
              }
              createProjectForChat={(chat) =>
                setOverlay({ kind: "project", chat })
              }
            />
          ))}
        </Group>
        <Group
          title="RAGs"
          action={() => {
            setRagEditor("new");
          }}
          active={tab === "rag"}
        >
          {collections.map((collection) => (
            <RAGSidebarEntry
              key={collection.id}
              selected={active?.collectionId === collection.id}
              collection={collection}
              choose={() => {
                void bind("collectionId", collection.id);
                setTab("chat");
              }}
              edit={() => {
                setRagEditor(collection);
              }}
              remove={() => void remove("rag", collection.id)}
            />
          ))}
        </Group>
        <Group
          title="Base models"
          action={() => setTab("models")}
          onTitleClick={() => setTab("models")}
        >
          {baseModels
            .filter((model) =>
              selectableModels.some((candidate) => candidate.id === model.id),
            )
            .map((model) => (
              <SidebarEntry
                key={model.id}
                label={model.name}
                plain
                choose={() => {
                  void bind("modelId", model.id);
                  setTab("chat");
                }}
                remove={() => void remove("model", model.id)}
              />
            ))}
        </Group>
        <Group
          title="Cloud models"
          action={() => setTab("models")}
          onTitleClick={() => setTab("models")}
        >
          {cloudModels.map((model) => (
            <SidebarEntry
              key={model.id}
              label={model.name}
              choose={() => {
                void bind("modelId", model.id);
                setTab("chat");
              }}
              remove={() => void remove("model", model.id)}
            />
          ))}
        </Group>
        <Group
          title="Fine-tuning"
          action={() => setTrainingSetupOpen(true)}
          onTitleClick={() => setTab("training")}
          active={tab === "training"}
        >
          {slms
            .filter((model) =>
              selectableModels.some((candidate) => candidate.id === model.id),
            )
            .map((model) => (
              <SidebarEntry
                key={model.id}
                label={model.name}
                choose={() => {
                  void bind("modelId", model.id);
                  setTab("chat");
                }}
                remove={() => void remove("model", model.id)}
              />
            ))}
          {!slms.length && (
            <p className="sidebar-empty">No fine-tuned models yet.</p>
          )}
          <button
            className="sidebar-section-link"
            onClick={() => setTab("training")}
          >
            Runs & metrics ({jobs.length})
          </button>
        </Group>
        <Group
          title="Media workflows"
          action={() => setTab("media")}
          active={tab === "media"}
        >
          <button onClick={() => setTab("media")}>
            Jobs & outputs ({mediaJobs.length})
          </button>
        </Group>
        <Group
          title="Agents & tools"
          action={() => setTab("tools")}
          active={tab === "tools"}
        >
          <button onClick={() => setTab("tools")}>
            Tools & workflows
            {connectedToolCount > 0 && ` (${connectedToolCount})`}
          </button>
        </Group>
        <footer>
          <div className="sidebar-account">
            <button
              type="button"
              className="profile-button"
              onClick={() => setOverlay({ kind: "profile" })}
            >
              <span className="profile-avatar">S</span>
              <span>
                <strong>Local profile</strong>
                <small>Offline workspace</small>
              </span>
            </button>
            <button
              type="button"
              className="settings-button"
              aria-label="Open settings"
              title="Settings"
              onClick={() => setOverlay({ kind: "settings" })}
            >
              <SettingsIcon />
            </button>
          </div>
          <span>LOCAL CONTROL PLANE</span>
          <p>
            <strong>{metrics?.requests || 0}</strong> requests ·{" "}
            <strong>{metrics?.activeChats || 0}</strong> active chats ·{" "}
            <strong>{metrics?.trainingJobs || 0}</strong> runs
          </p>
        </footer>
      </aside>
      {navigationOpen && (
        <button
          className="sidebar-backdrop"
          aria-label="Close navigation"
          onClick={() => setNavigationOpen(false)}
        />
      )}
      <section className="workspace">
        <header>
          <div className="header-title">
            <button
              className="menu-toggle"
              type="button"
              aria-label="Open navigation"
              onClick={() => setNavigationOpen(true)}
            >
              ☰
            </button>
            {tab === "chat" && active && active.title !== "New chat" && (
              <div>
                <strong>{active.title}</strong>
                {active.projectId && <small>Project chat</small>}
              </div>
            )}
          </div>
          <span
            className={`local-status ${apiOnline ? "online" : "offline"}`}
            title={apiOnline ? "API is reachable" : "API is offline"}
          >
            <i aria-hidden="true" />
            {apiOnline ? "Online" : "Offline"}
          </span>
        </header>
        {error && (
          <p className="banner error" role="alert">
            {error}
          </p>
        )}
        {notice && (
          <p className="banner" role="status">
            {notice}
          </p>
        )}
        <div className="page-content">
          {tab === "chat" && (
            <ChatPanel
              key={active?.id || `new-${draftVersion}`}
              chat={active}
              draft={draft}
              messages={active ? histories[active.id] || [] : []}
              models={models}
              activeModelIDs={activeModelIDs}
              collections={collections}
              bind={bind}
              created={open}
              append={append}
              settle={settle}
              reload={loadHistory}
              onStream={applyChatStream}
              done={done}
              fail={setError}
            />
          )}
          {tab === "rag" && (
            <RagPanel
              collections={collections}
              chats={chats}
              openEditor={(collection) => setRagEditor(collection || "new")}
              openChat={open}
              createRAGChat={createRAGChat}
              onChanged={refresh}
              done={done}
              fail={setError}
            />
          )}
          {tab === "training" && (
            <TrainingPanel
              jobs={jobs}
              baseModels={baseModels}
              done={done}
              fail={setError}
            />
          )}
          {tab === "media" && (
            <MediaPanel
              jobs={mediaJobs}
              onChanged={refresh}
              done={done}
              fail={setError}
            />
          )}
          {tab === "tools" && (
            <ToolsPanel
              tools={toolCatalog}
              connections={toolConnections}
              permissions={toolPermissions}
              runs={agentRuns}
              tasks={agentTasks}
              automations={automations}
              models={models}
              projects={projects}
              onChanged={refresh}
              done={done}
              fail={setError}
            />
          )}
          {tab === "models" && (
            <ModelsPanel
              models={models}
              runners={runners}
              setDefaultBaseModel={setDefaultBaseModel}
              startModel={startModel}
              stopModel={stopModel}
              done={done}
              fail={setError}
            />
          )}
        </div>
      </section>
      <WorkspaceOverlay
        overlay={overlay}
        onClose={() => setOverlay(undefined)}
        onDelete={() => void confirmDelete()}
        onProject={(name, chat) => void createProject(name, chat)}
        onRename={(chatID, title) => void renameChat(chatID, title)}
      />
      {ragEditor && (
        <RagEditorOverlay
          editing={ragEditor === "new" ? undefined : ragEditor}
          onClose={() => setRagEditor(undefined)}
          onCreated={() => setTab("rag")}
          done={done}
          fail={setError}
        />
      )}
      {trainingSetupOpen && (
        <div
          className="modal-layer"
          role="presentation"
          onMouseDown={() => setTrainingSetupOpen(false)}
        >
          <section
            className="modal training-setup-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Fine-tune a model"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="modal-heading">
              <div>
                <p>Fine-tuning</p>
                <h2>Fine-tune a model</h2>
              </div>
              <button
                type="button"
                aria-label="Close dialog"
                onClick={() => setTrainingSetupOpen(false)}
              >
                ×
              </button>
            </div>
            <TrainingPanel
              jobs={jobs}
              baseModels={baseModels}
              setupOnly
              onQueued={() => {
                setTrainingSetupOpen(false);
                setTab("training");
              }}
              done={done}
              fail={setError}
            />
          </section>
        </div>
      )}
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
