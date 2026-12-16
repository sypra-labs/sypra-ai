import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { createPortal } from "react-dom";
import { FolderIcon, MoreIcon, PinIcon } from "../shared/icons";
import type { Chat, Collection, Project } from "../shared/types";

type MenuPosition = { top: number; left: number };
function menuPosition(button: HTMLButtonElement, width = 168): MenuPosition {
  const bounds = button.getBoundingClientRect();
  return {
    top: Math.min(window.innerHeight - 12, bounds.bottom + 5),
    left: Math.max(
      8,
      Math.min(window.innerWidth - width - 8, bounds.right - width),
    ),
  };
}

export function Group({
  title,
  count,
  action,
  onTitleClick,
  active,
  children,
}: {
  title: string;
  count?: number;
  action?: () => void;
  onTitleClick?: () => void;
  active?: boolean;
  children: ReactNode;
}) {
  return (
    <section className={`side-group ${active ? "active" : ""}`}>
      <div className="side-group-title">
        <button
          className="side-group-heading"
          type="button"
          onClick={onTitleClick}
          disabled={!onTitleClick}
        >
          {title}
          {count !== undefined && <em>{count}</em>}
        </button>
        {action && (
          <button
            type="button"
            aria-label={`Add ${title}`}
            title={`Add ${title}`}
            onClick={action}
          >
            +
          </button>
        )}
      </div>
      {children}
    </section>
  );
}

export function SidebarEntry({
  label,
  selected,
  choose,
  remove,
  plain = false,
}: {
  label: string;
  selected?: boolean;
  choose: () => void;
  remove: () => void;
  plain?: boolean;
}) {
  return (
    <div
      className={`sidebar-entry ${plain ? "plain" : ""} ${selected ? "selected" : ""}`}
    >
      <button onClick={choose}>{label}</button>
      <button
        className="sidebar-delete"
        onClick={remove}
        aria-label={`Delete ${label}`}
        title="Delete"
      >
        <MoreIcon />
      </button>
    </div>
  );
}

export function ProjectSidebarEntry({
  project,
  chats,
  projects,
  selectedChatID,
  choose,
  createChat,
  deleteProject,
  remove,
  rename,
  togglePin,
  move,
  createProjectForChat,
}: {
  project: Project;
  chats: Chat[];
  projects: Project[];
  selectedChatID?: string;
  choose: (chat: Chat) => void;
  createChat: () => void;
  deleteProject: () => void;
  remove: (chat: Chat) => void;
  rename: (chat: Chat) => void;
  togglePin: (chat: Chat) => void;
  move: (chat: Chat, projectID: string) => void;
  createProjectForChat: (chat: Chat) => void;
}) {
  return (
    <section className="project-sidebar-entry">
      <div className="project-sidebar-heading">
        <div className="project-sidebar-toggle">
          <FolderIcon />
          <span>{project.name}</span>
        </div>
        <div className="project-sidebar-actions">
          <button
            type="button"
            className="project-new-chat"
            onClick={createChat}
            aria-label={`New chat in ${project.name}`}
            title={`New chat in ${project.name}`}
          >
            +
          </button>
          <button
            type="button"
            className="project-delete"
            onClick={deleteProject}
            aria-label={`Delete project ${project.name}`}
            title={`Delete project ${project.name}`}
          >
            <MoreIcon />
          </button>
        </div>
      </div>
      <div className="project-chat-list">
        {chats.length ? (
          chats.map((chat) => (
            <ChatSidebarEntry
              key={chat.id}
              chat={chat}
              projects={projects}
              selected={selectedChatID === chat.id}
              choose={() => choose(chat)}
              remove={() => remove(chat)}
              rename={() => rename(chat)}
              togglePin={() => togglePin(chat)}
              move={(projectID) => move(chat, projectID)}
              createProject={() => createProjectForChat(chat)}
            />
          ))
        ) : (
          <p>No chats yet.</p>
        )}
      </div>
    </section>
  );
}

export function ChatSidebarEntry({
  chat,
  projects,
  selected,
  choose,
  remove,
  rename,
  togglePin,
  move,
  createProject,
}: {
  chat: Chat;
  projects: Project[];
  selected?: boolean;
  choose: () => void;
  remove: () => void;
  rename: () => void;
  togglePin: () => void;
  move: (projectID: string) => void;
  createProject: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [projectsOpen, setProjectsOpen] = useState(false);
  const [position, setPosition] = useState<MenuPosition>();
  const buttonRef = useRef<HTMLButtonElement>(null);
  const close = () => {
    setOpen(false);
    setProjectsOpen(false);
  };

  useEffect(() => {
    if (!open) return;
    const closeOutside = (event: MouseEvent) => {
      const target = event.target;
      if (
        buttonRef.current?.contains(target as Node) ||
        (target instanceof Element && target.closest("[data-sidebar-popover]"))
      )
        return;
      close();
    };
    document.addEventListener("mousedown", closeOutside);
    return () => document.removeEventListener("mousedown", closeOutside);
  }, [open]);

  const toggle = () => {
    if (!buttonRef.current) return;
    setPosition(menuPosition(buttonRef.current));
    setOpen((value) => !value);
  };

  return (
    <div
      className={`sidebar-entry chat-sidebar-entry ${selected ? "selected" : ""}`}
    >
      <button onClick={choose}>
        {chat.pinned && <PinIcon />}
        {chat.title}
      </button>
      <button
        ref={buttonRef}
        className="sidebar-more"
        onClick={toggle}
        aria-label={`Chat options for ${chat.title}`}
        aria-expanded={open}
        title="Chat options"
      >
        <MoreIcon />
      </button>
      {open &&
        position &&
        createPortal(
          <div
            className="sidebar-menu sidebar-popover chat-sidebar-menu"
            data-sidebar-popover="true"
            style={position}
          >
            <button
              onClick={() => {
                close();
                rename();
              }}
            >
              Rename
            </button>
            <button
              onClick={() => {
                close();
                togglePin();
              }}
            >
              {chat.pinned ? "Unpin" : "Pin"}
            </button>
            <div className="sidebar-submenu-trigger">
              <button
                onClick={() => setProjectsOpen((value) => !value)}
                aria-expanded={projectsOpen}
              >
                Move to project <span>›</span>
              </button>
              {projectsOpen && (
                <div className="sidebar-submenu">
                  <button
                    className={!chat.projectId ? "selected" : ""}
                    onClick={() => {
                      close();
                      move("");
                    }}
                  >
                    No project
                  </button>
                  {projects.length ? (
                    projects.map((project) => (
                      <button
                        className={
                          chat.projectId === project.id ? "selected" : ""
                        }
                        key={project.id}
                        onClick={() => {
                          close();
                          move(project.id);
                        }}
                      >
                        {project.name}
                      </button>
                    ))
                  ) : (
                    <p>No projects yet</p>
                  )}
                  <button
                    onClick={() => {
                      close();
                      createProject();
                    }}
                  >
                    + New project
                  </button>
                </div>
              )}
            </div>
            <button
              className="danger"
              onClick={() => {
                close();
                remove();
              }}
            >
              Delete
            </button>
          </div>,
          document.body,
        )}
    </div>
  );
}

export function RAGSidebarEntry({
  collection,
  selected,
  choose,
  edit,
  remove,
}: {
  collection: Collection;
  selected?: boolean;
  choose: () => void;
  edit: () => void;
  remove: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<MenuPosition>();
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const closeOutside = (event: MouseEvent) => {
      const target = event.target;
      if (
        buttonRef.current?.contains(target as Node) ||
        (target instanceof Element && target.closest("[data-sidebar-popover]"))
      )
        return;
      setOpen(false);
    };
    document.addEventListener("mousedown", closeOutside);
    return () => document.removeEventListener("mousedown", closeOutside);
  }, [open]);

  const toggle = () => {
    if (!buttonRef.current) return;
    setPosition(menuPosition(buttonRef.current, 120));
    setOpen((value) => !value);
  };

  return (
    <div
      className={`sidebar-entry plain rag-sidebar-entry ${selected ? "selected" : ""}`}
    >
      <button onClick={choose}>{collection.name}</button>
      <button
        ref={buttonRef}
        className="sidebar-more"
        onClick={toggle}
        aria-label={`RAG options for ${collection.name}`}
        aria-expanded={open}
      >
        <MoreIcon />
      </button>
      {open &&
        position &&
        createPortal(
          <div
            className="sidebar-menu sidebar-popover"
            data-sidebar-popover="true"
            style={position}
          >
            <button
              onClick={() => {
                setOpen(false);
                edit();
              }}
            >
              Edit
            </button>
            <button
              className="danger"
              onClick={() => {
                setOpen(false);
                remove();
              }}
            >
              Delete
            </button>
          </div>,
          document.body,
        )}
    </div>
  );
}
