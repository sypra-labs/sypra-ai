import type { ContentPart } from "./types";

export const API = "http://localhost:8080/api/v1/";
export const API_ORIGIN = new URL(API).origin;
export const list = <T>(value: T[] | null) =>
  Array.isArray(value) ? value : [];

function uiLog(
  level: "info" | "error",
  event: string,
  details: Record<string, unknown>,
) {
  const entry = { event, at: new Date().toISOString(), ...details };
  console[level](`[Sypra UI] ${event}`, entry);
  if (level === "error") {
    void fetch(API + "client-logs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ level, ...entry }),
      keepalive: true,
    }).catch(() => undefined);
  }
}

export async function api<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const isForm = options.body instanceof FormData;
  const method = options.method || "GET";
  const url = API + path;
  const started = performance.now();
  uiLog("info", "API request started", { method, url });
  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers: isForm
        ? options.headers
        : { "Content-Type": "application/json", ...options.headers },
    });
  } catch (error) {
    uiLog("error", "API network failure", {
      method,
      url,
      durationMs: Math.round(performance.now() - started),
      error: error instanceof Error ? error.message : String(error),
    });
    throw error;
  }
  const raw = await response.text();
  let body: unknown = raw;
  try {
    body = raw ? JSON.parse(raw) : null;
  } catch {
    /* Preserve a non-JSON server error. */
  }
  if (!response.ok) {
    const message =
      typeof body === "object" &&
      body &&
      "error" in body &&
      typeof body.error === "string"
        ? body.error
        : raw || `Request failed (${response.status})`;
    uiLog("error", "API request failed", {
      method,
      url,
      status: response.status,
      statusText: response.statusText,
      durationMs: Math.round(performance.now() - started),
      error: message,
    });
    throw new Error(message);
  }
  uiLog("info", "API request completed", {
    method,
    url,
    status: response.status,
    durationMs: Math.round(performance.now() - started),
  });
  return body as T;
}

export async function attachmentParts(files: File[]): Promise<ContentPart[]> {
  return Promise.all(
    files.map(
      (file) =>
        new Promise<ContentPart>((resolve, reject) => {
          const reader = new FileReader();
          reader.onerror = () =>
            reject(reader.error || new Error(`Unable to read ${file.name}`));
          reader.onload = () => {
            const data = String(reader.result || "");
            if (file.type.startsWith("image/"))
              resolve({
                type: "image_url",
                data,
                name: file.name,
                mimeType: file.type,
              });
            else if (file.type.startsWith("audio/"))
              resolve({
                type: "input_audio",
                data,
                name: file.name,
                mimeType: file.type,
              });
            else if (file.type.startsWith("video/"))
              resolve({
                type: "video_url",
                data,
                name: file.name,
                mimeType: file.type,
              });
            else
              resolve({
                type: "file",
                data,
                name: file.name,
                mimeType: file.type,
              });
          };
          reader.readAsDataURL(file);
        }),
    ),
  );
}
