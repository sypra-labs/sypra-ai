import { useState } from "react";
import { CopyIcon, DownloadIcon } from "../../shared/icons";
import type { ContentPart, Message } from "../../shared/types";

type Feedback = {
  done: (message: string) => void;
  fail: (message: string) => void;
};

export function PromptCopyAction({
  value,
  done,
  fail,
}: { value: string } & Feedback) {
  if (!value.trim()) return null;
  return (
    <div className="response-actions prompt-copy-action">
      <button
        type="button"
        className="response-icon"
        title="Copy prompt"
        aria-label="Copy prompt"
        onClick={() =>
          void navigator.clipboard
            .writeText(value)
            .then(() => done("Prompt copied."))
            .catch(() => fail("Unable to copy the prompt."))
        }
      >
        <CopyIcon />
      </button>
    </div>
  );
}

export function MessageTimestamp({ value }: { value?: string }) {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  const pad = (number: number) => String(number).padStart(2, "0");
  return (
    <time className="message-timestamp" dateTime={date.toISOString()}>
      {pad(date.getMonth() + 1)}-{pad(date.getDate())}-{date.getFullYear()},{" "}
      {pad(date.getHours())}:{pad(date.getMinutes())}
    </time>
  );
}
export function WorkedFor({ latencyMs }: { latencyMs?: number }) {
  if (!latencyMs || latencyMs < 1) return null;
  return (
    <small className="worked-for">
      Worked for {Math.max(1, Math.ceil(latencyMs / 1000))}s
    </small>
  );
}

export function ResponseActions({
  message,
  done,
  fail,
}: { message: Message } & Feedback) {
  const [open, setOpen] = useState(false);
  const text = message.content.trim();
  const downloadableParts = (message.parts || []).filter((part) =>
    [
      "image_url",
      "image",
      "input_audio",
      "audio",
      "video_url",
      "video",
      "file",
      "artifact",
    ].includes(part.type),
  );
  const copyValue =
    text ||
    downloadableParts
      .map((part) => `${part.type}: ${part.name || part.url || "attachment"}`)
      .join("\n");
  const download = (value: string | Blob, name: string, type?: string) => {
    const blob =
      value instanceof Blob
        ? value
        : new Blob([value], { type: type || "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    URL.revokeObjectURL(url);
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(copyValue);
      done("Response copied.");
    } catch (error) {
      fail(
        error instanceof Error ? error.message : "Unable to copy the response.",
      );
    }
  };
  const downloadPart = async (part: ContentPart, index: number) => {
    const source = part.url || part.data;
    if (!source) {
      fail("This attachment has no downloadable data.");
      return;
    }
    try {
      const response = await fetch(source);
      if (!response.ok)
        throw new Error(`Attachment download failed (${response.status}).`);
      const type =
        part.mimeType ||
        response.headers.get("content-type") ||
        "application/octet-stream";
      const extension = type.split("/")[1]?.split(";")[0] || "bin";
      const name = part.name || `sypra-attachment-${index + 1}.${extension}`;
      download(await response.blob(), name, type);
      setOpen(false);
      done(`${name} downloaded.`);
    } catch (error) {
      fail(
        error instanceof Error
          ? error.message
          : "Unable to download the attachment.",
      );
    }
  };
  if (!copyValue && downloadableParts.length === 0) return null;
  return (
    <div className="response-actions">
      <button
        type="button"
        className="response-icon"
        title="Copy response"
        aria-label="Copy response"
        onClick={() => void copy()}
      >
        <CopyIcon />
      </button>
      <div className="response-download">
        <button
          type="button"
          className="response-icon"
          title="Download response"
          aria-label="Download response"
          aria-expanded={open}
          onClick={() => setOpen((value) => !value)}
        >
          <DownloadIcon />
        </button>
        {open && (
          <div className="response-download-menu">
            {text && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    download(text, `sypra-response-${Date.now()}.txt`);
                    setOpen(false);
                  }}
                >
                  Plain text (.txt)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    download(
                      `# Sypra response\n\n${text}\n`,
                      `sypra-response-${Date.now()}.md`,
                      "text/markdown;charset=utf-8",
                    );
                    setOpen(false);
                  }}
                >
                  Markdown (.md)
                </button>
              </>
            )}
            {downloadableParts.map((part, index) => (
              <button
                type="button"
                key={`${part.type}-${part.name || index}`}
                onClick={() => void downloadPart(part, index)}
              >
                Download {part.name || part.type}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
