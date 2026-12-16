import type { ContentPart } from "../../shared/types";

export function RichText({ value }: { value: string }) {
  const blocks = value.split(/(```[\s\S]*?```)/g).filter(Boolean);
  return (
    <div className="rich-text">
      {blocks.map((block, index) => {
        const code = /^```([^\n]*)\n?([\s\S]*?)```$/.exec(block);
        if (code)
          return (
            <pre className="code-block" key={index}>
              <code data-language={code[1] || "text"}>{code[2]}</code>
            </pre>
          );
        const lines = block.split("\n");
        const table = lines.filter((line) => line.trim().startsWith("|"));
        if (table.length >= 2) {
          const cells = (line: string) =>
            line
              .split("|")
              .slice(1, -1)
              .map((cell) => cell.trim());
          const rows = table.filter((_, row) => row !== 1).map(cells);
          return (
            <div className="markdown-table-wrap" key={index}>
              <table className="markdown-table">
                <thead>
                  <tr>
                    {(rows[0] || []).map((cell, cellIndex) => (
                      <th key={cellIndex}>{cell}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(1).map((row, rowIndex) => (
                    <tr key={rowIndex}>
                      {row.map((cell, cellIndex) => (
                        <td key={cellIndex}>{cell}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        return (
          <>
            {lines
              .filter((line) => line.trim())
              .map((line, lineIndex) => {
                if (line.startsWith("### "))
                  return <h4 key={`${index}-${lineIndex}`}>{line.slice(4)}</h4>;
                if (line.startsWith("## "))
                  return <h3 key={`${index}-${lineIndex}`}>{line.slice(3)}</h3>;
                if (line.startsWith("# "))
                  return <h2 key={`${index}-${lineIndex}`}>{line.slice(2)}</h2>;
                if (/^[-*] /.test(line))
                  return <li key={`${index}-${lineIndex}`}>{line.slice(2)}</li>;
                return <p key={`${index}-${lineIndex}`}>{line}</p>;
              })}
          </>
        );
      })}
    </div>
  );
}

export function DiagramPreview({ source }: { source: string }) {
  const edges = source
    .split("\n")
    .map((line) => /([^\-\s][^\-]*?)\s*--+>\s*([^\-\s][^\-]*)/.exec(line))
    .filter((edge): edge is RegExpExecArray => Boolean(edge))
    .map((edge) => [edge[1].trim(), edge[2].trim()] as const);
  const nodes = Array.from(new Set(edges.flatMap((edge) => edge)));
  if (!nodes.length) return null;
  const width = Math.max(360, nodes.length * 150);
  return (
    <svg
      className="diagram-preview"
      viewBox={`0 0 ${width} 120`}
      role="img"
      aria-label="Rendered flow diagram"
    >
      <defs>
        <marker
          id="diagram-arrow"
          markerWidth="8"
          markerHeight="8"
          refX="7"
          refY="3"
          orient="auto"
        >
          <path d="M0,0 L0,6 L8,3 z" fill="#9cc6ff" />
        </marker>
      </defs>
      {nodes.map((node, index) => {
        const x = 12 + index * ((width - 132) / Math.max(1, nodes.length - 1));
        return (
          <g key={node}>
            <rect
              x={x}
              y="38"
              width="120"
              height="42"
              rx="9"
              fill="#1e3a5f"
              stroke="#72a9e5"
            />
            <text
              x={x + 60}
              y="64"
              textAnchor="middle"
              fill="#eaf4ff"
              fontSize="12"
            >
              {node}
            </text>
            {index < nodes.length - 1 && (
              <line
                x1={x + 120}
                y1="59"
                x2={x + (width - 132) / Math.max(1, nodes.length - 1)}
                y2="59"
                stroke="#9cc6ff"
                strokeWidth="2"
                markerEnd="url(#diagram-arrow)"
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function MediaPart({ part }: { part: ContentPart }) {
  const source = part.url || part.data || "";
  if (part.type === "image_url" || part.type === "image")
    return (
      <figure className="media-part">
        <img src={source} alt={part.name || "Generated image"} />
        <figcaption>{part.name || "Image"}</figcaption>
      </figure>
    );
  if (part.type === "input_audio" || part.type === "audio")
    return (
      <div className="media-part">
        <strong>{part.name || "Audio"}</strong>
        <audio controls src={source} />
      </div>
    );
  if (part.type === "video_url" || part.type === "video")
    return (
      <figure className="media-part">
        <video controls src={source} />
        <figcaption>{part.name || "Video"}</figcaption>
      </figure>
    );
  if (part.type === "diagram")
    return (
      <details className="diagram-part" open>
        <summary>{part.name || "Diagram"}</summary>
        <DiagramPreview source={part.text || ""} />
        <pre>{part.text}</pre>
      </details>
    );
  if (part.type === "markdown") return <RichText value={part.text || ""} />;
  if (part.type === "artifact" || part.type === "file")
    return (
      <a className="artifact-part" href={source} download={part.name || true}>
        {part.name || "Download artifact"}{" "}
        <small>{part.mimeType || part.type}</small>
      </a>
    );
  return null;
}
