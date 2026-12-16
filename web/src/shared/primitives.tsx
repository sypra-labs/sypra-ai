import type { ReactNode } from "react";

export function Card({
  title,
  children,
  className = "",
}: {
  title: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

export function Table({
  rows,
  cols,
}: {
  rows: Record<string, unknown>[];
  cols: string[];
}) {
  return rows.length ? (
    <div className="table">
      {rows.map((row, index) => (
        <div className="row" key={String(row.id || index)}>
          {cols.map((column) => (
            <span key={column}>
              <small>{column}</small>
              {typeof row[column] === "number" && column === "progress"
                ? `${Math.round(Number(row[column]) * 100)}%`
                : String(row[column] ?? "—")}
            </span>
          ))}
        </div>
      ))}
    </div>
  ) : (
    <p className="empty">Nothing here yet.</p>
  );
}
