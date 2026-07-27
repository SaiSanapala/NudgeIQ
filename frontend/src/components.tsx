import { KeyboardEvent, ReactNode, useEffect, useRef } from "react";
import { Link, NavLink } from "react-router-dom";
import type { Status } from "./types";

export function StatusBadge({
  status,
  children,
}: {
  status: Status | string;
  children?: ReactNode;
}) {
  const normalized = status.toLowerCase().replaceAll(" ", "_");
  return (
    <span className={`badge badge--${normalized}`} aria-label={`Status: ${status}`}>
      <span aria-hidden="true" className="badge__dot" />
      {children ?? status.replaceAll("_", " ")}
    </span>
  );
}

export function EvidenceBadge({ label }: { label: string }) {
  return <span className="evidence-badge">{label.replaceAll("_", " ")}</span>;
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: string;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {actions && <div className="page-header__actions">{actions}</div>}
    </header>
  );
}

export function MetricCard({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
}) {
  return (
    <article className="metric-card">
      <p>{label}</p>
      <strong>{value ?? "Unavailable"}</strong>
      {hint && <small>{hint}</small>}
    </article>
  );
}

export function LoadingState() {
  return (
    <div className="state-panel" role="status">
      <span className="spinner" aria-hidden="true" />
      Loading verified data…
    </div>
  );
}

export function EmptyState({
  title = "No evidence available",
  detail = "Run the seeded demo workflow or adjust this page’s filters.",
}: {
  title?: string;
  detail?: string;
}) {
  return (
    <div className="state-panel">
      <strong>{title}</strong>
      <span>{detail}</span>
    </div>
  );
}

export function ErrorState({ error, retry }: { error: Error; retry?: () => void }) {
  return (
    <div className="state-panel state-panel--error" role="alert">
      <strong>Data source unavailable</strong>
      <span>{error.message}</span>
      {retry && (
        <button className="button button--secondary" onClick={retry}>
          Retry safe read
        </button>
      )}
    </div>
  );
}

export function JsonViewer({ value }: { value: unknown }) {
  return (
    <details className="json-viewer">
      <summary>Technical JSON</summary>
      <pre>{JSON.stringify(value, null, 2)}</pre>
    </details>
  );
}

export function DataTable({
  rows,
  columns,
  caption,
  rowHref,
}: {
  rows: Record<string, unknown>[];
  columns: string[];
  caption: string;
  rowHref?: (row: Record<string, unknown>) => string;
}) {
  if (!rows.length) return <EmptyState />;
  return (
    <div className="table-wrap">
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column} scope="col">
                {column.replaceAll("_", " ")}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={String(row.id ?? row[columns[0]] ?? index)}>
              {columns.map((column, columnIndex) => (
                <td key={column}>
                  {columnIndex === 0 && rowHref ? (
                    <Link to={rowHref(row)}>{formatCell(row[column])}</Link>
                  ) : (
                    formatCell(row[column])
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function formatCell(value: unknown): ReactNode {
  if (value === null || value === undefined || value === "") return <span className="muted">—</span>;
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "object") return <code>{JSON.stringify(value)}</code>;
  return String(value);
}

export function MiniBars({
  values,
  label,
}: {
  values: { label: string; value: number }[];
  label: string;
}) {
  const maximum = Math.max(...values.map((item) => item.value), 1);
  return (
    <figure className="mini-bars" aria-label={label}>
      {values.map((item) => (
        <div className="mini-bars__row" key={item.label}>
          <span>{item.label}</span>
          <div>
            <i style={{ width: `${Math.max((item.value / maximum) * 100, 2)}%` }} />
          </div>
          <strong>{item.value.toLocaleString()}</strong>
        </div>
      ))}
      <figcaption>{label}. Values are printed beside each bar.</figcaption>
    </figure>
  );
}

export function ConfirmationDialog({
  open,
  title,
  detail,
  confirmLabel,
  busy,
  confirmDisabled,
  children,
  onCancel,
  onConfirm,
}: {
  open: boolean;
  title: string;
  detail: string;
  confirmLabel: string;
  busy?: boolean;
  confirmDisabled?: boolean;
  children?: ReactNode;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const cancelRef = useRef<HTMLButtonElement>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (open) {
      restoreFocusRef.current = document.activeElement as HTMLElement | null;
      cancelRef.current?.focus();
    } else {
      restoreFocusRef.current?.focus();
    }
  }, [open]);
  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      onCancel();
      return;
    }
    if (event.key !== "Tab") return;
    if (event.shiftKey && document.activeElement === cancelRef.current) {
      event.preventDefault();
      confirmRef.current?.focus();
    } else if (!event.shiftKey && document.activeElement === confirmRef.current) {
      event.preventDefault();
      cancelRef.current?.focus();
    }
  }
  if (!open) return null;
  return (
    <div className="dialog-backdrop" role="presentation" onMouseDown={onCancel}>
      <section
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="confirm-title"
        onKeyDown={handleKeyDown}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <p className="eyebrow">Confirmation required</p>
        <h2 id="confirm-title">{title}</h2>
        <p>{detail}</p>
        {children}
        <div className="dialog__actions">
          <button ref={cancelRef} className="button button--secondary" onClick={onCancel}>
            Cancel
          </button>
          <button
            ref={confirmRef}
            className="button button--danger"
            disabled={busy || confirmDisabled}
            onClick={onConfirm}
          >
            {busy ? "Applying…" : confirmLabel}
          </button>
        </div>
      </section>
    </div>
  );
}

export const NAV_GROUPS = [
  {
    label: "Decisioning",
    links: [
      ["/", "Overview"],
      ["/recommendations", "Recommendations"],
      ["/experiments", "Experiments"],
      ["/promotions", "Promotions"],
    ],
  },
  {
    label: "Evidence",
    links: [
      ["/models", "Models"],
      ["/monitoring", "Monitoring"],
      ["/alerts", "Alerts"],
    ],
  },
  {
    label: "Operations",
    links: [
      ["/shadow", "Shadow"],
      ["/replays", "Replay"],
      ["/pipelines", "Pipelines"],
      ["/system", "System"],
    ],
  },
  {
    label: "Project",
    links: [
      ["/architecture", "Architecture"],
      ["/about", "About"],
    ],
  },
] as const;

export function Sidebar({ close }: { close?: () => void }) {
  return (
    <aside className="sidebar" aria-label="Primary navigation">
      <NavLink to="/" className="brand" onClick={close}>
        <span className="brand__mark" aria-hidden="true">
          N
        </span>
        <span>
          <strong>NudgeIQ</strong>
          <small>Decision intelligence</small>
        </span>
      </NavLink>
      <nav>
        {NAV_GROUPS.map((group) => (
          <div className="nav-group" key={group.label}>
            <p>{group.label}</p>
            {group.links.map(([path, label]) => (
              <NavLink
                key={path}
                to={path}
                end={path === "/"}
                onClick={close}
                className={({ isActive }) => (isActive ? "active" : "")}
              >
                {label}
              </NavLink>
            ))}
          </div>
        ))}
      </nav>
      <div className="sidebar__foot">
        <EvidenceBadge label="local demo" />
        <span>v1.0.0-rc1</span>
      </div>
    </aside>
  );
}
