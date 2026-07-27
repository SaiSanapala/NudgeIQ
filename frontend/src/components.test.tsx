import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import {
  ConfirmationDialog,
  DataTable,
  EmptyState,
  MetricCard,
  StatusBadge,
} from "./components";

describe("dashboard primitives", () => {
  it("labels status without relying on color", () => {
    render(<StatusBadge status="critical" />);
    expect(screen.getByLabelText("Status: critical")).toHaveTextContent("critical");
  });

  it("renders unavailable metric evidence truthfully", () => {
    render(<MetricCard label="Qini" value={null} hint="Synthetic only" />);
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.getByText("Synthetic only")).toBeInTheDocument();
  });

  it("renders an accessible table caption and missing cells", () => {
    render(
      <DataTable
        rows={[{ id: "one", status: null }]}
        columns={["id", "status"]}
        caption="Model records"
      />,
    );
    expect(screen.getByRole("table", { name: "Model records" })).toBeInTheDocument();
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("requires an explicit confirmation action", async () => {
    const confirm = vi.fn();
    render(
      <ConfirmationDialog
        open
        title="Acknowledge?"
        detail="This does not resolve the condition."
        confirmLabel="Acknowledge alert"
        onCancel={vi.fn()}
        onConfirm={confirm}
      />,
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Acknowledge alert" }));
    expect(confirm).toHaveBeenCalledOnce();
  });

  it("provides an explicit empty state", () => {
    render(<EmptyState />);
    expect(screen.getByText("No evidence available")).toBeInTheDocument();
  });
});
