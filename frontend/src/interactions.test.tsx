import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Acquisition, CompareRuns } from "./actions";
import { SliceTable, type Navigation } from "./diagnosis";
import { InputPreview } from "./ui";
import {
  api,
  diff,
  interval,
  type Result,
  type Run,
  type Observation,
} from "./api";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("result controls", () => {
  it("preserves missing rates when formatting evidence", () => {
    expect(interval(null)).toBe("—");
    expect(interval([0, 0.23])).toBe("0.0%–23.0%");
    expect(diff(-0.104)).toBe("-10.4 pp");
  });
  it("orders, filters and opens the underlying slice", async () => {
    const user = userEvent.setup();
    const openSlice = vi.fn();
    const slices = [
      {
        group: 0,
        n: 35,
        error_rate: 0.3,
        status: "unconfirmed",
        description: "Indoor",
        ci: [0.2, 0.5],
        vs_overall: 0.1,
        adjusted_p: 0.13,
      },
      {
        group: 1,
        n: 50,
        error_rate: 0.6,
        status: "confirmed",
        description: "Night",
        ci: [0.45, 0.74],
        vs_overall: 0.3,
        adjusted_p: 0.001,
      },
    ];
    const nav = { doc: { slices }, openSlice } as unknown as Navigation;
    render(<SliceTable nav={nav} />);
    expect(screen.getAllByRole("row")[1]).toHaveTextContent("Night");
    await user.click(
      screen.getByRole("button", { name: "Sort by Error rate" }),
    );
    expect(screen.getAllByRole("row")[1]).toHaveTextContent("Indoor");
    await user.selectOptions(
      screen.getByLabelText("Validation status"),
      "confirmed",
    );
    expect(screen.queryByText("Indoor")).not.toBeInTheDocument();
    await user.click(screen.getByText("Night"));
    expect(openSlice).toHaveBeenCalledWith(slices[1]);
    await user.selectOptions(
      screen.getByLabelText("Validation status"),
      "insufficient",
    );
    await user.click(screen.getByRole("button", { name: "Clear filter" }));
    expect(screen.getAllByRole("row")).toHaveLength(3);
  });
  it("blocks remote image URLs and renders text literally", () => {
    const row = {
      id: "a",
      group: 0,
      prediction: 1,
      confidence: 0.9,
      membership: 0.75,
      entropy: 0.32,
      metadata: {
        image: "https://remote.example/test.png",
        input: "<img onerror=alert(0)>",
      },
    } as Observation;
    render(<InputPreview row={row} />);
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.getByText(row.metadata.input as string)).toBeInTheDocument();
  });
  it("shows missing pool without a ranking button", () => {
    render(
      <Acquisition
        doc={{ slices: [], queue: [] } as unknown as Result}
        run={{ pool_size: 0 } as Run}
        update={vi.fn()}
      />,
    );
    expect(screen.getByText("No unlabeled pool")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Generate queue" }),
    ).not.toBeInTheDocument();
  });
  it("explains an API rejection", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(JSON.stringify({ detail: "No such run" }), {
            status: 404,
          }),
      ),
    );
    await expect(api("/api/runs/unknown")).rejects.toThrow("No such run");
  });
  it("shows the worst supported reference slice and its paired change", async () => {
    const metrics = {
      accuracy: 0.8,
      ece: 0.02,
      nll: 0.24,
      brier: 0.37,
      audit_seconds: 1.3,
      process_peak_mib: null,
    };
    const response = {
      reference: "First",
      current: "Next",
      n: 100,
      groups: [],
      before: { ...metrics, worst_supported_slice: 0.28 },
      after: { ...metrics, worst_supported_slice: 0.41 },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify(response))),
    );
    const doc = {
      project: "birds",
      run_id: "a",
      model_name: "First",
    } as Result;
    const runs = [
      {
        project: "birds",
        run_id: "b",
        stage: "validated",
        settings: { model_name: "Next" },
      } as Run,
    ];
    render(<CompareRuns doc={doc} runs={runs} />);
    const row = await screen.findByRole("row", {
      name: /worst supported reference slice/i,
    });
    expect(row).toHaveTextContent("28.00%");
    expect(row).toHaveTextContent("41.00%");
    expect(row).toHaveTextContent("+13.0 pp");
  });
});
