import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowUpRight, Maximize2, Minus, Plus, RotateCcw } from "lucide-react";
import {
  interval,
  pct,
  sliceId,
  type Result,
  type Sample,
  type Slice,
} from "./api";

export const colors = [
  "#087675",
  "#d26a43",
  "#6179be",
  "#9578a9",
  "#b98727",
  "#4686ae",
  "#719b4b",
  "#b65887",
  "#4a9f94",
  "#876d50",
];

function extent(values: number[]) {
  let lo = Infinity,
    hi = -Infinity;
  for (const v of values) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  return lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}

type ScatterProps = {
  doc: Result;
  selected: Sample | null;
  choose: (s: Sample) => void;
  expand?: () => void;
  mode: "slice" | "outcome";
  active?: number;
  large?: boolean;
};

function drawScatter(
  canvas: HTMLCanvasElement,
  doc: Result,
  mode: ScatterProps["mode"],
  zoom: number,
  active: number | undefined,
  selected: Sample | null,
  large: boolean,
) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d")!;
  ctx.scale(ratio, ratio);
  const style = getComputedStyle(canvas);
  const ink = (s: string) => style.getPropertyValue(s).trim();
  const [minX, maxX] = extent(doc.samples.map((s) => s.x));
  const [minY, maxY] = extent(doc.samples.map((s) => s.y));
  const left = 42,
    right = w - 12,
    top = 10,
    bottom = h - 30;
  const cx = (right + left) / 2,
    cy = (bottom + top) / 2;
  const scaleX = ((right - left) / (maxX - minX)) * 0.9 * zoom,
    scaleY = ((bottom - top) / (maxY - minY)) * 0.88 * zoom;
  const focusX = selected && zoom > 1 ? selected.x : (maxX + minX) / 2;
  const focusY = selected && zoom > 1 ? selected.y : (maxY + minY) / 2;
  const ticks = w < 400 ? 4 : 6;
  ctx.lineWidth = 1;
  ctx.strokeStyle = ink("--grid");
  ctx.fillStyle = ink("--muted");
  ctx.font = '10px "IBM Plex Mono",monospace';
  ctx.textAlign = "center";
  for (let i = 0; i <= ticks; i++) {
    const x = left + ((right - left) * i) / ticks;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillText((focusX + (x - cx) / scaleX).toFixed(2), x, bottom + 18);
  }
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const y = top + ((bottom - top) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillText((focusY - (y - cy) / scaleY).toFixed(2), left - 7, y + 3);
  }
  const points = doc.samples
    .map((s) => ({
      s,
      x: cx + (s.x - focusX) * scaleX,
      y: cy - (s.y - focusY) * scaleY,
    }))
    .filter((p) => p.x >= left && p.x <= right && p.y >= top && p.y <= bottom);
  const radius =
    (large ? 3.4 : 2.8) *
    Math.max(0.36, Math.min(1, Math.sqrt(1300 / doc.samples.length)));
  for (const correct of [true, false]) {
    for (const { s, x, y } of points) {
      if (s.correct !== correct) continue;
      ctx.globalAlpha =
        active != null && active !== s.group ? 0.085 : correct ? 0.72 : 0.96;
      ctx.beginPath();
      ctx.arc(x, y, radius * (correct ? 1 : 1.18), 0, 2 * Math.PI);
      ctx.fillStyle =
        mode === "slice"
          ? colors[s.group % colors.length]
          : ink(correct ? "--dot" : "--hot");
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
  const chosen = points.find((p) => p.s.id === selected?.id);
  if (chosen) {
    ctx.beginPath();
    ctx.arc(chosen.x, chosen.y, 7, 0, 2 * Math.PI);
    ctx.strokeStyle = ink("--fg");
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }
  return points;
}

export function Scatter({
  doc,
  mode,
  selected,
  choose,
  expand,
  large = false,
  active,
}: ScatterProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const points = useRef<ReturnType<typeof drawScatter>>([]);
  const [zoom, setZoom] = useState(1);
  const [hover, setHover] = useState<{
    s: Sample;
    x: number;
    y: number;
  } | null>(null);
  useEffect(() => {
    const node = canvas.current!;
    const render = () => {
      points.current = drawScatter(
        node,
        doc,
        mode,
        zoom,
        active,
        selected,
        large,
      );
    };
    render();
    const observer = new ResizeObserver(render);
    const theme = new MutationObserver(render);
    observer.observe(node);
    theme.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
    document.fonts?.ready.then(() => {
      if (node.isConnected) render();
    });
    return () => {
      observer.disconnect();
      theme.disconnect();
    };
  }, [doc, mode, zoom, active, selected, large]);
  function closest(e: React.MouseEvent<HTMLCanvasElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - box.left,
      y = e.clientY - box.top;
    let best = large ? 225 : 140;
    let candidate = null;
    for (const p of points.current) {
      const dist = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (dist < best && (active == null || active === p.s.group)) {
        best = dist;
        candidate = p;
      }
    }
    return candidate;
  }
  return (
    <div className={"scatter " + (large ? "large" : "")}>
      <div className="canvas-wrap">
        <canvas
          ref={canvas}
          role="img"
          aria-label={
            "Principal components 1 and 2, " +
            doc.counts.confirmation +
            " rows. " +
            doc.counts.errors +
            " prediction errors. Select a sample in the list for details."
          }
          onMouseMove={(e) => setHover(closest(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const point = closest(e);
            if (point) choose(point.s);
          }}
        />
        {hover && (
          <div
            className="tooltip"
            style={{
              left: Math.max(
                2,
                Math.min(
                  hover.x + 12,
                  (canvas.current?.clientWidth ?? 320) - 184,
                ),
              ),
              top: Math.max(0, hover.y - 64),
            }}
          >
            <b>{hover.s.id}</b>
            <span>
              {sliceId(hover.s.group)} · {hover.s.correct ? "Correct" : "Error"}{" "}
              · {pct(hover.s.confidence)}
            </span>
          </div>
        )}
        {large && (
          <div className="zoom row">
            <button
              onClick={() => setZoom(Math.max(1, zoom / 1.5))}
              disabled={zoom <= 1}
              aria-label="Zoom out"
            >
              <Minus size={14} />
            </button>
            <button aria-label="Reset zoom" onClick={() => setZoom(1)}>
              <RotateCcw size={14} />
            </button>
            <button
              onClick={() => setZoom(Math.min(8, zoom * 1.5))}
              disabled={zoom >= 8}
              aria-label="Zoom in on selection"
            >
              <Plus size={14} />
            </button>
          </div>
        )}
      </div>
      <div className="row between legend-row">
        {mode === "outcome" ? (
          <div className="row legends">
            <span>
              <i className="dot" />
              Correct
            </span>
            <span>
              <i className="dot red" />
              Error
            </span>
          </div>
        ) : (
          <div className="row legends">
            {doc.slices.slice(0, 10).map((s) => (
              <span key={s.group}>
                <i
                  className="dot"
                  style={{ background: colors[s.group % colors.length] }}
                />
                {sliceId(s.group)}
              </span>
            ))}
            {doc.slices.length > 10 && <span>Colors repeat</span>}
          </div>
        )}
        {expand && (
          <button className="text-button" onClick={expand}>
            Explore <Maximize2 size={13} />
          </button>
        )}
      </div>
    </div>
  );
}

export function Intervals({
  doc,
  open,
  highlight,
}: {
  doc: Result;
  open: (s: Slice) => void;
  highlight: (g: number | undefined) => void;
}) {
  const ordered = useMemo(
    () =>
      [...doc.slices]
        .sort((a, b) => (b.error_rate ?? -1) - (a.error_rate ?? -1))
        .slice(0, 8),
    [doc],
  );
  const rate = 1 - doc.metrics.accuracy;
  const ceiling = Math.max(
    0.1,
    Math.ceil(Math.max(rate, ...ordered.map((s) => s.ci?.[1] ?? 0)) * 10) / 10,
  );
  return (
    <div className="forest">
      <div className="forest-plot">
        {ordered.map((s) => (
          <button
            className={"whisker " + s.status}
            key={s.group}
            onClick={() => open(s)}
            title={s.description + " · 95% CI " + interval(s.ci)}
            onMouseEnter={() => highlight(s.group)}
            onMouseLeave={() => highlight(undefined)}
            onFocus={() => highlight(s.group)}
            onBlur={() => highlight(undefined)}
          >
            <code>{sliceId(s.group)}</code>
            <span className="track">
              <span className="base" style={{ left: pct(rate / ceiling) }} />
              {s.error_rate != null && s.ci && (
                <>
                  <span
                    className="range"
                    style={{
                      left: pct(s.ci[0] / ceiling),
                      width: pct((s.ci[1] - s.ci[0]) / ceiling),
                    }}
                  />
                  <span
                    className="point"
                    style={{ left: pct(s.error_rate / ceiling) }}
                  />
                </>
              )}
            </span>
            <b>{pct(s.error_rate)}</b>
          </button>
        ))}
        <div className="scale">
          <div>
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <span key={t} style={{ left: pct(t) }}>
                {pct(t * ceiling, Number.isInteger(t * ceiling * 100) ? 0 : 1)}
              </span>
            ))}
          </div>
        </div>
      </div>
      <div className="row between legend-row">
        <span className="row">
          <i className="baseline-icon" />
          Overall error {pct(rate)}
        </span>
        <span>95% Wilson CI</span>
      </div>
    </div>
  );
}

export function CalibrationCharts({ doc }: { doc: Result }) {
  const { reliability_after: after, reliability_before: before } =
    doc.calibration;
  const maxN = Math.max(...before.concat(after).map((b) => b.n));
  const [active, setActive] = useState<number | null>(null);
  const bins = before.length;
  return (
    <>
      <div className="split equal">
        {["Reliability", "Confidence distribution"].map((title, chart) => (
          <section className="panel" key={title}>
            <h2>{title}</h2>
            <p className="muted">
              {chart
                ? "Confirmation rows per confidence bin"
                : "Mean accuracy against mean confidence"}
            </p>
            <svg
              role="img"
              className="calplot"
              aria-label={title + ". Values in table below."}
              viewBox="0 0 440 294"
            >
              {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                <g key={v}>
                  <path
                    d={"M46 " + (252 - v * 226) + "H420"}
                    stroke="var(--grid)"
                  />
                  <text x="38" y={256 - v * 226} textAnchor="end">
                    {chart ? Math.round(v * maxN) : pct(v, 0)}
                  </text>
                  <text x={46 + v * 374} y="271" textAnchor="middle">
                    {pct(v, 0)}
                  </text>
                </g>
              ))}
              <text x="232" y="292" textAnchor="middle">
                Confidence
              </text>
              {!chart && (
                <path
                  d="M46 252L420 26"
                  stroke="var(--muted)"
                  strokeDasharray="5 5"
                />
              )}
              {[before, after].map((set, i) => {
                const color = i ? "var(--accent)" : "var(--hot)";
                const coords = set
                  .filter((b) => b.n)
                  .map((b) =>
                    [46 + b.confidence! * 374, 252 - b.accuracy! * 226].join(
                      ",",
                    ),
                  )
                  .join(" ");
                return (
                  <g key={i}>
                    {!chart && (
                      <polyline
                        points={coords}
                        stroke={color}
                        strokeWidth="2"
                        fill="none"
                      />
                    )}
                    {set.map((b, j) =>
                      b.n ? (
                        chart ? (
                          <rect
                            key={j}
                            x={46 + (374 * j) / bins + 4 + i * 15}
                            width="13"
                            y={252 - (226 * b.n) / maxN}
                            height={(226 * b.n) / maxN}
                            rx="2"
                            fill={color}
                            opacity={active == null || active === j ? 1 : 0.3}
                          />
                        ) : (
                          <circle
                            key={j}
                            cx={46 + b.confidence! * 374}
                            cy={252 - b.accuracy! * 226}
                            r={active === j ? 6 : 4}
                            fill={color}
                            stroke="var(--paper)"
                            strokeWidth={1.2}
                          />
                        )
                      ) : null,
                    )}
                  </g>
                );
              })}
              {before.map((b, i) => (
                <rect
                  key={i}
                  fill="transparent"
                  x={46 + (374 * i) / bins}
                  width={374 / bins}
                  y="15"
                  height="240"
                  onMouseEnter={() => setActive(i)}
                  onMouseLeave={() => setActive(null)}
                >
                  <title>
                    {pct(b.low, 0)}–{pct(b.high, 0)} · {b.n} before ·{" "}
                    {after[i].n} after
                  </title>
                </rect>
              ))}
            </svg>
            <div className="row legends">
              <span>
                <i className="dot red" />
                Before
              </span>
              <span>
                <i className="dot" />
                After
              </span>
            </div>
          </section>
        ))}
      </div>
      <section className="panel flush">
        <div className="panel-heading">
          <h2>Reliability bins</h2>
          <ArrowUpRight size={16} aria-hidden="true" />
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Confidence</th>
                <th>Before n</th>
                <th>Before mean</th>
                <th>Before accuracy</th>
                <th>After n</th>
                <th>After mean</th>
                <th>After accuracy</th>
              </tr>
            </thead>
            <tbody>
              {before.map((b, i) => (
                <tr
                  key={i}
                  className={active === i ? "emphasized" : ""}
                  onMouseEnter={() => setActive(i)}
                  onMouseLeave={() => setActive(null)}
                >
                  <td>
                    {pct(b.low, 0)}–{pct(b.high, 0)}
                  </td>
                  <td>{b.n}</td>
                  <td>{pct(b.confidence)}</td>
                  <td>{pct(b.accuracy)}</td>
                  <td>{after[i].n}</td>
                  <td>{pct(after[i].confidence)}</td>
                  <td>{pct(after[i].accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
