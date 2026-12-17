// forest plots drawn as plain svg: one row per test, a point estimate with its 95%
// interval, grouped under headings. a filled dot passed its adjusted threshold, an open
// one did not, grey is exploratory and a dashed line marks a scanner confound
import { formatNumber, formatP } from "./geometry.mjs";

const NS = "http://www.w3.org/2000/svg";
const ROW = 26;
const GROUP = 30;
const AXIS = 34;
const VALUE_W = 236;

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// round, readable tick positions covering [lo, hi]
function ticks(lo, hi, count = 5) {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) ?? 10 * mag;
  const out = [];
  // each tick from its index, not by adding up steps, and zero as exactly zero, so no 3e-18
  const first = Math.ceil(lo / step);
  for (let i = first; i * step <= hi + step * 1e-6; i += 1) out.push(i === 0 ? 0 : Number((i * step).toPrecision(6)));
  return out;
}

export function domainOf(rows, fixed) {
  if (fixed) return fixed;
  let lo = 0;
  let hi = 0;
  for (const r of rows) {
    for (const v of [r.est, r.lo, r.hi]) {
      if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }
  }
  const pad = (hi - lo || 1) * 0.06;
  return [lo - pad, hi + pad];
}

// groups: [{ title, rows: [{ label, est, lo, hi, pass, exploratory, confounded, skipped, value, padj, detail }] }]
export function forestPlot(container, groups, { domain, xLabel, tip }) {
  const width = Math.max(container.clientWidth, 320);
  const narrow = width < 620;
  const labelW = Math.min(Math.max(width * 0.3, 120), 250);
  const valueW = narrow ? 0 : VALUE_W;
  const plotX = labelW + 12;
  const plotW = Math.max(width - plotX - valueW - 16, 120);
  const all = groups.flatMap((g) => g.rows);
  const [lo, hi] = domainOf(all, domain);
  const x = (v) => plotX + ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * plotW;

  const height = groups.reduce((h, g) => h + (g.title ? GROUP : 0) + g.rows.length * ROW, 0) + AXIS + 6;
  const root = svg("svg", { class: "forest", width, height, viewBox: `0 0 ${width} ${height}`, role: "img" });
  root.setAttribute("aria-label", `${xLabel}: ${all.length} tests, ${all.filter((r) => r.pass).length} pass the adjusted threshold`);

  const top = 0;
  const bottom = height - AXIS;
  root.append(svg("line", { class: "zero", x1: x(0), x2: x(0), y1: top, y2: bottom, "stroke-dasharray": "2 3" }));

  let y = 0;
  for (const g of groups) {
    if (g.title) {
      const head = svg("g", { class: "group" });
      head.append(svg("text", { x: 0, y: y + 20 }, g.title));
      root.append(head);
      y += GROUP;
    }
    for (const r of g.rows) {
      const cls = ["row", r.pass && "pass", r.exploratory && "exploratory", r.confounded && "confounded",
        r.skipped && "skipped"].filter(Boolean).join(" ");
      const row = svg("g", { class: cls, tabindex: "0" });
      const mid = y + ROW / 2;
      row.append(svg("rect", { class: "hit", x: 0, y, width, height: ROW, rx: 4 }));
      row.append(svg("text", { class: "label", x: 4, y: mid + 4.5 }, r.label));
      if (!r.skipped && Number.isFinite(r.est)) {
        if (Number.isFinite(r.lo) && Number.isFinite(r.hi)) {
          row.append(svg("line", { class: "ci", x1: x(r.lo), x2: x(r.hi), y1: mid, y2: mid }));
        }
        row.append(svg("circle", { class: "dot", cx: x(r.est), cy: mid, r: 4.5 }));
      } else {
        row.append(svg("text", { class: "value", x: plotX, y: mid + 4.5 }, r.skippedText ?? "not tested"));
      }
      if (valueW) {
        row.append(svg("text", { class: "value", x: plotX + plotW + 16, y: mid + 4.5 }, r.value ?? ""));
        row.append(svg("text", { class: "value", x: width - 4, y: mid + 4.5, "text-anchor": "end" }, r.padj ?? ""));
      }
      row.append(svg("title", {}, r.detail));
      if (tip) {
        const show = (event) => tip.show(r.detail, event, row);
        row.addEventListener("pointerenter", show);
        row.addEventListener("pointermove", show);
        row.addEventListener("pointerleave", () => tip.hide());
        row.addEventListener("focus", show);
        row.addEventListener("blur", () => tip.hide());
      }
      root.append(row);
      y += ROW;
    }
  }

  const axis = svg("g", { class: "axis" });
  axis.append(svg("line", { x1: plotX, x2: plotX + plotW, y1: bottom + 4, y2: bottom + 4 }));
  for (const t of ticks(lo, hi, Math.max(2, Math.floor(plotW / 70)))) {
    axis.append(svg("line", { x1: x(t), x2: x(t), y1: bottom + 4, y2: bottom + 8 }));
    axis.append(svg("text", { x: x(t), y: bottom + 21, "text-anchor": "middle" }, formatNumber(t, 3)));
  }
  axis.append(svg("text", { x: plotX + plotW / 2, y: bottom + 34, "text-anchor": "middle" }, xLabel));
  if (valueW) {
    axis.append(svg("text", { x: plotX + plotW + 16, y: bottom + 21 }, "estimate [95% CI]"));
    axis.append(svg("text", { x: width - 4, y: bottom + 21, "text-anchor": "end" }, "adjusted p"));
  }
  root.append(axis);
  container.replaceChildren(root);
  return root;
}

export function legend() {
  const item = (cls, text) => {
    const icon = svg("svg", { width: 26, height: 12, "aria-hidden": "true", class: "forest key" });
    const g = svg("g", { class: `row ${cls}` });
    g.append(svg("line", { class: "ci", x1: 2, x2: 24, y1: 6, y2: 6 }), svg("circle", { class: "dot", cx: 13, cy: 6, r: 4.5 }));
    icon.append(g);
    const span = document.createElement("span");
    span.append(icon, text);
    return span;
  };
  const box = document.createElement("p");
  box.className = "legend";
  box.append(item("pass", "passes the adjusted threshold"), item("", "does not"),
    item("exploratory", "exploratory"), item("confounded", "confounded by scanner"));
  return box;
}

export function describe(t, alpha) {
  const adj = Number.isFinite(t.q) ? { name: "q", value: t.q } : Number.isFinite(t.p_holm)
    ? { name: "Holm p", value: t.p_holm } : null;
  const pass = adj ? adj.value < alpha : Number.isFinite(t.p) && t.p < alpha;
  const ci = Number.isFinite(t.ci_low) && Number.isFinite(t.ci_high)
    ? ` [${formatNumber(t.ci_low, 2)}, ${formatNumber(t.ci_high, 2)}]` : "";
  const lines = [`${t.exposure} and ${t.outcome}`, `n ${t.n ?? "–"}${t.n_group1 ? ` (${t.n_group1} vs ${t.n_group0})` : ""}`,
    `${t.estimate_name ?? "estimate"} ${formatNumber(t.estimate, 3)}${ci}`];
  if (Number.isFinite(t.shift)) lines.push(`shift ${formatNumber(t.shift, 3)} [${formatNumber(t.shift_ci_low, 2)}, ${formatNumber(t.shift_ci_high, 2)}]`);
  lines.push(`p ${formatP(t.p)}${adj ? `, ${adj.name} ${formatP(adj.value)}` : ", not adjusted"}`);
  if (t.note) lines.push(t.note);
  if (t.status && t.status !== "ok") lines.push(t.status);
  return {
    est: t.estimate, lo: t.ci_low, hi: t.ci_high, pass: Boolean(pass) && t.status === "ok",
    exploratory: t.role === "exploratory", confounded: Boolean(t.note && /scanner/i.test(t.note)),
    skipped: t.status !== "ok", skippedText: t.status && t.status !== "ok" ? t.status.replace(/^skipped: /, "skipped, ") : undefined,
    value: Number.isFinite(t.estimate) ? `${formatNumber(t.estimate, 2)}${ci}` : "",
    padj: adj ? `${adj.name} ${formatP(adj.value)}` : Number.isFinite(t.p) ? `p ${formatP(t.p)}` : "",
    detail: lines.join("\n"),
  };
}
