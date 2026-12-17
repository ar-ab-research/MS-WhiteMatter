// the results view: one page per research question, drawn from summary.json
import { describe, forestPlot, legend } from "./forest.js";
import { formatNumber, formatP } from "./geometry.mjs";

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v === null || v === undefined) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const STATES = { full: "Bladder full", empty: "Bladder empty", change: "Change, full minus empty" };
const ANALYSES = { roi: "ROI-to-ROI", sbc: "Seed-based", yeo7: "Yeo-7 networks" };
const COHORTS = { msbladder: "MSBladder", ioab: "iOAB", healthy: "Healthy" };

const METHODS = {
  rq1_total_burden_fc: [
    "Spearman's rho between each lesion measure and each FC value, in the MSBladder cohort, for the full bladder, the empty bladder and the change between them, in each of the three FC analyses.",
    "Benjamini-Hochberg q across the connections of one exposure, bladder state and FC analysis. Total lesion volume, adjusted for head size, is the primary exposure; lesion count and T1 black hole volume are secondary.",
  ],
  rq2_tract_lesion_fc: [
    "As RQ1, with the lesion volume inside each of the six tracts (adjusted for head size) as the exposure.",
    "Benjamini-Hochberg q across connections within one tract, bladder state and FC analysis.",
  ],
  rq3_tract_integrity_fc: [
    "As RQ1, with mean FA and MD in each of the six tracts as the exposure. FA is the primary measure; MD is exploratory.",
    "Benjamini-Hochberg q across connections within one tract measure, bladder state and FC analysis.",
  ],
  rq4_whole_brain_fc: [
    "As RQ1, with mean FA and MD over the white matter skeleton as the exposure.",
    "Benjamini-Hochberg q across connections within one measure, bladder state and FC analysis.",
  ],
  rq5_lesion_vs_integrity: [
    "Spearman's rho between the lesion volume in a tract and that tract's FA, in the MSBladder cohort. Holm-adjusted across the six tracts within each measure.",
    "FA is primary and MD exploratory. Whole-tract FA includes the lesion voxels themselves, so FA of the normal-appearing part of the tract (lesions and a one-voxel rim removed) is reported as a secondary measure.",
  ],
  rq6_detrusor_overactivity: [
    "Mann-Whitney U, detrusor overactivity present against absent on urodynamics, in the MSBladder cohort. The estimate is the rank-biserial correlation with a bootstrap 95% interval; hover a row for the Hodges-Lehmann shift in the measure's own units.",
    "Holm-adjusted across the six tracts within each measure. Total and whole-brain measures are single tests and are not adjusted.",
  ],
  rq7_symptom_severity: [
    "Spearman's rho between each imaging measure and the symptom score, in the MSBladder cohort. NBSS total is the primary symptom measure; the three bladder diary measures are secondary.",
    "Holm-adjusted across the six tracts within each imaging measure and symptom measure.",
  ],
  rq8_cohorts: [
    "Women only. A linear model of each measure on cohort and age: an omnibus F test across the three cohorts, then the age-adjusted difference MSBladder minus iOAB (primary) and MSBladder minus Healthy (secondary). Quade's test, a rank-based check, is in the table.",
    "Holm-adjusted across the six tracts within each measure and contrast. Healthy controls were scanned at 7 T and the other cohorts at 3 T, so any MSBladder against Healthy difference cannot be told apart from a difference between scanners.",
  ],
};

class Tip {
  constructor(node) { this.node = node; }
  show(text, event, anchor) {
    this.node.textContent = "";
    text.split("\n").forEach((line, i) => {
      if (i) this.node.append(document.createElement("br"));
      this.node.append(i === 0 ? el("b", { text: line }) : line);
    });
    this.node.hidden = false;
    const box = this.node.getBoundingClientRect();
    let x;
    let y;
    if (event?.clientX !== undefined) {
      x = event.clientX + 14;
      y = event.clientY + 14;
    } else {
      const r = anchor.getBoundingClientRect();
      x = r.left + 24;
      y = r.bottom + 6;
    }
    x = Math.min(x, window.innerWidth - box.width - 8);
    if (y + box.height > window.innerHeight - 8) y = Math.max(8, y - box.height - 28);
    this.node.style.left = `${x}px`;
    this.node.style.top = `${y}px`;
  }
  hide() { this.node.hidden = true; }
}

export class ResultsView {
  constructor(summary, onNavigate) {
    this.summary = summary;
    this.alpha = summary?.alpha ?? 0.05;
    this.tip = new Tip($("tip"));
    this.onNavigate = onNavigate;
    this.plots = [];
    new ResizeObserver(() => this.replot()).observe($("report"));
    this.buildNav();
  }

  pages() {
    const q = this.summary?.questions ?? {};
    return [["overview", "", "Cohort and data"], ...Object.entries(q).map(([key, title]) => {
      const [num, ...rest] = title.split(". ");
      return [key, num, rest.join(". ")];
    })];
  }

  buildNav() {
    const nav = $("rq-nav");
    nav.replaceChildren(...this.pages().flatMap(([key, num, title], i) => [
      el("a", { href: `#results/${key}`, "data-key": key, class: num ? null : "plain" }, el("b", { text: num || "–" }), el("span", { text: title })),
      i === 0 ? el("hr") : null,
    ].filter(Boolean)));
  }

  show(key) {
    const pages = this.pages().map((p) => p[0]);
    const page = pages.includes(key) ? key : "overview";
    $("rq-nav").querySelectorAll("a").forEach((a) => a.setAttribute("aria-current", a.dataset.key === page));
    const report = $("report");
    this.plots = [];
    this.tip.hide();
    if (!this.summary) {
      report.replaceChildren(el("h2", { text: "No results yet" }),
        el("p", { class: "empty", text: "Run the pipeline to completion and the results appear here." }));
      return;
    }
    const content = page === "overview" ? this.overview() : this.question(page);
    // the copy button sits at the right end of the first section heading, beside the results it copies
    const first = content.findIndex((node) => node?.tagName === "H3");
    const copy = page === "overview" ? null : this.copyButton(page);
    if (first >= 0 && copy) content[first] = el("div", { class: "section-head" }, content[first], copy);
    if (this.summary.synthetic) {
      content.unshift(el("p", { class: "synthetic" }, el("strong", { text: "SYNTHETIC data. " }),
        this.summary.about || "Made-up clinical and FC tables, with effects planted on purpose to check the statistics. None of it is a finding about anyone."));
    }
    report.replaceChildren(...content);
    report.scrollTop = 0;
    this.replot();
  }

  replot() {
    for (const p of this.plots) p();
  }

  plot(container, groups, opts) {
    const draw = () => { if (container.isConnected) forestPlot(container, groups, { ...opts, tip: this.tip }); };
    this.plots.push(draw);
    return container;
  }

  tests(question) {
    return (this.summary.tests ?? []).filter((t) => t.question === question);
  }

  copyButton(question) {
    const title = this.summary.questions?.[question];
    const md = this.summary.markdown ?? "";
    if (!title || !md.includes(`## ${title}`)) return null;
    const start = md.indexOf(`## ${title}`);
    const next = md.indexOf("\n## ", start + 4);
    const text = md.slice(start, next < 0 ? undefined : next).trim();
    const label = "Copy as text";
    const button = el("button", { type: "button", class: "copy", text: label,
      title: "Copies this question's results as plain text, ready to paste" });
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
        button.textContent = "Copied";
      } catch {
        button.textContent = "Copy failed: the browser blocked the clipboard";
      }
      setTimeout(() => { button.textContent = label; }, 2400);
    });
    return button;
  }

  header(question) {
    const title = this.summary.questions[question];
    const out = [el("h2", { text: title })];
    const m = METHODS[question];
    if (m) out.push(el("div", { class: "method" }, el("h4", { text: "How this is tested" }), el("p", { text: m.join(" ") })));
    return out;
  }

  // ----- overview -----

  overview() {
    const s = this.summary;
    const c = s.run?.counts ?? {};
    const out = [el("h2", { text: "Cohort and data" })];
    out.push(el("div", { class: "table-wrap" }, el("table", {},
      el("caption", { text: "Subjects in this run" }),
      el("thead", {}, el("tr", {}, ...["", "MSBladder", "iOAB", "Healthy", "All"].map((h) => el("th", { text: h })))),
      el("tbody", {},
        el("tr", {}, el("td", { text: "Subjects" }), el("td", { text: c.msbladder ?? "–" }), el("td", { text: c.ioab ?? "–" }),
          el("td", { text: c.healthy ?? "–" }), el("td", { text: c.subjects ?? "–" })),
      ))));
    out.push(el("p", { text: `With FLAIR and T1: ${c.with_lesion_scans ?? "–"}. With diffusion: ${c.with_dwi ?? "–"}. With FC: ${c.with_fc ?? "–"}. Failed to process: ${c.failed ?? 0}. Registration checks failed: anatomy ${c.registration_qc_failed ?? 0}, diffusion ${c.fa_registration_qc_failed ?? 0}.` }));

    const desc = s.descriptives ?? [];
    const groups = [...new Set(desc.map((d) => d.group))];
    const vars = [...new Set(desc.map((d) => d.variable))];
    const picker = el("div", { class: "tools", role: "group", "aria-label": "Group" });
    const holder = el("div", { class: "table-wrap" });
    const draw = (g) => {
      picker.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.g === g));
      const rows = vars.map((v) => desc.find((d) => d.group === g && d.variable === v)).filter(Boolean);
      holder.replaceChildren(el("table", {},
        el("thead", {}, el("tr", {}, ...["Measure", "n", "Mean ± SD", "Median (IQR)"].map((h) => el("th", { text: h })))),
        el("tbody", {}, ...rows.map((d) => el("tr", { class: d.suppressed ? "muted" : "" },
          el("td", { text: measureLabel(d.variable), title: d.variable }), el("td", { text: d.n }),
          el("td", { text: d.suppressed ? "withheld, group too small" : `${formatNumber(d.mean)} ± ${formatNumber(d.sd)}` }),
          el("td", { text: d.suppressed ? "" : `${formatNumber(d.median)} (${formatNumber(d.q1)} to ${formatNumber(d.q3)})` }))))));
    };
    groups.forEach((g) => picker.append(el("button", {
      type: "button", "data-g": g, text: g === "all" ? "All" : COHORTS[g] ?? g, onclick: () => draw(g),
    })));
    out.push(el("h3", { text: "Measurements by group" }), picker, holder);
    if (groups.length) draw(groups.includes("msbladder") ? "msbladder" : groups[0]);
    out.push(el("p", { text: `Lesion volumes in mL, adjusted for head size. FA has no unit. MD is in 10⁻³ mm²/s. Run finished ${s.run?.finished ?? "–"}, mswm ${s.run?.versions?.mswm ?? "–"}.` }));
    return out;
  }

  // ----- one research question -----

  question(question) {
    const out = this.header(question);
    const fcFamilies = (this.summary.fc_families ?? []).filter((f) => f.question === question);
    if (fcFamilies.length) out.push(...this.fcSection(question, fcFamilies));
    else if (question === "rq7_symptom_severity") out.push(...this.symptomSection(question));
    else if (question === "rq8_cohorts") out.push(...this.cohortSection(question));
    else out.push(...this.familySection(question));
    out.push(...this.tbssSection(question));
    return out;
  }

  fcSection(question, families) {
    const order = { primary: 0, secondary: 1, exploratory: 2 };
    families.sort((a, b) => order[a.role] - order[b.role] || a.exposure.localeCompare(b.exposure)
      || Object.keys(STATES).indexOf(a.state) - Object.keys(STATES).indexOf(b.state) || a.analysis.localeCompare(b.analysis));
    const exposures = [...new Set(families.map((f) => f.exposure))];
    const pick = { exposure: exposures[0], state: "full", analysis: "roi" };
    const best = families.filter((f) => f.role === "primary" && f.min_q !== null).sort((a, b) => a.min_q - b.min_q)[0];
    if (best) Object.assign(pick, { exposure: best.exposure, state: best.state, analysis: best.analysis });

    const table = el("table", {},
      el("thead", {}, el("tr", {}, ...["Exposure", "Role", "State", "FC analysis", "Connections", `q < ${this.alpha}`, "Smallest q"]
        .map((h, i) => el("th", { class: i < 4 ? "text" : "", text: h })))),
      el("tbody", {}, ...families.map((f) => el("tr", { class: f.passed ? "pass" : "" },
        el("td", { class: "text", text: f.exposure }), el("td", { class: "text", text: f.role }),
        el("td", { class: "text", text: STATES[f.state] ?? f.state }), el("td", { class: "text", text: ANALYSES[f.analysis] ?? f.analysis }),
        el("td", { text: f.tested }), el("td", { text: f.passed }), el("td", { text: formatP(f.min_q) })))));

    const select = (label, key, options) => {
      const s = el("select", {}, ...options.map(([v, t]) => el("option", { value: v, text: t, selected: pick[key] === v })));
      s.addEventListener("change", () => { pick[key] = s.value; drawForest(); });
      return el("label", { class: "pick" }, `${label} `, s);
    };
    const holder = el("div");
    const caption = el("p");
    const drawForest = () => {
      const fam = families.find((f) => f.exposure === pick.exposure && f.state === pick.state && f.analysis === pick.analysis);
      const rows = fam ? this.tests(question).filter((t) => t.family === fam.family).sort((a, b) => a.p - b.p) : [];
      caption.textContent = fam
        ? `${fam.tested} connections tested with n = ${fam.n}; ${fam.passed} pass q < ${this.alpha}. Shown: the ${rows.length} with the smallest p. The full list is in group_summary.csv.`
        : "This combination was not tested.";
      this.plots = this.plots.filter((p) => p.holder !== holder);
      const draw = () => {
        if (!holder.isConnected) return;
        forestPlot(holder, [{ rows: rows.map((t) => ({ ...describe(t, this.alpha), label: prettyConnection(t) })) }],
          { domain: [-1, 1], xLabel: "Spearman's rho", tip: this.tip });
      };
      draw.holder = holder;
      this.plots.push(draw);
      if (rows.length) draw(); else holder.replaceChildren();
    };
    const filters = el("div", { class: "tools filters" },
      select("Exposure", "exposure", exposures.map((e) => [e, e])),
      select("Bladder", "state", Object.entries(STATES)),
      select("FC", "analysis", Object.entries(ANALYSES)));
    drawForest();
    return [el("h3", { text: "Every exposure, state and FC analysis" }), el("div", { class: "table-wrap" }, table),
      el("h3", { text: "Connections" }), filters, legend(), caption, holder];
  }

  familySection(question) {
    const tests = this.tests(question).filter((t) => t.test !== "tbss_tfce");
    if (!tests.length) return [el("p", { class: "empty", text: "Not run: switched off in the config or the data it needs is missing." })];
    const groups = groupRows(tests, (t) => question === "rq6_detrusor_overactivity" ? t.outcome : t.outcome, this.alpha);
    const holder = el("div");
    const name = question === "rq6_detrusor_overactivity" ? "Rank-biserial correlation (DO present vs absent)" : "Spearman's rho";
    this.plot(holder, groups, { domain: [-1, 1], xLabel: name });
    return [el("h3", { text: "Estimates" }), legend(), holder];
  }

  symptomSection(question) {
    const tests = this.tests(question).filter((t) => t.test !== "tbss_tfce");
    if (!tests.length) return [el("p", { class: "empty", text: "Not run." })];
    const outcomes = [...new Set(tests.map((t) => t.outcome))];
    const holder = el("div");
    const picker = el("div", { class: "tools", role: "group", "aria-label": "Symptom measure" });
    const draw = (o) => {
      picker.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.o === o));
      const groups = groupRows(tests.filter((t) => t.outcome === o), (t) => t.exposure, this.alpha);
      this.plots = this.plots.filter((p) => p.holder !== holder);
      const fn = () => { if (holder.isConnected) forestPlot(holder, groups, { domain: [-1, 1], xLabel: `Spearman's rho with ${o}`, tip: this.tip }); };
      fn.holder = holder;
      this.plots.push(fn);
      fn();
    };
    outcomes.forEach((o) => picker.append(el("button", { type: "button", "data-o": o, text: o, onclick: () => draw(o) })));
    queueMicrotask(() => draw(outcomes[0]));
    return [el("h3", { text: "Estimates" }), picker, legend(), holder];
  }

  cohortSection(question) {
    const tests = this.tests(question).filter((t) => t.test !== "tbss_tfce");
    if (!tests.length) return [el("p", { class: "empty", text: "Not run." })];
    const omnibus = tests.filter((t) => t.test === "linear_model_omnibus");
    const contrasts = tests.filter((t) => t.test === "linear_model");
    const out = [];
    const exposures = [...new Set(contrasts.map((t) => t.exposure))];
    for (const exposure of exposures) {
      const rows = contrasts.filter((t) => t.exposure === exposure);
      const note = rows.find((t) => t.note)?.note;
      out.push(el("h3", { text: exposure.replace(", at equal age", "") }));
      if (note) out.push(el("p", { class: "note", text: note[0].toUpperCase() + note.slice(1) + "." }));
      out.push(legend());
      for (const metric of ["FA", "MD"]) {
        const sub = rows.filter((t) => t.outcome.endsWith(metric));
        if (!sub.length) continue;
        const holder = el("div");
        this.plot(holder, groupRows(sub, (t) => t.outcome, this.alpha),
          { xLabel: `Age-adjusted difference in ${metric}, ${exposure.split(",")[0].replace(" vs ", " minus ")}` });
        out.push(holder);
      }
    }
    out.push(el("h3", { text: "All three cohorts" }), el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["Measure", "Role", "n", "F", "p", "Holm p", "Quade p"].map((h, i) => el("th", { class: i < 2 ? "text" : "", text: h })))),
      el("tbody", {}, ...omnibus.map((t) => el("tr", { class: (Number.isFinite(t.p_holm) ? t.p_holm : t.p) < this.alpha ? "pass" : "" },
        el("td", { class: "text", text: t.outcome }), el("td", { class: "text", text: t.role }), el("td", { text: t.n ?? "–" }),
        el("td", { text: formatNumber(t.estimate, 3) }), el("td", { text: formatP(t.p) }),
        el("td", { text: formatP(t.p_holm) }), el("td", { text: formatP(t.p_rank) })))))));
    return out;
  }

  tbssSection(question) {
    const rows = this.tests(question).filter((t) => t.test === "tbss_tfce");
    if (!rows.length) return [];
    return [el("h3", { text: "Voxelwise, over the white matter skeleton (TBSS)" }),
      el("p", { text: "Each map is tested with threshold-free cluster enhancement and permutations, family-wise corrected across the skeleton. The maps themselves are on the template in the scans view." }),
      el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ...["Effect", "Direction", "Role", "n", `Voxels p < ${this.alpha}`, "Smallest p"].map((h, i) => el("th", { class: i < 3 ? "text" : "", text: h })))),
        el("tbody", {}, ...rows.map((t) => el("tr", { class: t.estimate > 0 ? "pass" : "" },
          el("td", { class: "text", text: t.exposure }), el("td", { class: "text", text: t.outcome }),
          el("td", { class: "text", text: t.role }), el("td", { text: t.n ?? "–" }),
          el("td", { text: t.status === "ok" ? formatNumber(t.estimate, 4) : t.status }), el("td", { text: formatP(t.p) })))))),
      this.summary.notes?.tbss ? el("p", { class: "callout", text: this.summary.notes.tbss }) : null,
      el("p", {}, el("a", { href: "#scans/_template", text: "Open the maps on the template" }))].filter(Boolean);
  }
}

// "rq5_lesion_vs_integrity | FA_nawm" -> "tract FA, normal-appearing"
// the table's column names, said in words. the column name stays in the tooltip
const TRACT_WORDS = { CC: "Corpus callosum", CR: "Corona radiata", IC: "Internal capsule" };
function measureLabel(name) {
  const fixed = {
    lesion_volume_adj_ml: "Lesion volume, adjusted (mL)", lesion_volume_ml: "Lesion volume (mL)",
    lesion_count: "Lesion count", black_hole_volume_adj_ml: "Black hole volume, adjusted (mL)",
    fa_wholebrain: "Whole-brain FA", md_wholebrain: "Whole-brain MD", nbss_total: "NBSS total", age: "Age",
  };
  if (fixed[name]) return fixed[name];
  let m = name.match(/^lesion_(.+)_adj_ml$/);
  if (m) return `${TRACT_WORDS[m[1]] ?? m[1]} lesion volume, adjusted (mL)`;
  m = name.match(/^(fa|md)_(.+?)(_nawm)?$/);
  if (m) return `${TRACT_WORDS[m[2]] ?? m[2]} ${m[1].toUpperCase()}${m[3] ? ", normal-appearing" : ""}`;
  return name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
}

function familyName(family) {
  const parts = family.split(" | ").slice(1).map((p) => p
    .replace(/^(FA|MD)_nawm$/, "tract $1, normal-appearing")
    .replace(/^(FA|MD)$/, "tract $1"));
  return parts.join(", ") + ", Holm across tracts";
}

function prettyConnection(t) {
  const c = t.connection ?? t.outcome;
  if (!c.includes("__")) return t.analysis === "yeo7" ? `${c}, within network` : c;
  const [a, b] = c.split("__");
  return a === b && t.analysis === "yeo7" ? `${a}, within network` : `${a} to ${b}`;
}

// rows grouped under the measure family they were adjusted in, in the order they come
function groupRows(tests, label, alpha) {
  const groups = new Map();
  for (const t of tests) {
    const key = t.family ? familyName(t.family) : "single tests, not adjusted";
    const title = `${t.family ? key[0].toUpperCase() + key.slice(1) : "Single tests, not adjusted"}${t.role === "exploratory" ? " (exploratory)" : t.role === "secondary" ? " (secondary)" : ""}`;
    if (!groups.has(title)) groups.set(title, []);
    groups.get(title).push({ ...describe(t, alpha), label: label(t) });
  }
  return [...groups].map(([title, rows]) => ({ title, rows }));
}
