// the scans view: three linked slices of one subject (or of the template), the layer
// controls on the left and the subject's numbers on the right
import { SliceRenderer } from "./renderer.js";
import {
  VIEWS, clamp, formatMl, formatNumber, formatP, screenToVoxel, sliceProfile, voxelToMm, voxelToScreen,
} from "./geometry.mjs";

export const TRACT_NAMES = {
  ATR: "Anterior thalamic radiation",
  SLF: "Superior longitudinal fasciculus",
  CC: "Corpus callosum",
  CR: "Corona radiata",
  IC: "Internal capsule",
  Brainstem: "Brainstem tracts",
};

const BACKGROUNDS = [
  { key: "flair", label: "FLAIR", level: 0.5, width: 1 },
  { key: "t1", label: "T1", level: 0.5, width: 1 },
  { key: "fa", label: "FA", level: 0.5, width: 1 },
  { key: "md", label: "MD", level: 0.36, width: 0.72 },
];
const BITS = { lesion: 1, black_hole: 2, reference: 4 };
const COHORTS = { msbladder: "MSBladder", ioab: "iOAB", healthy: "Healthy" };

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (id) => document.getElementById(id);

// the stamp every view of synthetic data carries. a published demo can say more about its data
let about = "";
export function setAbout(text) { about = text ?? ""; }
function syntheticNote() {
  return el("p", { class: "synthetic" }, el("strong", { text: "SYNTHETIC data. " }),
    about || "Stitched together from public scans, with made-up clinical and FC tables and effects planted on purpose. None of it is a finding about anyone.");
}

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

export class ScansView {
  constructor() {
    this.stage = $("stage");
    this.palette = {
      tracts: [1, 2, 3, 4, 5, 6].map((i) => css(`--tract-${i}`)),
      lesion: css("--lesion"), blackHole: css("--black-hole"), reference: css("--reference"),
      skeleton: css("--skeleton"), posLow: css("--pos-low"), posHigh: css("--pos-high"),
      negLow: css("--neg-low"), negHigh: css("--neg-high"),
    };
    this.renderer = new SliceRenderer($("canvas"), this.palette);
    this.panes = {};
    this.parts = {};
    for (const pane of this.stage.querySelectorAll(".pane")) {
      this.panes[pane.dataset.view] = pane;
      this.parts[pane.dataset.view] = this.buildPane(pane);
    }
    this.state = {
      background: "flair", level: 0.5, width: 1, maskBits: BITS.lesion, outline: false, opacity: 0.55,
      tractBits: 0, showSkeleton: true, stat: "", statFrom: 0.33, voxel: [0, 0, 0],
    };
    this.volume = null;
    this.bindControls();
    new ResizeObserver(() => this.redraw()).observe(this.stage);
  }

  buildPane(pane) {
    const view = VIEWS[pane.dataset.view];
    const name = pane.dataset.view[0].toUpperCase() + pane.dataset.view.slice(1);
    const parts = {
      tl: el("p", { class: "corner tl" }), tr: el("p", { class: "corner tr" }),
      bl: el("p", { class: "corner bl" }), br: el("p", { class: "corner br" }),
      cross: document.createElementNS("http://www.w3.org/2000/svg", "svg"),
      profile: el("canvas", { "aria-hidden": "true" }),
      slider: el("input", { type: "range", min: 0, max: 1, step: 1, "aria-label": `${name} slice` }),
    };
    parts.cross.setAttribute("class", "cross");
    parts.cross.setAttribute("aria-hidden", "true");
    parts.h = document.createElementNS("http://www.w3.org/2000/svg", "line");
    parts.v = document.createElementNS("http://www.w3.org/2000/svg", "line");
    parts.cross.append(parts.h, parts.v);
    const letters = ["left", "right", "top", "bottom"].map((side) =>
      el("span", { class: `letter ${side}`, "aria-hidden": "true", text: view.labels[side] }));
    const enlarge = el("button", {
      type: "button", class: "enlarge", text: "Enlarge",
      onclick: (event) => { event.stopPropagation(); this.stage.dataset.main = pane.dataset.view; this.redraw(); },
    });
    pane.append(parts.cross, parts.tl, parts.tr, parts.bl, parts.br, ...letters, enlarge,
      el("div", { class: "scrub" }, parts.profile, parts.slider));
    parts.slider.addEventListener("input", () => {
      this.state.voxel[view.axis] = Number(parts.slider.value);
      this.redraw();
    });
    parts.slider.addEventListener("pointerdown", (e) => e.stopPropagation());
    pane.addEventListener("pointerdown", (event) => this.pointer(pane, event, true));
    pane.addEventListener("pointermove", (event) => { if (event.buttons & 1) this.pointer(pane, event, false); });
    pane.addEventListener("wheel", (event) => {
      event.preventDefault();
      this.step(pane.dataset.view, Math.sign(event.deltaY) * (event.shiftKey ? 5 : 1));
    }, { passive: false });
    pane.addEventListener("keydown", (event) => {
      const by = { ArrowUp: 1, ArrowRight: 1, PageUp: 10, ArrowDown: -1, ArrowLeft: -1, PageDown: -10 }[event.key];
      if (by === undefined) return;
      event.preventDefault();
      this.step(pane.dataset.view, by);
    });
    return parts;
  }

  pointer(pane, event, start) {
    if (!this.volume || event.target.closest(".scrub, .enlarge")) return;
    const viewName = pane.dataset.view;
    const rect = this.renderer.sliceRect(viewName, pane);
    const box = pane.getBoundingClientRect();
    const fx = (event.clientX - box.left - rect.x) / rect.w;
    const fy = (event.clientY - box.top - rect.y) / rect.h;
    if (start && (fx < 0 || fx > 1 || fy < 0 || fy > 1)) return;
    if (start) pane.setPointerCapture?.(event.pointerId);
    this.state.voxel = screenToVoxel(viewName, clamp(fx, 0, 1), clamp(fy, 0, 1), this.state.voxel, this.dims);
    this.redraw();
  }

  step(viewName, by) {
    if (!this.volume) return;
    const axis = VIEWS[viewName].axis;
    this.state.voxel[axis] = clamp(this.state.voxel[axis] + by, 0, this.dims[axis] - 1);
    this.redraw();
  }

  jump(voxel) {
    this.state.voxel = voxel.slice();
    this.redraw();
  }

  bindControls() {
    const s = this.state;
    const on = (id, event, fn) => $(id).addEventListener(event, fn);
    on("level", "input", (e) => { s.level = Number(e.target.value); this.redraw(); });
    on("width", "input", (e) => { s.width = Number(e.target.value); this.redraw(); });
    on("window-reset", "click", () => this.setBackground(s.background));
    on("opacity", "input", (e) => { s.opacity = Number(e.target.value); this.redraw(); });
    const styles = $("lesion-style").querySelectorAll("button");
    styles.forEach((button) => button.addEventListener("click", () => {
      s.outline = button.dataset.outline === "true";
      styles.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      this.redraw();
    }));
    const bit = (id, b) => on(id, "change", (e) => {
      s.maskBits = e.target.checked ? s.maskBits | b : s.maskBits & ~b;
      $("lesion-style").classList.toggle("off", !(s.maskBits & BITS.lesion));
      this.redraw();
    });
    bit("show-lesion", BITS.lesion);
    bit("show-black-hole", BITS.black_hole);
    bit("show-reference", BITS.reference);
    on("show-skeleton", "change", (e) => { s.showSkeleton = e.target.checked; this.redraw(); });
    on("stat", "change", (e) => { s.stat = e.target.value; this.updateRamp(); this.redraw(); });
    on("tracts-all", "click", () => this.setTracts(63));
    on("tracts-none", "click", () => this.setTracts(0));
  }

  setTracts(bits) {
    this.state.tractBits = bits;
    $("tract-list").querySelectorAll("input").forEach((input, i) => { input.checked = Boolean(bits & (1 << i)); });
    this.redraw();
  }

  setBackground(key) {
    const spec = BACKGROUNDS.find((b) => b.key === key);
    Object.assign(this.state, { background: key, level: spec.level, width: spec.width });
    $("level").value = spec.level;
    $("width").value = spec.width;
    $("background").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.key === key));
    this.redraw();
  }

  get dims() { return this.volume?.meta.dims ?? [1, 1, 1]; }

  show(volume) {
    this.volume = volume;
    const { meta, bytes } = volume;
    this.renderer.setVolume(volume);
    const template = meta.kind === "template";

    // backgrounds this volume has
    const box = $("background");
    box.replaceChildren(...BACKGROUNDS.map((b) => el("button", {
      type: "button", "data-key": b.key, text: b.label, disabled: !bytes[b.key],
      "aria-pressed": "false", onclick: () => this.setBackground(b.key),
    })));
    const first = ["flair", "fa", "t1"].find((k) => bytes[k]);
    this.setBackground(bytes[this.state.background] && !template ? this.state.background : template ? "fa" : first);

    $("lesion-set").hidden = !bytes.masks;
    $("reference-row").hidden = !meta.has_reference;
    $("reference-label").textContent = meta.reference_label || "Reference mask";
    if (!meta.has_reference) this.state.maskBits &= ~BITS.reference;

    // tracts, coloured in config order
    const names = Object.entries(meta.tracts ?? {}).sort((a, b) => a[0] - b[0]).map(([, n]) => n);
    this.tractNames = names;
    $("tract-list").replaceChildren(...names.map((name, i) => {
      const place = (meta.places ?? []).find((p) => p.tract === name);
      const input = el("input", { type: "checkbox", checked: Boolean(this.state.tractBits & (1 << i)) });
      input.addEventListener("change", () => {
        this.state.tractBits = input.checked ? this.state.tractBits | (1 << i) : this.state.tractBits & ~(1 << i);
        this.redraw();
      });
      const swatch = el("span", { class: "swatch" });
      swatch.style.setProperty("--c", this.palette.tracts[i]);
      return el("div", { class: "tract-row" },
        el("label", { class: "check", title: TRACT_NAMES[name] ?? name }, input, swatch, name),
        place ? el("button", {
          type: "button", class: "go", text: "Go to", "aria-label": `Go to ${TRACT_NAMES[name] ?? name}`,
          onclick: () => {
            if (!(this.state.tractBits & (1 << i))) { input.checked = true; input.dispatchEvent(new Event("change")); }
            this.jump(place.voxel);
          },
        }) : null);
    }));

    // the template's voxelwise maps
    $("stat-set").hidden = !template;
    if (template) {
      const maps = (meta.tbss ?? []).filter((r) => bytes[`${r.name}_pos`]);
      $("stat").replaceChildren(el("option", { value: "", text: maps.length ? "None" : "No maps yet" }),
        ...maps.map((r) => el("option", { value: r.name, text: `${r.label}, ${r.metric} (n = ${r.n})` })));
      this.state.stat = maps[0]?.name ?? "";
      $("stat").value = this.state.stat;
      this.state.statFrom = -Math.log10(meta.alpha ?? 0.05) / (meta.white?.p ?? 4);
      $("ramp-alpha").textContent = meta.alpha ?? 0.05;
      this.updateRamp();
    } else {
      this.state.stat = "";
    }

    // lesion profile along each axis, computed once
    this.profiles = {};
    if (bytes.masks) {
      for (const [viewName, view] of Object.entries(VIEWS)) {
        this.profiles[viewName] = sliceProfile(bytes.masks, meta.dims, view.axis, BITS.lesion);
      }
    }
    for (const [viewName, view] of Object.entries(VIEWS)) {
      const slider = this.parts[viewName].slider;
      slider.max = meta.dims[view.axis] - 1;
    }

    // start on the largest lesion, or the middle
    const biggest = meta.lesions?.[0]?.voxel;
    this.state.voxel = biggest ? biggest.slice() : meta.dims.map((d) => Math.floor(d / 2));
    this.renderNumbers();
    this.drawProfiles();
    this.redraw();
  }

  updateRamp() {
    const meta = this.volume?.meta;
    const record = meta?.tbss?.find((r) => r.name === this.state.stat);
    $("ramp").hidden = !record;
    if (!record) return;
    const word = record.positive_means ?? "higher";
    $("ramp-pos").textContent = `${record.metric} ${word}`;
    $("ramp-neg").textContent = `${record.metric} ${word.replace("higher", "lower")}`;
  }

  drawProfiles() {
    const colour = this.palette.lesion;
    for (const [viewName, parts] of Object.entries(this.parts)) {
      const canvas = parts.profile;
      const counts = this.profiles?.[viewName];
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(canvas.clientWidth * ratio));
      const h = Math.max(1, Math.round(canvas.clientHeight * ratio));
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, w, h);
      if (!counts) continue;
      const top = Math.max(...counts, 1);
      ctx.fillStyle = colour;
      // the scrubber runs left to right in slice order, so draw the same way
      for (let i = 0; i < counts.length; i++) {
        if (!counts[i]) continue;
        const x = (i / counts.length) * w;
        const bh = Math.max(1, (counts[i] / top) * h);
        ctx.fillRect(x, h - bh, Math.max(1, w / counts.length), bh);
      }
    }
  }

  redraw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      if (!this.volume) return;
      this.renderer.draw(this.panes, this.state);
      this.annotate();
    });
  }

  valueAt(name, voxel) {
    const bytes = this.volume.bytes[name];
    if (!bytes) return null;
    const [nx, ny] = this.dims;
    return bytes[voxel[0] + nx * (voxel[1] + ny * voxel[2])];
  }

  annotate() {
    const { meta } = this.volume;
    const s = this.state;
    const v = s.voxel;
    const mm = voxelToMm(v, meta.dims, meta.voxel_mm);
    const bg = BACKGROUNDS.find((b) => b.key === s.background);
    // what is under the crosshair
    const under = [];
    const raw = this.valueAt(s.background, v);
    if (raw !== null && s.background === "fa") under.push(`FA ${(raw / 255 * (meta.white?.fa ?? 1)).toFixed(2)}`);
    if (raw !== null && s.background === "md") under.push(`MD ${(raw / 255 * (meta.white?.md ?? 3)).toFixed(2)}`);
    const code = this.valueAt("tracts", v);
    if (code) under.push(this.tractNames[code - 1]);
    const bits = this.valueAt("masks", v) ?? 0;
    if (bits & BITS.lesion) under.push("lesion");
    if (bits & BITS.black_hole) under.push("black hole");
    if (bits & BITS.reference) under.push("expert mask");
    const stat = s.stat && this.valueAt(`${s.stat}_pos`, v);
    const statNeg = s.stat && this.valueAt(`${s.stat}_neg`, v);
    const pw = meta.white?.p ?? 4;
    if (stat) under.push(`p ${formatP(10 ** -(stat / 255 * pw))} (+)`);
    else if (statNeg) under.push(`p ${formatP(10 ** -(statNeg / 255 * pw))} (−)`);

    for (const [viewName, pane] of Object.entries(this.panes)) {
      const view = VIEWS[viewName];
      const parts = this.parts[viewName];
      const name = viewName[0].toUpperCase() + viewName.slice(1);
      parts.tl.innerHTML = `<b>${name}</b> ${v[view.axis] + 1} of ${meta.dims[view.axis]}`;
      parts.tr.textContent = `${bg.label}  L ${s.level.toFixed(2)}  W ${s.width.toFixed(2)}`;
      parts.bl.textContent = `${"xyz"[view.axis]} ${mm[view.axis] >= 0 ? "+" : "−"}${Math.abs(mm[view.axis]).toFixed(0)} mm`;
      parts.br.textContent = under.join(", ");
      parts.slider.value = v[view.axis];
      parts.slider.setAttribute("aria-valuetext", `slice ${v[view.axis] + 1} of ${meta.dims[view.axis]}`);
      const rect = this.renderer.sliceRect(viewName, pane);
      const at = voxelToScreen(viewName, v, meta.dims);
      const x = rect.x + at.fx * rect.w;
      const y = rect.y + at.fy * rect.h;
      parts.h.setAttribute("x1", rect.x); parts.h.setAttribute("x2", rect.x + rect.w);
      parts.h.setAttribute("y1", y); parts.h.setAttribute("y2", y);
      parts.v.setAttribute("x1", x); parts.v.setAttribute("x2", x);
      parts.v.setAttribute("y1", rect.y); parts.v.setAttribute("y2", rect.y + rect.h);
    }
  }

  renderNumbers() {
    const meta = this.volume.meta;
    const box = $("numbers");
    if (meta.kind === "template") {
      box.replaceChildren(...this.templateNumbers(meta));
      return;
    }
    const s = meta.stats ?? {};
    const rows = (pairs) => {
      const kept = pairs.filter(([, v]) => v !== null && v !== undefined);
      if (!kept.length) return el("p", { class: "credit", text: "Not measured in this run." });
      return el("dl", {}, ...kept.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
    };
    const n = (v, d) => (v === null || v === undefined ? null : formatNumber(v, d));
    const out = [
      meta.synthetic ? syntheticNote() : null,
      el("h2", { text: meta.id }),
      el("p", { class: "who", text: [COHORTS[s.cohort] ?? null, meta.space === "anatomy" ? (this.volume.bytes.fa ? "FLAIR, T1 and diffusion" : "FLAIR and T1") : "Diffusion only"].filter(Boolean).join(", ") }),
    ];
    if (meta.attribution) out.push(el("p", { class: "credit", text: meta.attribution }));

    if (meta.space === "anatomy") {
      out.push(el("h3", { text: "Lesions" }), rows([
        ["Volume, head-size adjusted", s.lesion_volume_adj_ml === null ? null : formatMl(s.lesion_volume_adj_ml)],
        ["Volume, as measured", s.lesion_volume_ml === null ? null : formatMl(s.lesion_volume_ml)],
        ["Count", n(s.lesion_count, 3)],
        ["T1 black holes, adjusted", s.black_hole_volume_adj_ml === null ? null : formatMl(s.black_hole_volume_adj_ml)],
      ]));
    }

    const tracts = this.tractNames ?? [];
    const head = el("tr", {}, el("th", { text: "Tract" }),
      meta.space === "anatomy" ? el("th", { text: "Lesion mL" }) : null,
      el("th", { text: "FA" }), el("th", { text: "MD" }));
    const body = tracts.map((name, i) => {
      const t = s.tracts?.[name] ?? {};
      const sw = el("span", { class: "swatch" });
      sw.style.setProperty("--c", this.palette.tracts[i]);
      return el("tr", {}, el("td", { title: TRACT_NAMES[name] ?? name }, sw, name),
        meta.space === "anatomy" ? el("td", { text: formatNumber(t.lesion_ml, 2) }) : null,
        el("td", { text: formatNumber(t.fa, 3) }), el("td", { text: formatNumber(t.md, 3) }));
    });
    out.push(el("h3", { text: "Tracts" }), el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)),
      el("p", { class: "credit", text: "Lesion volume is adjusted for head size. FA and MD are means over voxels with FA of at least 0.2, measured on the diffusion scan itself. MD is in 10⁻³ mm²/s." }));

    out.push(el("h3", { text: "Diffusion" }), rows([
      ["Whole-brain FA (skeleton)", n(s.fa_wholebrain, 3)],
      ["Whole-brain MD (skeleton)", n(s.md_wholebrain, 3)],
      ["Directions, b-value", s.n_directions ? `${s.n_directions}, b ${n(s.b_value, 4)}` : null],
      ["Head motion, mean", s.motion_mean_mm === null ? null : `${n(s.motion_mean_mm, 2)} mm`],
    ]));

    const qc = [];
    if (s.reg_ok === false) qc.push("Anatomy registration failed its checks: tract lesion values are blank.");
    if (s.fa_reg_ok === false) qc.push("Diffusion registration failed its checks: tract FA and MD are blank.");
    if (s.acq_as_expected === false) qc.push("The diffusion scan differs from the expected protocol (see dwi.json).");
    out.push(el("h3", { text: "Checks" }), rows([
      ["FLAIR to T1 overlap", n(s.flair_t1_overlap, 2)],
      ["T1 to template similarity", n(s.reg_similarity, 2)],
      ["FA to template similarity", n(s.fa_reg_similarity, 2)],
    ]), ...qc.map((t) => el("p", { class: "credit flag", text: t })));

    if (s.age !== null || s.nbss_total !== null || s.do_present !== null) {
      out.push(el("h3", { text: "Clinical" }), rows([
        ["Age", n(s.age, 3)], ["NBSS total", n(s.nbss_total, 3)],
        ["Detrusor overactivity", s.do_present === null ? null : s.do_present ? "present" : "absent"],
      ]));
    }

    if (meta.lesions?.length) {
      out.push(el("h3", { text: `Largest lesions (${meta.lesions.length}${meta.lesions.length >= 60 ? "+" : ""})` }));
      out.push(el("ul", { class: "lesion-list" }, ...meta.lesions.slice(0, 16).map((l, i) =>
        el("li", {}, el("button", {
          type: "button", "aria-label": `Go to lesion ${i + 1}, ${formatMl(l.ml)}`,
          onclick: () => this.jump(l.voxel),
        }, el("span", { text: `${i + 1}` }), el("span", { text: formatMl(l.ml) }))))));
    }
    box.replaceChildren(...out.filter(Boolean));
  }

  templateNumbers(meta) {
    const out = [meta.synthetic ? syntheticNote() : null, el("h2", { text: "Template" }),
      el("p", { class: "who", text: "FMRIB58 FA and MNI152 T1, with the white matter skeleton" }),
      el("p", { class: "credit", text: meta.attribution ?? "" })];
    const records = meta.tbss ?? [];
    out.push(el("h3", { text: "Voxelwise results" }));
    if (!records.length) {
      out.push(el("p", { class: "credit", text: "No voxelwise maps yet. They are written when the pipeline runs TBSS." }));
      return out;
    }
    const head = el("tr", {}, el("th", { text: "Map" }), el("th", { text: "n" }), el("th", { text: "Voxels +" }),
      el("th", { text: "Voxels −" }));
    const body = records.map((r) => el("tr", {},
      el("td", { text: `${r.label}, ${r.metric}` }), el("td", { text: r.n }),
      el("td", { text: formatNumber(r.voxels_p_below_alpha_pos, 4), title: `smallest p ${formatP(r.min_p_fwe_pos)}` }),
      el("td", { text: formatNumber(r.voxels_p_below_alpha_neg, 4), title: `smallest p ${formatP(r.min_p_fwe_neg)}` })));
    out.push(el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)),
      el("p", { class: "credit", text: `Skeleton voxels with p < ${meta.alpha ?? 0.05}, family-wise corrected across the skeleton with TFCE and ${records[0].permutations} permutations. + is the direction named in the map's label.` }));
    if (meta.note) out.push(el("p", { class: "callout", text: meta.note }));
    return out;
  }
}
