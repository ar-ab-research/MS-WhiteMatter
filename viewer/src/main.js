// start-up and the address bar: #scans/<subject> or #results/<question>
import { splitter } from "./splitters.js";
import { disposeVolume, loadIndex, loadSummary, loadVolume } from "./volume.js";
import { ScansView, setAbout } from "./scans.js";
import { ResultsView } from "./results.js";

const $ = (id) => document.getElementById(id);
const TEMPLATE = "_template";
const COHORTS = { msbladder: "MSBladder", ioab: "iOAB", healthy: "Healthy" };

let scans;
let results;
let index;
let current = null;
let loading = 0;

function status(text, error = false) {
  const node = $("status");
  node.textContent = text;
  node.classList.toggle("error", error);
}

function subjectOptions(select) {
  const byId = new Map(index.measurements.map((m) => [m.id, m]));
  const groups = new Map();
  for (const id of index.subjects) {
    const cohort = byId.get(id)?.cohort ?? "other";
    if (!groups.has(cohort)) groups.set(cohort, []);
    groups.get(cohort).push(id);
  }
  const options = [];
  if (index.template) options.push(new Option("Template (TBSS)", TEMPLATE));
  // grouped by cohort, from the clinical table, in the study's order. a subject with no
  // row there has no cohort and comes last
  const order = ["msbladder", "ioab", "healthy"];
  const rank = (c) => (order.includes(c) ? order.indexOf(c) : order.length);
  for (const [cohort, ids] of [...groups].sort((a, b) => rank(a[0]) - rank(b[0]))) {
    const group = document.createElement("optgroup");
    group.label = COHORTS[cohort] ?? "No clinical row";
    ids.forEach((id) => group.append(new Option(id, id)));
    options.push(group);
  }
  select.replaceChildren(...options);
}

async function openVolume(id) {
  if (current?.meta.id === id) return;
  const ticket = ++loading;
  status(`Loading ${id === TEMPLATE ? "the template" : id}…`);
  try {
    const volume = await loadVolume(id);
    if (ticket !== loading) { disposeVolume(volume); return; }
    const previous = current;
    current = volume;
    scans.show(volume);
    disposeVolume(previous);
    $("stage-message").hidden = true;
    status("");
  } catch (error) {
    if (ticket !== loading) return;
    status(`Could not load ${id}: ${error.message}`, true);
  }
}

function route() {
  const [view, rest] = decodeURIComponent(location.hash.slice(1)).split("/");
  const onResults = view === "results";
  $("scans-view").hidden = onResults;
  $("results-view").hidden = !onResults;
  $("picker").hidden = onResults;
  const [on, off] = onResults ? ["tab-results", "tab-scans"] : ["tab-scans", "tab-results"];
  $(on).setAttribute("aria-current", "page");
  $(off).removeAttribute("aria-current");
  document.title = onResults ? "MS WhiteMatter - Results" : "MS WhiteMatter - Scans";

  if (onResults) {
    results.show(rest);
    return;
  }
  const wanted = rest && (index.subjects.includes(rest) || (rest === TEMPLATE && index.template)) ? rest : null;
  const id = wanted ?? current?.meta.id ?? index.subjects[0] ?? (index.template ? TEMPLATE : null);
  if (!id) {
    const msg = $("stage-message");
    msg.textContent = "No scans to show yet. Run the pipeline, then open the viewer again.";
    msg.hidden = false;
    return;
  }
  $("subject").value = id;
  openVolume(id);
  // the scans view keeps the last subject in the address so a reload comes back to it
  if (rest !== id) history.replaceState(null, "", `#scans/${encodeURIComponent(id)}`);
}

async function start() {
  try {
    index = await loadIndex();
  } catch {
    status("No data found. Run the pipeline first, then open the viewer with python run.py view.", true);
    index = { subjects: [], measurements: [], template: false };
  }
  const summary = await loadSummary();
  setAbout(index.about);
  scans = new ScansView();
  results = new ResultsView(summary);
  subjectOptions($("subject"));
  $("subject").addEventListener("change", (e) => { location.hash = `#scans/${encodeURIComponent(e.target.value)}`; });
  // the arrows beside the menu step through the subjects without opening it
  const stepSubject = (by) => {
    const select = $("subject");
    const n = select.options.length;
    if (!n) return;
    select.selectedIndex = (select.selectedIndex + by + n) % n;
    select.dispatchEvent(new Event("change"));
  };
  $("subject-prev").addEventListener("click", () => stepSubject(-1));
  $("subject-next").addEventListener("click", () => stepSubject(1));
  $("tab-scans").addEventListener("click", (e) => {
    if (current) { e.preventDefault(); location.hash = `#scans/${encodeURIComponent(current.meta.id)}`; }
  });
  window.addEventListener("hashchange", route);
  splitter($("scans-view"), $("split-layers"), { name: "left", side: "left", min: 200, max: 440 });
  splitter($("scans-view"), $("split-numbers"), { name: "right", side: "right", min: 260, max: 560 });
  splitter($("results-view"), $("split-nav"), { name: "nav", side: "left", min: 190, max: 460 });
  route();
}

start();
