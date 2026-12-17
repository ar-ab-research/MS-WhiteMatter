"""Build the public demo site, and optionally put it on the gh-pages branch.

The site is the viewer with a handful of synthetic subjects and the synthetic group
results. It is assembled in site/ (git-ignored) and, with --push, committed on its
own as the only commit of gh-pages. main never holds it, so cloning main to work on
patient data never brings demo scans along.

Nothing goes out unless every subject in it is marked synthetic and the group
results were computed on synthetic data. Patient data cannot pass that check.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from mswm.errors import PipelineError
from mswm.view import VIEWER_DIR
from mswm.viewer_export import INDEX_FILE, SUMMARY_FILE, TEMPLATE_ID

# a spread of subjects' scans is shown, from the heaviest lesion load to almost none, plus one
# of each comparison cohort. the group results always cover the whole synthetic cohort
DEFAULT_SUBJECTS = ("syn-ms19", "syn-ms06", "syn-ms13", "syn-ms10", "syn-ms08", "syn-ms03",
                    "syn-ioab01", "syn-hc05")
COHORT_WORDS = {"msbladder": "MSBladder", "ioab": "iOAB", "healthy": "healthy"}


def about_text(index: dict, shown: list[str]) -> str:
    """What the site's data is, in a sentence or two. Written here, not in the viewer."""
    counts = {}
    for m in index.get("measurements", []):
        counts[m.get("cohort")] = counts.get(m.get("cohort"), 0) + 1
    parts = ", ".join(f"{counts[c]} {COHORT_WORDS[c]}" for c in COHORT_WORDS if counts.get(c))
    total = len(index.get("subjects", []))
    return (f"This demo runs on a SYNTHETIC cohort of {total} subjects ({parts}), built from public scans: "
            "FLAIR and T1 scans of people with MS from the Open MS dataset, with lesion masks drawn by experts, "
            "and diffusion scans of healthy adults from OpenNeuro. The clinical and FC tables are made up. "
            f"The scans of {len(shown)} {'subject' if len(shown) == 1 else 'subjects'} are shown here; "
            f"the results use all {total}.")


POWER_WORDS = ("The lesions written into this synthetic data do lower FA where they are, but each subject's "
               "diffusion scan comes from a different healthy person, and FA differs more from person to person "
               "than those lesions change it. With 20 to 26 subjects per test, most of that difference is too "
               "small to show. When a stronger effect is written in, the same test finds it across 38% of the "
               "skeleton.")


def tbss_note(summary: dict) -> str:
    """Plain words under the voxelwise maps when some or all of them are empty. Empty when none are."""
    rows = [t for t in summary.get("tests", []) if t.get("test") == "tbss_tfce" and t.get("status") == "ok"]
    found = [t for t in rows if t.get("estimate")]
    if not rows or len(found) == len(rows):
        return ""
    if not found:
        return "Why the maps are empty: no part of the white matter came out significant in any of them. " + POWER_WORDS
    maps = {(t["exposure"], t["outcome"].split(",")[0]) for t in rows}
    hits = [f"{t['exposure'].split(',')[0]}, {t['outcome'].removeprefix('skeleton ')}, has "
            f"{int(t['estimate'])} significant voxels" for t in found]
    return (f"Why most maps are empty: {len(maps) - len(found)} of the {len(maps)} maps show nothing. "
            + "; ".join(hits) + ". " + POWER_WORDS)


def _remove(path: Path) -> None:
    """Delete a folder, including git's read-only object files, which Windows will not delete as they are."""
    def retry(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)
    if Path(path).exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=retry)
        else:
            shutil.rmtree(path, onerror=retry)


def check(data_dir: Path, subjects: list[str]) -> None:
    """Refuse anything that is not synthetic."""
    problems = []
    for sid in subjects:
        meta = data_dir / sid / "meta.json"
        if not meta.is_file():
            problems.append(f"{sid}: not exported")
            continue
        info = json.loads(meta.read_text(encoding="utf-8"))
        if not info.get("synthetic"):
            problems.append(f"{sid}: not marked synthetic")
    summary = data_dir / SUMMARY_FILE
    if summary.is_file() and not json.loads(summary.read_text(encoding="utf-8")).get("synthetic"):
        problems.append("the group results were not computed on synthetic data")
    if problems:
        raise PipelineError("the site was not built:\n  " + "\n  ".join(problems))


def build(data_dir: Path, out: Path, subjects=DEFAULT_SUBJECTS, log=print) -> Path:
    data_dir, out = Path(data_dir), Path(out)
    subjects = list(subjects)
    check(data_dir, subjects)
    _remove(out)
    shutil.copytree(VIEWER_DIR, out, ignore=shutil.ignore_patterns("tests", "*.md"))
    target = out / "data"
    for sid in subjects + [TEMPLATE_ID]:
        if (data_dir / sid).is_dir():
            shutil.copytree(data_dir / sid, target / sid)
    index = json.loads((data_dir / INDEX_FILE).read_text(encoding="utf-8"))
    about = about_text(index, subjects)
    index["subjects"] = [s for s in index["subjects"] if s in subjects]
    index["measurements"] = [m for m in index["measurements"] if m["id"] in subjects]
    index["about"] = about
    (target / INDEX_FILE).write_text(json.dumps(index, indent=1), encoding="utf-8")
    if (data_dir / SUMMARY_FILE).is_file():
        summary = json.loads((data_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
        summary["about"] = about
        note = tbss_note(summary)
        if note:
            summary.setdefault("notes", {})["tbss"] = note
            meta_path = target / TEMPLATE_ID / "meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["note"] = note
                meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (target / SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    log(f"site      {out}, {len(subjects)} synthetic subjects, {size:.0f} MB")
    return out


def push(site_dir: Path, remote: str, branch: str = "gh-pages", log=print) -> None:
    """Commit the site as the single commit of `branch` and force-push it."""
    site_dir = Path(site_dir)

    def git(*args):
        done = subprocess.run(["git", "-C", str(site_dir), *args], capture_output=True, text=True)
        if done.returncode != 0:
            raise PipelineError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
        return done.stdout

    # the site gets a repo of its own, so a remote name is looked up in the project's repo first
    found = subprocess.run(["git", "-C", str(site_dir.resolve().parent), "remote", "get-url", remote],
                           capture_output=True, text=True)
    url = found.stdout.strip() if found.returncode == 0 else remote
    _remove(site_dir / ".git")
    git("init", "-q", "-b", branch)
    git("add", "-A")
    git("commit", "-q", "-m", "rebuild the viewer site")
    git("push", "-q", "--force", url, f"{branch}:{branch}")
    _remove(site_dir / ".git")
    log(f"site      pushed to {branch}")
