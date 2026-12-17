"""Functional connectivity comes in from the study's own FC analysis, not from this pipeline.

paths.fc_csv is either one long table (templates/fc_template.csv) or a folder. A
folder may hold long tables (*.csv, read together) and AFNI 3dNetCorr matrices
(*.netcc), named <subject>_<state>_<analysis>[anything].netcc, for example
sub-01_full_roi.netcc or sub-01_empty_yeo7_000.netcc. A matrix gives one row per
pair of ROIs, taken from its Fisher z block (FZ), or from the correlations (CC)
turned into z when there is no FZ block. Seed-based FC has no matrix and comes in
through a table.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from mswm.errors import PipelineError
from mswm.schemas import FC_ANALYSES, SchemaError, load_fc

_NETCC_NAME = re.compile(r"^(?P<sid>.+?)_(?P<state>full|empty|change)_(?P<analysis>roi|yeo7)(?:[_.-].*)?$",
                         re.IGNORECASE)


def read_netcc(path: Path) -> tuple[list[str], np.ndarray]:
    """ROI labels and the Fisher z matrix from one 3dNetCorr .netcc file."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    labels: list[str] | None = None
    blocks: dict[str, list[list[float]]] = {}
    current = None
    for i, line in enumerate(lines):
        text = line.strip()
        if not text:
            continue
        if text.startswith("#"):
            tag = text.lstrip("#").strip().split()[0] if text.lstrip("#").strip() else ""
            if tag == "WITH_ROI_LABELS" and i + 1 < len(lines):
                labels = lines[i + 1].split()
            current = tag if tag in ("CC", "FZ") else None
            if current:
                blocks[current] = []
            continue
        if current:
            try:
                blocks[current].append([float(v) for v in text.split()])
            except ValueError:
                current = None
    if "FZ" in blocks and blocks["FZ"]:
        matrix = np.array(blocks["FZ"])
    elif "CC" in blocks and blocks["CC"]:
        matrix = np.arctanh(np.clip(np.array(blocks["CC"]), -0.999999, 0.999999))
    else:
        raise SchemaError(f"{path}: no FZ or CC matrix found")
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise SchemaError(f"{path}: the matrix is not square ({matrix.shape})")
    if labels is None or len(labels) != n:
        labels = [f"roi{i + 1:02d}" for i in range(n)]
    return labels, matrix


def netcc_rows(path: Path) -> pd.DataFrame:
    """One long-table row per ROI pair in a .netcc file."""
    stem = re.sub(r"\.netcc$", "", Path(path).name, flags=re.IGNORECASE)
    m = _NETCC_NAME.match(stem)
    if not m:
        raise SchemaError(f"{path.name}: name it <subject>_<full|empty|change>_<roi|yeo7>.netcc")
    labels, z = read_netcc(path)
    rows = []
    for i in range(len(labels)):
        # the diagonal is a network with itself: kept for yeo7 (within-network FC) only
        start = i if m["analysis"].lower() == "yeo7" else i + 1
        for j in range(start, len(labels)):
            if i == j and not np.isfinite(z[i, j]):
                continue
            rows.append({"subject_id": m["sid"], "state": m["state"].lower(),
                         "analysis": m["analysis"].lower(), "source": labels[i],
                         "target": labels[j], "fc_z": z[i, j]})
    return pd.DataFrame(rows)


def load(path: Path, scratch: Path | None = None) -> pd.DataFrame:
    """Every FC value as one checked long table."""
    path = Path(path)
    if path.is_file():
        return load_fc(path)
    if not path.is_dir():
        raise PipelineError(f"FC input not found: {path}")
    parts = []
    for table in sorted(path.glob("*.csv")):
        parts.append(load_fc(table)[["subject_id", "state", "analysis", "source", "target", "fc_z"]])
    for netcc in sorted(path.glob("*.netcc")):
        parts.append(netcc_rows(netcc))
    if not parts:
        raise PipelineError(f"{path}: no .csv or .netcc files")
    combined = pd.concat(parts, ignore_index=True)
    # through the same checks a single table gets: names, pairs, duplicates
    target = (scratch or path) / ".fc_combined.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(target, index=False)
    try:
        return load_fc(target)
    finally:
        target.unlink(missing_ok=True)


__all__ = ["FC_ANALYSES", "load", "read_netcc", "netcc_rows"]
