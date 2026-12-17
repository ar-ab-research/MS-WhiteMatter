"""Tract-based spatial statistics, done the way FSL's `tbss -T` and `randomise -T` do it.

1. Each subject's FA map is registered to the FMRIB58 FA template (dwi.register).
2. The skeleton is FMRIB58's own, kept where the template FA is at least
   tbss.skeleton_threshold (0.2), as tbss_4_prestats does.
3. Projection: every brain voxel within tbss.search_mm of the skeleton is assigned to
   its nearest skeleton voxel, and each skeleton voxel takes the highest FA among the
   voxels assigned to it. MD is read from the same voxel the FA came from, as
   tbss_non_FA does. FSL searches along the line perpendicular to the skeleton; the
   nearest-voxel version reaches the same tract centre on all but the thinnest
   curved pieces and needs no FSL.
4. Statistics: a linear model at every skeleton voxel, inference by permutation
   (Freedman-Lane, so covariates such as age are handled correctly) and threshold-free
   cluster enhancement with the skeleton settings (H=2, E=1, 26-connectivity).
   p-values are corrected for the whole skeleton by the maximum-TFCE distribution.

The average over the skeleton is also the whole-brain FA and MD of RQ4 to RQ8: it
reads the core of every tract and keeps the partial-volume edges out.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mswm import atlas, dwi, space
from mswm.config import Config
from mswm.errors import PipelineError

SKELETON_NPZ = "skeleton.npz"     # one subject's projected FA and MD, skeleton voxels only


@dataclass
class Skeleton:
    shape: tuple[int, int, int]
    affine: np.ndarray
    voxels: np.ndarray          # flat index of each skeleton voxel on the template grid
    candidates: np.ndarray      # flat index of each voxel that may project onto the skeleton
    owner: np.ndarray           # for each candidate, which skeleton voxel it belongs to
    nbr_ptr: np.ndarray         # neighbours of skeleton voxel i are nbr_idx[nbr_ptr[i]:nbr_ptr[i+1]]
    nbr_idx: np.ndarray

    @property
    def size(self) -> int:
        return len(self.voxels)

    def to_volume(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros(int(np.prod(self.shape)), dtype=np.float32)
        out[self.voxels] = values
        return out.reshape(self.shape)


def neighbours(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Skeleton voxels and their 26-connected neighbours, as a compressed adjacency list."""
    coords = np.argwhere(mask)
    index = -np.ones(mask.shape, dtype=np.int64)
    index[tuple(coords.T)] = np.arange(len(coords))
    padded = np.pad(index, 1, constant_values=-1)
    pairs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                other = padded[coords[:, 0] + 1 + dx, coords[:, 1] + 1 + dy, coords[:, 2] + 1 + dz]
                hit = other >= 0
                pairs.append(np.stack([np.flatnonzero(hit), other[hit]], axis=1))
    edges = np.concatenate(pairs)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    ptr = np.zeros(len(coords) + 1, dtype=np.int64)
    np.add.at(ptr, edges[:, 0] + 1, 1)
    return coords, np.cumsum(ptr), edges[:, 1].astype(np.int64)


def build_skeleton(cfg: Config) -> Skeleton:
    """The skeleton and the projection map, worked out once and kept in the cache."""
    import nibabel as nib
    from scipy import ndimage

    tb = cfg.tbss
    cache = cfg.paths.cache_dir / "tbss" / f"skeleton_t{tb.skeleton_threshold:g}_s{tb.search_mm:g}.npz"
    ref = atlas.paths(cfg)
    img = nib.load(str(ref["skeleton"]))
    if cache.is_file():
        z = np.load(cache)
        return Skeleton(tuple(img.shape), img.affine, z["voxels"], z["candidates"], z["owner"],
                        z["nbr_ptr"], z["nbr_idx"])
    skel_fa = np.asarray(img.dataobj, dtype=np.float32) / atlas.FA_TEMPLATE_SCALE
    template = np.asarray(nib.load(str(ref["fa_template"])).dataobj, dtype=np.float32) / atlas.FA_TEMPLATE_SCALE
    mask = skel_fa >= tb.skeleton_threshold
    coords, ptr, idx = neighbours(mask)
    voxels = np.ravel_multi_index(tuple(coords.T), mask.shape)
    # nearest skeleton voxel for every voxel, and how far it is
    dist, nearest = ndimage.distance_transform_edt(~mask, sampling=np.abs(np.diag(img.affine)[:3]),
                                                   return_indices=True)
    near = (dist <= tb.search_mm) & (template > 0)
    candidates = np.flatnonzero(near)
    nearest_flat = np.ravel_multi_index(tuple(n.ravel()[candidates] for n in nearest), mask.shape)
    lookup = -np.ones(mask.size, dtype=np.int64)
    lookup[voxels] = np.arange(len(voxels))
    owner = lookup[nearest_flat]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, voxels=voxels, candidates=candidates, owner=owner, nbr_ptr=ptr, nbr_idx=idx)
    return Skeleton(tuple(mask.shape), img.affine, voxels, candidates, owner, ptr, idx)


def project(skel: Skeleton, fa: np.ndarray, md: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FA and MD on the skeleton: the highest FA among each skeleton voxel's voxels."""
    fa_c = fa.ravel()[skel.candidates]
    md_c = md.ravel()[skel.candidates]
    order = np.lexsort((fa_c, skel.owner))
    owner_sorted = skel.owner[order]
    last = np.flatnonzero(np.r_[owner_sorted[1:] != owner_sorted[:-1], True])
    fa_out = np.zeros(skel.size, dtype=np.float32)
    md_out = np.zeros(skel.size, dtype=np.float32)
    fa_out[owner_sorted[last]] = fa_c[order[last]]
    md_out[owner_sorted[last]] = md_c[order[last]]
    return fa_out, md_out


def project_subject(sid: str, cfg: Config, skel: Skeleton | None = None) -> dict:
    """Project one subject onto the skeleton. Returns the whole-brain (skeleton) means."""
    import nibabel as nib

    folder = space.dwi_dir(cfg, sid)
    out = folder / SKELETON_NPZ
    source = folder / dwi.FA_MNI
    if not source.is_file():
        raise PipelineError(f"{sid}: no FA map on the template grid, run the registration first")
    if out.is_file() and out.stat().st_mtime >= source.stat().st_mtime:
        z = np.load(out)
        fa_s, md_s = z["fa"], z["md"]
    else:
        skel = skel or build_skeleton(cfg)
        fa = np.asarray(nib.load(str(source)).dataobj, dtype=np.float32)
        md = np.asarray(nib.load(str(folder / dwi.MD_MNI)).dataobj, dtype=np.float32)
        fa_s, md_s = project(skel, fa, md)
        np.savez_compressed(out, fa=fa_s, md=md_s)
    covered = fa_s > 0
    return {"fa_wholebrain": float(fa_s[covered].mean()) if covered.any() else np.nan,
            "md_wholebrain": float(md_s[covered].mean()) if covered.any() else np.nan,
            "skeleton_coverage_pct": float(100 * covered.mean())}


def load_projected(cfg: Config, ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(subjects x skeleton voxels) arrays of FA and MD."""
    fa, md = [], []
    for sid in ids:
        z = np.load(space.dwi_dir(cfg, sid) / SKELETON_NPZ)
        fa.append(z["fa"])
        md.append(z["md"])
    return np.vstack(fa), np.vstack(md)


# ---- statistics --------------------------------------------------------------------------

def _numba():
    try:
        import numba
        return numba
    except ImportError:  # pragma: no cover
        return None


def _tfce_py(stat, ptr, idx, h_power, e_power, steps):
    """Plain python TFCE, the reference the compiled version is tested against."""
    n = len(stat)
    out = np.zeros(n)
    top = stat.max() if n else 0.0
    if top <= 0:
        return out
    dh = top / steps
    order = np.argsort(-stat, kind="stable")
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)
    active = np.zeros(n, dtype=bool)

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    pos = 0
    for k in range(steps, 0, -1):
        h = k * dh
        while pos < n and stat[order[pos]] >= h:
            v = order[pos]
            active[v] = True
            for j in range(ptr[v], ptr[v + 1]):
                u = idx[j]
                if active[u]:
                    a, b = find(v), find(u)
                    if a != b:
                        if size[a] < size[b]:
                            a, b = b, a
                        parent[b] = a
                        size[a] += size[b]
            pos += 1
        weight = (h ** h_power) * dh
        for i in range(pos):
            v = order[i]
            out[v] += (size[find(v)] ** e_power) * weight
    return out


_TFCE_FAST = None


def tfce(stat: np.ndarray, ptr: np.ndarray, idx: np.ndarray, h_power: float = 2.0,
         e_power: float = 1.0, steps: int = 100) -> np.ndarray:
    """Threshold-free cluster enhancement of the positive part of a statistic on a graph.

    At each of `steps` heights from the maximum down, the voxels at or above it form
    clusters, and each voxel gains (cluster size)^E x height^H x step. Negative values
    get nothing; test the other direction by passing the negated statistic.
    """
    global _TFCE_FAST
    stat = np.ascontiguousarray(stat, dtype=np.float64)
    nb = _numba()
    if nb is None:
        return _tfce_py(stat, ptr, idx, h_power, e_power, steps)
    if _TFCE_FAST is None:
        _TFCE_FAST = nb.njit(cache=True)(_tfce_kernel)
    return _TFCE_FAST(stat, ptr, idx, float(h_power), float(e_power), int(steps))


def _tfce_kernel(stat, ptr, idx, h_power, e_power, steps):
    n = stat.shape[0]
    out = np.zeros(n)
    if n == 0:
        return out
    top = stat.max()
    if top <= 0:
        return out
    dh = top / steps
    order = np.argsort(-stat, kind="mergesort")
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)
    active = np.zeros(n, dtype=np.bool_)
    pos = 0
    for k in range(steps, 0, -1):
        h = k * dh
        while pos < n and stat[order[pos]] >= h:
            v = order[pos]
            active[v] = True
            for j in range(ptr[v], ptr[v + 1]):
                u = idx[j]
                if active[u]:
                    a = v
                    while parent[a] != a:
                        parent[a] = parent[parent[a]]
                        a = parent[a]
                    b = u
                    while parent[b] != b:
                        parent[b] = parent[parent[b]]
                        b = parent[b]
                    if a != b:
                        if size[a] < size[b]:
                            a, b = b, a
                        parent[b] = a
                        size[a] += size[b]
            pos += 1
        weight = (h ** h_power) * dh
        for i in range(pos):
            v = order[i]
            r = v
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            out[v] += (size[r] ** e_power) * weight
    return out


def t_statistic(y: np.ndarray, x: np.ndarray, contrast: np.ndarray) -> np.ndarray:
    """t for one contrast at every column of y (subjects x voxels), ordinary least squares."""
    pinv = np.linalg.pinv(x)
    beta = pinv @ y
    resid = y - x @ beta
    dof = x.shape[0] - np.linalg.matrix_rank(x)
    s2 = (resid * resid).sum(axis=0) / dof
    var = float(contrast @ pinv @ pinv.T @ contrast)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (contrast @ beta) / np.sqrt(s2 * var)
    return np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def permutation_tfce(y: np.ndarray, effect: np.ndarray, nuisance: np.ndarray | None, skel: Skeleton,
                     n_perm: int, seed: int, h_power: float = 2.0, e_power: float = 1.0,
                     log=print) -> dict:
    """Both directions of one effect: t, TFCE and FWE-corrected p at every skeleton voxel.

    The model is y = effect * b + nuisance * g (an intercept is always included).
    Freedman-Lane: the nuisance part is fitted first, its residuals are permuted and
    added back to its fit. The first permutation is the data as observed.
    """
    n = y.shape[0]
    # where a subject's scan does not reach a skeleton voxel, its value is 0, not a measurement.
    # as in FSL, only voxels every subject covers are tested. the rest are held at a constant,
    # so they get t = 0 and p = 1 and cannot join a cluster
    covered = (y > 0).all(axis=0)
    y = np.where(covered, y, 0.0)
    z = np.ones((n, 1)) if nuisance is None else np.column_stack([np.ones(n), nuisance])
    x = np.column_stack([effect, z])
    c = np.zeros(x.shape[1])
    c[0] = 1.0
    hz = z @ np.linalg.pinv(z)
    fitted = hz @ y
    resid = y - fitted
    rng = np.random.default_rng(seed)
    observed = t_statistic(y, x, c)
    obs_tfce = {+1: tfce(observed, skel.nbr_ptr, skel.nbr_idx, h_power, e_power),
                -1: tfce(-observed, skel.nbr_ptr, skel.nbr_idx, h_power, e_power)}
    maxima = {+1: np.empty(n_perm), -1: np.empty(n_perm)}
    maxima[+1][0], maxima[-1][0] = obs_tfce[+1].max(), obs_tfce[-1].max()
    for k in range(1, n_perm):
        t = t_statistic(fitted + resid[rng.permutation(n)], x, c)
        maxima[+1][k] = tfce(t, skel.nbr_ptr, skel.nbr_idx, h_power, e_power).max()
        maxima[-1][k] = tfce(-t, skel.nbr_ptr, skel.nbr_idx, h_power, e_power).max()
        if k % 1000 == 0:
            log(f"          {k} of {n_perm} permutations")
    out = {"t": observed, "covered": covered}
    for sign, name in ((+1, "pos"), (-1, "neg")):
        exceed = (maxima[sign][None, :] >= obs_tfce[sign][:, None] - 1e-9)
        out[f"tfce_{name}"] = obs_tfce[sign]
        out[f"p_fwe_{name}"] = exceed.mean(axis=1)
    return out


def summarise_map(result: dict, alpha: float) -> dict:
    """How much of the skeleton is significant in each direction, and the strongest p."""
    out = {}
    for name in ("pos", "neg"):
        p = result[f"p_fwe_{name}"]
        out[f"voxels_p_below_alpha_{name}"] = int((p < alpha).sum())
        out[f"min_p_fwe_{name}"] = float(p.min()) if len(p) else np.nan
    out["skeleton_voxels"] = int(len(result["t"]))
    out["tested_voxels"] = int(result["covered"].sum()) if "covered" in result else out["skeleton_voxels"]
    return out


def write_maps(result: dict, skel: Skeleton, folder: Path, name: str) -> list[Path]:
    """t, TFCE and 1 - p maps on the template grid. These hold no subject data."""
    import nibabel as nib

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for key in ("t", "tfce_pos", "tfce_neg", "p_fwe_pos", "p_fwe_neg"):
        values = result[key]
        if key.startswith("p_fwe"):
            # stored as 1 - p, as randomise does, so that 0 is background
            values = 1.0 - values
            key = key.replace("p_fwe", "one_minus_p")
        path = folder / f"{name}_{key}.nii.gz"
        nib.save(nib.Nifti1Image(skel.to_volume(values), skel.affine), str(path))
        paths.append(path)
    return paths


def write_record(folder: Path, name: str, record: dict) -> None:
    (folder / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
