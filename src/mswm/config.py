"""The one config file: load it, check it, resolve its paths.

Every section is a dataclass whose defaults match config.example.yaml, so a config
only needs the keys it changes. Unknown keys are an error rather than ignored, so a
typo cannot silently fall back to a default.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from mswm.errors import PipelineError


class ConfigError(PipelineError):
    """The config file is missing, malformed, or holds a value that is not allowed."""


# Tracts are written as "<atlas>:<label name>". "tracts" is the JHU tractography atlas,
# "labels" the JHU ICBM-DTI-81 white matter labels. Names are the ones in each atlas's
# own xml and are looked up at run time, never by a hard-coded number.
def _both(atlas: str, name: str) -> list[str]:
    return [f"{atlas}:{name} L", f"{atlas}:{name} R"]


_ATR = _both("tracts", "Anterior thalamic radiation")
_SLF = _both("labels", "Superior longitudinal fasciculus")
_CC = [f"labels:{part} of corpus callosum" for part in ("Genu", "Body", "Splenium")]
_CR = [s for part in ("Anterior", "Superior", "Posterior") for s in _both("labels", f"{part} corona radiata")]
_IC = (_both("labels", "Anterior limb of internal capsule")
       + _both("labels", "Posterior limb of internal capsule")
       + _both("labels", "Retrolenticular part of internal capsule"))
# the a priori brainstem tracts of Choksi et al. 2023. the atlas has no label for the
# medial longitudinal fasciculus, and cerebral peduncle and pontine crossing are left out
_BRAINSTEM = (_both("labels", "Corticospinal tract") + _both("labels", "Medial lemniscus")
              + _both("labels", "Inferior cerebellar peduncle")
              + ["labels:Middle cerebellar peduncle"]
              + _both("labels", "Superior cerebellar peduncle"))

DEFAULT_TRACTS = {"ATR": _ATR, "SLF": _SLF, "CC": _CC, "CR": _CR, "IC": _IC, "Brainstem": _BRAINSTEM}


def _parts() -> dict[str, list[str]]:
    """Each side of every tract, and the named pieces of the pooled ones."""
    out = {}
    for name, labels in DEFAULT_TRACTS.items():
        for side in ("L", "R"):
            mine = [lab for lab in labels if lab.endswith(f" {side}")]
            if mine:
                out[f"{name}_{side}"] = mine
    out.update({
        "CC_genu": [_CC[0]], "CC_body": [_CC[1]], "CC_splenium": [_CC[2]],
        "CR_anterior": _CR[0:2], "CR_superior": _CR[2:4], "CR_posterior": _CR[4:6],
        "IC_anterior_limb": _IC[0:2], "IC_posterior_limb": _IC[2:4], "IC_retrolenticular": _IC[4:6],
        "Brainstem_CST": _BRAINSTEM[0:2], "Brainstem_ML": _BRAINSTEM[2:4],
        "Brainstem_ICP": _BRAINSTEM[4:6], "Brainstem_MCP": _BRAINSTEM[6:7],
        "Brainstem_SCP": _BRAINSTEM[7:9],
    })
    return out


@dataclass
class Paths:
    scans_dir: Path = Path("data/scans")
    clinical_csv: Path = Path("data/clinical.csv")
    fc_csv: Path = Path("data/fc.csv")
    output_dir: Path = Path("outputs")
    cache_dir: Path = Path("cache")

    @property
    def local_dir(self) -> Path:
        """Per-subject outputs. Never leaves the machine."""
        return self.output_dir / "local"

    @property
    def shareable_dir(self) -> Path:
        """Group-level outputs with no subject rows."""
        return self.output_dir / "shareable"


@dataclass
class Run:
    # subjects processed at the same time: a number, or auto to use the cores below.
    # whatever the number, a new subject waits while memory is over max_memory_pct
    workers: int | str = "auto"
    max_cpu_pct: int = 85
    max_memory_pct: int = 85


@dataclass
class Lesions:
    # mindglide segments the FLAIR. masks uses a lesion mask you supply beside it instead
    method: str = "mindglide"
    device: str = "auto"
    sw_batch_size: int = 4
    min_lesion_mm3: float = 3.0
    # a lesion voxel is a black hole when it is darker on the T1 than this share of the
    # median cortical grey matter intensity
    black_hole_ratio: float = 1.0


@dataclass
class Registration:
    speed: str = "fast"
    mask_lesions: bool = True
    # fixed seed and a single thread, so a registration comes out the same every time
    seed: int = 1


@dataclass
class Icv:
    method: str = "affine_scaling"
    external_csv: Path | None = None


@dataclass
class Acquisition:
    # what a diffusion scan is expected to be. one that differs is still processed, and flagged
    b_value: float = 1000.0
    directions: int = 64
    b0_volumes: int = 5
    b_tolerance: float = 100.0
    b0_threshold: float = 50.0


@dataclass
class Preprocessing:
    motion_correction: bool = True
    transform: str = "affine"
    fit_method: str = "WLS"


@dataclass
class Tracts:
    # tested exposures: each name pools the atlas labels listed under it
    tested: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_TRACTS.items()})
    # written to the per-subject table, never tested
    parts: dict[str, list[str]] = field(default_factory=_parts)
    # only voxels with at least this FA count towards a tract's mean FA and MD. 0 keeps all
    min_fa: float = 0.2
    min_voxels: int = 10


@dataclass
class Tbss:
    enabled: bool = True
    # mean FA on the skeleton below this is left out, as in tbss_4_prestats
    skeleton_threshold: float = 0.2
    # how far from the skeleton a voxel may be and still be projected onto it
    search_mm: float = 4.0
    permutations: int = 5000
    tfce_h: float = 2.0
    tfce_e: float = 1.0


@dataclass
class Stats:
    alpha: float = 0.05
    bootstrap_resamples: int = 2000
    seed: int = 0
    min_n: int = 6
    # the FC questions are about subjects scanned in both bladder states
    fc_require_both_states: bool = True


@dataclass
class Analyses:
    rq1_total_burden_fc: bool = True
    rq2_tract_lesion_fc: bool = True
    rq3_tract_integrity_fc: bool = True
    rq4_whole_brain_fc: bool = True
    rq5_lesion_vs_integrity: bool = True
    rq6_detrusor_overactivity: bool = True
    rq7_symptom_severity: bool = True
    rq8_cohorts: bool = True


@dataclass
class Report:
    min_cell_n: int = 3


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    run: Run = field(default_factory=Run)
    lesions: Lesions = field(default_factory=Lesions)
    registration: Registration = field(default_factory=Registration)
    icv: Icv = field(default_factory=Icv)
    acquisition: Acquisition = field(default_factory=Acquisition)
    preprocessing: Preprocessing = field(default_factory=Preprocessing)
    tracts: Tracts = field(default_factory=Tracts)
    tbss: Tbss = field(default_factory=Tbss)
    stats: Stats = field(default_factory=Stats)
    analyses: Analyses = field(default_factory=Analyses)
    report: Report = field(default_factory=Report)
    # where the config file lives. relative paths are resolved against it
    source: Path | None = None
    # set by the synthetic demo only. every output it writes is stamped SYNTHETIC
    synthetic: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Plain dict of the settings, paths as posix strings."""
        out = dataclasses.asdict(self)
        out.pop("source")
        out.pop("synthetic")
        return _plain(out)

    def digest(self) -> str:
        """Short hash of the settings that decide the results, for the run manifest."""
        settings = self.as_dict()
        settings.pop("run")
        settings.pop("paths")
        blob = json.dumps(settings, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def enabled_analyses(self) -> list[str]:
        return [f.name for f in dataclasses.fields(self.analyses) if getattr(self.analyses, f.name)]


_CHOICES = {
    ("lesions", "method"): {"mindglide", "masks"},
    ("lesions", "device"): {"auto", "cpu", "cuda", "mps"},
    ("registration", "speed"): {"fast", "accurate"},
    ("icv", "method"): {"affine_scaling", "external_csv"},
    ("preprocessing", "transform"): {"rigid", "affine"},
    ("preprocessing", "fit_method"): {"WLS", "OLS", "NLLS"},
}
_SECTIONS_NOT_IN_YAML = {"source", "synthetic"}


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Check one value against its annotated type. Paths come in as strings."""
    name = str(hint)
    if value is None:
        if "None" in name:
            return None
        raise ConfigError(f"{where}: a value is required")
    if "Path" in name:
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where}: expected a path, got {value!r}")
        return Path(value)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true or false, got {value!r}")
        return value
    if name == "int | str":
        if value == "auto" or (isinstance(value, int) and not isinstance(value, bool)):
            return value
        raise ConfigError(f"{where}: expected a whole number or auto, got {value!r}")
    if hint is int:
        # bool is an int in python, and `yes` in yaml is a bool
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected a whole number, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected text, got {value!r}")
        return value
    if name.startswith("dict[str, list[str]]"):
        ok = isinstance(value, dict) and all(
            isinstance(k, str) and isinstance(v, list) and v and all(isinstance(s, str) for s in v)
            for k, v in value.items()
        )
        if not ok:
            raise ConfigError(f"{where}: expected a mapping of name to a list of atlas labels")
        return {k: list(v) for k, v in value.items()}
    raise ConfigError(f"{where}: unsupported type {name}")  # pragma: no cover


def _build_section(cls: type, data: Any, section: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{section}: expected a mapping of settings")
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{section}: unknown setting(s) {', '.join(map(str, unknown))}. "
                          f"allowed: {', '.join(sorted(known))}")
    values = {}
    for key, raw in data.items():
        where = f"{section}.{key}"
        value = _coerce(raw, hints[key], where)
        allowed = _CHOICES.get((section, key))
        if allowed is not None and value not in allowed:
            raise ConfigError(f"{where}: {value!r} is not one of {', '.join(sorted(allowed))}")
        values[key] = value
    return cls(**values)


def _check_labels(where: str, groups: dict[str, list[str]]) -> None:
    for name, labels in groups.items():
        for label in labels:
            atlas, _, rest = label.partition(":")
            if atlas not in ("tracts", "labels") or not rest.strip():
                raise ConfigError(f"{where}.{name}: {label!r} should read tracts:<name> or labels:<name>")


def _validate(cfg: Config) -> None:
    acq, st, tb = cfg.acquisition, cfg.stats, cfg.tbss
    if cfg.run.workers != "auto" and cfg.run.workers < 1:
        raise ConfigError("run.workers: must be at least 1, or auto")
    for name in ("max_cpu_pct", "max_memory_pct"):
        if not 10 <= getattr(cfg.run, name) <= 100:
            raise ConfigError(f"run.{name}: must be between 10 and 100")
    if cfg.lesions.sw_batch_size < 1:
        raise ConfigError("lesions.sw_batch_size: must be at least 1")
    if cfg.lesions.min_lesion_mm3 < 0:
        raise ConfigError("lesions.min_lesion_mm3: cannot be negative")
    if not 0 < cfg.lesions.black_hole_ratio <= 2:
        raise ConfigError("lesions.black_hole_ratio: must be above 0 and at most 2")
    if cfg.icv.method == "external_csv" and cfg.icv.external_csv is None:
        raise ConfigError("icv.external_csv: needed when icv.method is external_csv")
    if acq.b_value <= 0:
        raise ConfigError("acquisition.b_value: must be positive")
    if acq.directions < 6:
        raise ConfigError("acquisition.directions: a tensor needs at least 6")
    if acq.b0_volumes < 1:
        raise ConfigError("acquisition.b0_volumes: must be at least 1")
    if not 0 < acq.b_tolerance < acq.b_value:
        raise ConfigError("acquisition.b_tolerance: must be positive and below b_value")
    if not 0 <= acq.b0_threshold < acq.b_value - acq.b_tolerance:
        raise ConfigError("acquisition.b0_threshold: must lie below the diffusion shell")
    if not 0 <= cfg.tracts.min_fa < 1:
        raise ConfigError("tracts.min_fa: must be from 0 up to, not including, 1")
    if cfg.tracts.min_voxels < 1:
        raise ConfigError("tracts.min_voxels: must be at least 1")
    if not cfg.tracts.tested:
        raise ConfigError("tracts.tested: needs at least one tract")
    clash = sorted(set(cfg.tracts.tested) & set(cfg.tracts.parts))
    if clash:
        raise ConfigError(f"tracts: {', '.join(clash)} is in both tested and parts")
    _check_labels("tracts.tested", cfg.tracts.tested)
    _check_labels("tracts.parts", cfg.tracts.parts)
    if not 0 < tb.skeleton_threshold < 1:
        raise ConfigError("tbss.skeleton_threshold: must be between 0 and 1")
    if not 1 <= tb.search_mm <= 10:
        raise ConfigError("tbss.search_mm: must be from 1 to 10")
    if tb.permutations < 100:
        raise ConfigError("tbss.permutations: must be at least 100")
    if tb.tfce_h <= 0 or tb.tfce_e <= 0:
        raise ConfigError("tbss.tfce_h and tbss.tfce_e: must be positive")
    if not 0 < st.alpha < 1:
        raise ConfigError("stats.alpha: must be between 0 and 1")
    if st.bootstrap_resamples < 100:
        raise ConfigError("stats.bootstrap_resamples: must be at least 100")
    if st.min_n < 3:
        raise ConfigError("stats.min_n: must be at least 3")
    if cfg.report.min_cell_n < 1:
        raise ConfigError("report.min_cell_n: must be at least 1")


def _resolve_paths(cfg: Config, base: Path) -> None:
    for f in dataclasses.fields(cfg.paths):
        p = getattr(cfg.paths, f.name)
        setattr(cfg.paths, f.name, p if p.is_absolute() else (base / p).resolve())
    if cfg.icv.external_csv is not None and not cfg.icv.external_csv.is_absolute():
        cfg.icv.external_csv = (base / cfg.icv.external_csv).resolve()


def from_dict(data: Any, base: Path | None = None, source: Path | None = None) -> Config:
    """Build a checked Config from parsed yaml. `base` anchors relative paths."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError("the config must be a mapping of sections")
    sections = {f.name: f for f in dataclasses.fields(Config) if f.name not in _SECTIONS_NOT_IN_YAML}
    unknown = sorted(set(data) - set(sections))
    if unknown:
        raise ConfigError(f"unknown section(s) {', '.join(map(str, unknown))}. "
                          f"allowed: {', '.join(sections)}")
    hints = get_type_hints(Config)
    built = {name: _build_section(hints[name], data.get(name), name) for name in sections}
    cfg = Config(**built, source=source)
    _validate(cfg)
    _resolve_paths(cfg, (base or Path.cwd()).resolve())
    return cfg


def load(path: str | Path) -> Config:
    """Read a yaml config. Relative paths in it are relative to the file itself."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid yaml: {exc}") from exc
    return from_dict(data, base=path.parent, source=path.resolve())


def check_inputs(cfg: Config) -> list[str]:
    """Problems with the input paths, as messages. Empty when a run can start."""
    problems = []
    p = cfg.paths
    if not p.scans_dir.is_dir():
        problems.append(f"paths.scans_dir is not a folder: {p.scans_dir}")
    for name in ("clinical_csv", "fc_csv"):
        if not getattr(p, name).exists():
            problems.append(f"paths.{name} not found: {getattr(p, name)}")
    if cfg.icv.method == "external_csv" and not cfg.icv.external_csv.is_file():
        problems.append(f"icv.external_csv not found: {cfg.icv.external_csv}")
    return problems
