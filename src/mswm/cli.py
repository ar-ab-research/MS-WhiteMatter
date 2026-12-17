"""The command line. `python run.py` with no command runs the pipeline and opens the viewer."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

from mswm import __version__
from mswm.errors import PipelineError

ROOT = Path(__file__).resolve().parents[2]


def _workers(text: str):
    if text == "auto":
        return text
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("a whole number or auto") from None
    if value < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return value


def _config(path: str):
    from mswm import config

    p = Path(path)
    if not p.is_file() and p.name == "config.yaml" and (ROOT / "config.example.yaml").is_file():
        shutil.copy2(ROOT / "config.example.yaml", p)
        print(f"made {p} from config.example.yaml. edit it if your files are not in the default places")
    return config.load(p)


def cmd_run(args) -> int:
    from mswm import config, pipeline

    cfg = _config(args.config)
    if args.workers:
        cfg.run.workers = args.workers
    problems = config.check_inputs(cfg)
    if problems:
        raise PipelineError("cannot start:\n  " + "\n  ".join(problems))
    if args.dry_run:
        from mswm import fc, inputs, schemas

        subjects = inputs.discover(cfg.paths.scans_dir)
        schemas.load_clinical(cfg.paths.clinical_csv, cfg)
        fc.load(cfg.paths.fc_csv, scratch=cfg.paths.local_dir)
        print(f"ok: {len(subjects)} subjects, both tables pass their checks. nothing was processed")
        return 0
    pipeline.run(cfg, force=args.force)
    if not args.no_view:
        return cmd_view(args)
    return 0


def cmd_view(args) -> int:
    from mswm import view, viewer_export

    cfg = _config(args.config)
    view.serve(viewer_export.default_out(cfg), open_browser=not getattr(args, "no_browser", False))
    return 0


def cmd_demo(args) -> int:
    from mswm import demo, synthetic, view, viewer_export

    cfg = _config(args.config)
    if args.workers:
        cfg.run.workers = args.workers
    if args.permutations:
        cfg.tbss.permutations = args.permutations
    summary = demo.run_demo(cfg, Path(args.root), force=args.force)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=1, default=str))
    if not args.no_view:
        syn = synthetic.synthetic_config(cfg, synthetic.Layout(Path(args.root).resolve()))
        view.serve(viewer_export.default_out(syn))
    return 0


def cmd_view_demo(args) -> int:
    from mswm import synthetic, view, viewer_export

    cfg = _config(args.config)
    syn = synthetic.synthetic_config(cfg, synthetic.Layout(Path(args.root).resolve()))
    view.serve(viewer_export.default_out(syn))
    return 0


def cmd_fetch(args) -> int:
    from mswm import atlas

    atlas.paths(_config(args.config))
    print("reference images are in the cache")
    return 0


def cmd_templates(args) -> int:
    from mswm import schemas

    for path in schemas.write_templates(ROOT / "templates"):
        print(f"wrote {path}")
    return 0


def cmd_show_config(args) -> int:
    print(yaml.safe_dump(_config(args.config).as_dict(), sort_keys=False))
    return 0


def cmd_check_data(args) -> int:
    from mswm import datasafety

    return datasafety.run()


def cmd_publish_site(args) -> int:
    from mswm import site, synthetic, viewer_export

    cfg = _config(args.config)
    syn = synthetic.synthetic_config(cfg, synthetic.Layout(Path(args.root).resolve()))
    out = site.build(viewer_export.default_out(syn), ROOT / "site", args.subjects or site.DEFAULT_SUBJECTS)
    if args.push:
        site.push(out, args.remote)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python run.py", description=(
        "Lesion burden, white matter integrity and functional connectivity in MS-related OAB. "
        "With no command: run the pipeline on config.yaml and open the viewer."))
    p.add_argument("--version", action="version", version=f"mswm {__version__}")
    sub = p.add_subparsers(dest="command")

    def common(sp):
        sp.add_argument("-c", "--config", default=str(ROOT / "config.yaml"), help="the config file (default config.yaml)")
        return sp

    r = common(sub.add_parser("run", help="process every scan, run every test, write the summary, open the viewer"))
    r.add_argument("--dry-run", action="store_true", help="check the config and the inputs, then stop")
    r.add_argument("--force", action="store_true", help="redo every step instead of reusing finished ones")
    r.add_argument("--no-view", action="store_true", help="do not open the viewer at the end")
    r.add_argument("--workers", type=_workers, help="subjects processed at once, or auto (overrides run.workers)")
    r.set_defaults(func=cmd_run)

    v = common(sub.add_parser("view", help="open the viewer on the last run"))
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(func=cmd_view)

    d = common(sub.add_parser("demo", help="build the SYNTHETIC cohort from public scans and run everything on it"))
    d.add_argument("--root", default=str(ROOT / "demo"), help="where the demo lives (default demo/)")
    d.add_argument("--force", action="store_true")
    d.add_argument("--workers", type=_workers)
    d.add_argument("--permutations", type=int, help="TBSS permutations (default from the config)")
    d.add_argument("--no-view", action="store_true")
    d.set_defaults(func=cmd_demo)

    vd = common(sub.add_parser("view-demo", help="open the viewer on the synthetic demo"))
    vd.add_argument("--root", default=str(ROOT / "demo"))
    vd.set_defaults(func=cmd_view_demo)

    common(sub.add_parser("fetch", help="download the atlases and templates ahead of time")).set_defaults(func=cmd_fetch)
    common(sub.add_parser("show-config", help="print the config with every default filled in")).set_defaults(
        func=cmd_show_config)
    sub.add_parser("templates", help="write the empty table templates and the data dictionary").set_defaults(
        func=cmd_templates)
    sub.add_parser("check-data", help="check that no data file is tracked by git").set_defaults(func=cmd_check_data)

    s = common(sub.add_parser("publish-site", help="build the public demo site from the synthetic demo"))
    s.add_argument("--root", default=str(ROOT / "demo"))
    s.add_argument("--subjects", nargs="+", help="synthetic subjects to include")
    s.add_argument("--push", action="store_true", help="commit it as gh-pages and push")
    s.add_argument("--remote", default="origin")
    s.set_defaults(func=cmd_publish_site)
    return p


def main(argv=None) -> int:
    # a windows console cannot print every character the messages use
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parser().parse_args(argv)
    if args.command is None:
        args = parser().parse_args(["run", *(argv or sys.argv[1:])])
    try:
        return args.func(args)
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
