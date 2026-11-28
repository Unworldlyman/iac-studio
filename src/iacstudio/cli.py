"""Command-line interface. Every GUI action maps to one of these commands (locally or over SSH)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(path: str):
    from iacstudio.config import StudyConfig

    return StudyConfig.load(path)


def dataset_shape(cfg) -> tuple[int, int, dict]:
    """(input channels, classes, meta) without preprocessing the dataset."""
    if cfg.backbone.kind == "nnunetv2" and cfg.backbone.nnunet_model_dir:
        ds = json.loads((Path(cfg.backbone.nnunet_model_dir).expanduser() / "dataset.json").read_text())
        ch = ds.get("channel_names", ds.get("modality"))
        return len(ch), len(ds["labels"]), {"channel_names": list(ch.values()), "labels": ds["labels"]}
    from iacstudio.data.preprocess import list_dataset

    records, meta = list_dataset(cfg.dataset)
    groups = {r.group for r in records}
    return len(meta.channel_names), meta.num_classes, {"channel_names": meta.channel_names, "labels": meta.labels,
                                                       "cases": len(records), "patients": len(groups)}


def cmd_run(args) -> int:
    from iacstudio.engine.study import run_study

    cfg = _load(args.config)
    if args.device:
        cfg.runtime.device = args.device
    variants = args.variants.split(",") if args.variants else None
    stages = args.stages.split(",") if args.stages else None
    from iacstudio.engine.train import StudyCancelled
    from iacstudio.experimental import experimental_usage

    for msg in experimental_usage(cfg):
        print(f"WARNING: {msg}", file=sys.stderr)

    try:
        run_study(cfg, args.output, variants, stages, echo=not args.quiet)
    except StudyCancelled:
        print("study stopped (STOP file); run the same command again to resume", file=sys.stderr)
        return 3
    return 0


def cmd_prepare(args) -> int:
    from iacstudio.data.preprocess import prepare_dataset

    cfg = _load(args.config)
    out = Path(args.output or cfg.output_dir).expanduser()
    cache = Path(cfg.dataset.cache_dir).expanduser() if cfg.dataset.cache_dir else out / "cache"
    index = prepare_dataset(cfg.dataset, cfg.split, cache)
    print(json.dumps({"index": str(index.root), **index.summary()}, indent=2))
    return 0


def cmd_inspect(args) -> int:
    import torch

    from iacstudio.config import SkipAssignment
    from iacstudio.engine.assembly import build_backbone, inner_channels

    cfg = _load(args.config)
    result: dict = {}
    try:
        cin, ncls, meta = dataset_shape(cfg)
        result["dataset"] = meta
    except Exception as exc:  # dataset may not be reachable from this host
        cin, ncls = args.channels, args.classes
        result["dataset_error"] = str(exc)
    with torch.device("meta"):
        model = build_backbone(cfg, cin, ncls, load_weights=False, pretrained_encoder=False)
    skips = []
    for sp in model.skip_points():
        d = sp.to_dict()
        d["spatial_at_patch"] = list(sp.spatial_shape(tuple(cfg.dataset.patch_size)))
        d["default_inner_channels"] = inner_channels(cfg, SkipAssignment(), sp)
        skips.append(d)
    result.update({"backbone": model.describe(), "in_channels": cin, "num_classes": ncls, "skips": skips,
                   "input_divisor": list(model.input_divisor),
                   "parameters": int(sum(p.numel() for p in model.parameters()))})
    print(json.dumps(result, indent=2, default=str))
    return 0


def cmd_estimate(args) -> int:
    from iacstudio.cost import estimate, probe

    cfg = _load(args.config)
    try:
        cin, ncls, _ = dataset_shape(cfg)
    except Exception:
        cin, ncls = args.channels, args.classes
    variants = [args.variant] if args.variant else [v.name for v in cfg.variants if v.enabled]
    stages = ["reference", "search", "train", "eval"] if args.stage == "all" else [args.stage]
    out = []
    reference_done = False
    from iacstudio.config import VariantConfig

    for vn in variants or ["reference"]:
        v = cfg.variant(vn) if variants else VariantConfig(name="reference")
        for st in (stages if variants else ["reference"]):
            if st == "reference":  # shared by all variants
                if reference_done:
                    continue
                reference_done = True
            if st == "search" and not (v.default.method.is_search or any(o.method.is_search for o in v.skips)):
                continue
            e = estimate(cfg, v, st, cin, ncls).to_dict()
            if args.probe and st != "eval":
                e["measured"] = probe(cfg, v, st, cin, ncls, steps=args.probe_steps, device=args.device or "cuda")
            out.append(e)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        for e in out:
            line = (f"{e['variant']:<20} {e['stage']:<9} batch={e['batch_size']:<3} peak~{e['peak_mb']:9.0f} MB "
                    f"(act {e['activation_mb']:8.0f} MB) params={e['params_total'] / 1e6:7.2f}M "
                    f"trainable={e['params_trainable'] / 1e6:7.3f}M GFLOP/batch={e['flops_forward'] / 1e9:9.1f}")
            if e.get("measured"):
                m = e["measured"]
                line += f" | measured: {m.get('peak_reserved_mb', float('nan')):.0f} MB, {m.get('seconds_per_iteration', float('nan')):.3f} s/it" if m.get("ok") else f" | probe: {m.get('error')}"
            print(line)
            for n in e["notes"]:
                print(f"{'':<31}note: {n}")
    return 0


def cmd_doctor(args) -> int:
    import torch

    from iacstudio.engine.common import environment_info

    info = environment_info()
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            gpus.append({"index": i, "name": torch.cuda.get_device_name(i), "free_mb": free / 2**20, "total_mb": total / 2**20})
    info["gpus"] = gpus
    optional = {}
    for mod in ("segmentation_models_pytorch", "dynamic_network_architectures", "PySide6", "pyqtgraph", "blosc2"):
        try:
            m = __import__(mod)
            optional[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            optional[mod] = None
        except Exception as exc:  # noqa: BLE001  (installed but broken, e.g. mismatched torch / torchvision)
            optional[mod] = f"BROKEN: {type(exc).__name__}: {exc}"
    info["optional_packages"] = optional
    rc_broken = 1 if any(isinstance(v, str) and v.startswith("BROKEN") for v in optional.values()) else 0
    from iacstudio.site import site_path

    info["site_configuration"] = str(site_path()) if site_path().exists() else None
    rc = 0
    if args.tf:
        from iacstudio.config import StudyConfig
        from iacstudio.site import apply_site_defaults
        from iacstudio.tf_bridge.runner import probe_tf_environment

        cfg = StudyConfig.model_validate({"backend": {"engine": "tensorflow"},
                                          "cell": {"partial_channels": 4, "beta_normalization": "capped_tan"}})
        apply_site_defaults(cfg)
        tf_info = probe_tf_environment(cfg)
        info["tensorflow_backend"] = tf_info
        rc = 1 if ("error" in tf_info or not (tf_info.get("search_network_build") or {}).get("ok")) else 0
        frozen = tf_info.get("backbone_freeze") or {}
        if "error" not in tf_info and not all(
                frozen.get(s, {}).get("trainable", -1) == frozen.get(s, {}).get("trainable_cell") for s in ("search", "train")):
            rc = 1  # with freeze_u_net only the cell weights may be trainable
    print(json.dumps(info, indent=2) if args.json else "\n".join(f"{k}: {v}" for k, v in info.items()))
    return rc or rc_broken


def cmd_summarize(args) -> int:
    from iacstudio.config import StudyConfig
    from iacstudio.engine.study import summarize_study

    out = Path(args.output_dir)
    cfg = StudyConfig.load(out / "study.yaml")
    print(json.dumps(summarize_study(cfg, out)["aggregate"], indent=2))
    return 0


def cmd_tf_check(args) -> int:
    from iacstudio.site import apply_site_defaults
    from iacstudio.tf_bridge.plan import build_plan

    cfg = apply_site_defaults(_load(args.config))
    plan = build_plan(cfg)
    result = plan.to_dict()
    if args.probe:
        from iacstudio.tf_bridge.runner import probe_tf_environment

        result["tensorflow_environment"] = probe_tf_environment(cfg)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    if args.probe:
        print("TF environment:", json.dumps(result["tensorflow_environment"]))
    print(f"TensorFlow backend: dataset {plan.dataset_name}, {plan.dim}D, variants "
          f"{[v.name + ' -> ' + v.tf_name for v in plan.variants]}")
    print(plan.format())
    return 1 if plan.errors else 0


def cmd_setup_host(args) -> int:
    from iacstudio.executors import load_profiles, make_executor
    from iacstudio.executors.setup import run_setup

    profile = next((p for p in load_profiles() if p.name == args.host), None)
    if profile is None:
        print(f"unknown execution host {args.host!r}; define it in the GUI (Settings > Execution hosts)", file=sys.stderr)
        return 2
    opts = (["--with-tf"] if args.with_tf else []) + (["--gui"] if args.gui else []) + (args.extra or [])
    if not args.yes:
        rc = run_setup(make_executor(profile), opts + ["--dry-run"], print)
        if rc != 0 or input("Proceed? [y/N] ").strip().lower() != "y":
            return rc or 1
    return run_setup(make_executor(profile), opts + ["--yes"], print, update_profile=True)


def cmd_compare(args) -> int:
    from iacstudio.compare import compare_studies, format_comparison

    result = compare_studies(args.folders)
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2) if args.json else format_comparison(result))
    return 0


def cmd_init(args) -> int:
    from importlib import resources

    src = resources.files("iacstudio") / "presets" / f"{args.preset}.yaml"
    if not src.is_file():
        names = sorted(p.name[:-5] for p in (resources.files("iacstudio") / "presets").iterdir() if p.name.endswith(".yaml"))
        print(f"Unknown preset {args.preset!r}. Available: {', '.join(names)}", file=sys.stderr)
        return 2
    Path(args.output).write_text(src.read_text())
    print(f"wrote {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="iacstudio", description="IAC / IAC-LTH study toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a study (resumable)")
    r.add_argument("config")
    r.add_argument("--output", help="output directory (default: config output_dir)")
    r.add_argument("--variants", help="comma-separated subset of variants")
    r.add_argument("--stages", help="comma-separated subset of preprocess,reference,search,train,eval")
    r.add_argument("--device")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_run)

    pr = sub.add_parser("prepare", help="build the preprocessing cache and split")
    pr.add_argument("config")
    pr.add_argument("--output")
    pr.set_defaults(func=cmd_prepare)

    i = sub.add_parser("inspect", help="list skip connections of the configured backbone")
    i.add_argument("config")
    i.add_argument("--channels", type=int, default=1, help="fallback when the dataset is not reachable")
    i.add_argument("--classes", type=int, default=2)
    i.set_defaults(func=cmd_inspect)

    e = sub.add_parser("estimate", help="estimate parameters, FLOPs and GPU memory of every stage")
    e.add_argument("config")
    e.add_argument("--variant")
    e.add_argument("--stage", default="all", choices=["all", "reference", "search", "train", "eval"])
    e.add_argument("--probe", action="store_true", help="also measure on the CUDA device")
    e.add_argument("--probe-steps", type=int, default=3)
    e.add_argument("--device")
    e.add_argument("--channels", type=int, default=1)
    e.add_argument("--classes", type=int, default=2)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_estimate)

    d = sub.add_parser("doctor", help="report software and GPU environment")
    d.add_argument("--json", action="store_true")
    d.add_argument("--tf", action="store_true", help="also check the TensorFlow backend of the site configuration")
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("summarize", help="recompute summary.json of a study directory")
    s.add_argument("output_dir")
    s.set_defaults(func=cmd_summarize)

    sh = sub.add_parser("setup-host", help="install IAC Studio (and optionally the TF backend) on an execution host")
    sh.add_argument("host", help="execution host profile name (local or an SSH host from the GUI)")
    sh.add_argument("--with-tf", action="store_true", help="also set up the TensorFlow backend")
    sh.add_argument("--gui", action="store_true", help="also install the desktop application on that host")
    sh.add_argument("--yes", action="store_true", help="do not show the plan / ask for confirmation")
    sh.add_argument("extra", nargs="*", help="further options of scripts/setup_host.sh (after --)")
    sh.set_defaults(func=cmd_setup_host)

    t = sub.add_parser("tf-check", help="compatibility report of a study with the TensorFlow backend")
    t.add_argument("config")
    t.add_argument("--json", action="store_true")
    t.add_argument("--probe", action="store_true", help="also start the TF interpreter on this host")
    t.set_defaults(func=cmd_tf_check)

    c = sub.add_parser("compare", help="compare study folders (e.g. PyTorch vs TensorFlow backend)")
    c.add_argument("folders", nargs="+")
    c.add_argument("--json", action="store_true")
    c.add_argument("--save", help="write the comparison as JSON")
    c.set_defaults(func=cmd_compare)

    n = sub.add_parser("init", help="write a preset study configuration")
    n.add_argument("preset")
    n.add_argument("output")
    n.set_defaults(func=cmd_init)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
