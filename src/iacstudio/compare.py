"""Side-by-side comparison of study folders (e.g. the PyTorch and the TensorFlow backend of the same study).

For every variant name present in several folders the comparison reports the mean Dice / HD95 of each folder and the
paired patient-level difference against the first folder on the patients common to both (bootstrap 95% CI), together
with the number of common patients, so that differences of the test split are visible.
"""

from __future__ import annotations

import json
from pathlib import Path

from iacstudio.engine.evaluate import paired_patient_deltas


def _summary(folder: Path) -> dict:
    p = folder / "summary.json"
    if not p.exists():
        from iacstudio.config import StudyConfig
        from iacstudio.engine.study import summarize_study

        return summarize_study(StudyConfig.load(folder / "study.yaml"), folder)
    s = json.loads(p.read_text())
    if "backend" not in s and (folder / "study.yaml").exists():
        import yaml

        s["backend"] = ((yaml.safe_load((folder / "study.yaml").read_text()) or {}).get("backend") or {}).get("engine", "pytorch")
    return s


def per_case_file(folder: Path, variant: str) -> Path | None:
    """Per-patient results of a variant averaged over seeds (reference: its single evaluation)."""
    if variant == "reference":
        p = folder / "reference" / "eval" / "per_case.csv"
        return p if p.exists() else None
    p = folder / "summary_cache" / f"{variant}_mean_per_case.csv"
    if p.exists():
        return p
    seeds = sorted(folder.glob(f"seed_*/{variant}/eval/per_case.csv"))
    return seeds[0] if len(seeds) == 1 else None


def compare_studies(folders: list[str | Path]) -> dict:
    folders = [Path(f).expanduser() for f in folders]
    studies = []
    for f in folders:
        s = _summary(f)
        studies.append({"folder": str(f), "backend": s.get("backend", "pytorch"), "study": s.get("study"),
                        "aggregate": s.get("aggregate", {})})
    names = list(dict.fromkeys(n for s in studies for n in s["aggregate"]))
    rows = []
    for name in names:
        entry = {"variant": name, "by_study": []}
        base_cases = per_case_file(folders[0], name)
        for i, (f, s) in enumerate(zip(folders, studies)):
            a = s["aggregate"].get(name)
            if a is None:
                entry["by_study"].append(None)
                continue
            item = {"backend": s["backend"], "dice": a.get("dice"), "hd95": a.get("hd95"),
                    "search_epochs": a.get("search_epochs"), "search_time_s": a.get("search_time_s")}
            cases = per_case_file(f, name)
            if i > 0 and base_cases and cases:
                item["paired_vs_first"] = {"dice": paired_patient_deltas(base_cases, cases, "dice"),
                                           "hd95": paired_patient_deltas(base_cases, cases, "hd95")}
            entry["by_study"].append(item)
        rows.append(entry)
    return {"studies": studies, "rows": rows}


def format_comparison(result: dict) -> str:
    studies = result["studies"]
    head = [f"[{i}] {s['backend']:<10} {s['folder']}" for i, s in enumerate(studies)]
    lines = head + [""]
    hdr = f"{'variant':<22}" + "".join(f"{'[' + str(i) + '] Dice':>14}{'HD95':>9}" for i in range(len(studies)))
    hdr += "   paired vs [0]: ΔDice [95% CI] (n patients)"
    lines.append(hdr)

    def fmt(d, f="{:.4f}"):
        if not d or d.get("mean") is None:
            return "-"
        return f.format(d["mean"]) + (f"±{f.format(d['std'])}" if d.get("n", 1) > 1 else "")

    for r in result["rows"]:
        line = f"{r['variant']:<22}"
        deltas = []
        for i, item in enumerate(r["by_study"]):
            line += f"{fmt(item and item['dice']):>14}{fmt(item and item['hd95'], '{:.2f}'):>9}"
            p = (item or {}).get("paired_vs_first", {}).get("dice")
            if p and p.get("mean_delta") is not None:
                lo, hi = p["ci95"]
                pw = f", p={p['wilcoxon_p']:.3g}" if p.get("wilcoxon_p") is not None else ""
                deltas.append(f"[{i}] {p['mean_delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={p['n']}{pw})")
        lines.append(line + ("   " + "; ".join(deltas) if deltas else ""))
    return "\n".join(lines)
