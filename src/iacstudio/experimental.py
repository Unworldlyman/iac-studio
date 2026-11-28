"""Methods that are implemented but not yet validated in a peer-reviewed publication.

They stay available in study files and on the command line (with a warning), and are hidden in the desktop
application unless *Settings ▸ Show experimental methods* is enabled (or ``IACSTUDIO_EXPERIMENTAL=1``).
"""

from __future__ import annotations

import json
import os

from iacstudio.config import CellMethod, StudyConfig

EXPERIMENTAL_METHODS: dict[CellMethod, str] = {
    CellMethod.IAC_LTH: "IAC-LTH is experimental: described in a preprint (arXiv:2604.14849) and not yet validated in "
                        "a peer-reviewed publication.",
}


def _settings_path():
    from iacstudio.executors.base import config_home

    return config_home() / "settings.json"


def experimental_enabled() -> bool:
    env = os.environ.get("IACSTUDIO_EXPERIMENTAL")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    try:
        return bool(json.loads(_settings_path().read_text()).get("experimental_methods", False))
    except (OSError, ValueError):
        return False


def set_experimental_enabled(value: bool) -> None:
    p = _settings_path()
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        data = {}
    data["experimental_methods"] = bool(value)
    p.write_text(json.dumps(data, indent=2))


def experimental_usage(cfg: StudyConfig) -> list[str]:
    """Messages for every enabled variant that uses an experimental method (directly or as a genotype source)."""
    out = []
    for v in cfg.variants:
        if not v.enabled:
            continue
        uses = set()
        for a in [v.default, *v.skips]:
            if a.method in EXPERIMENTAL_METHODS:
                uses.add(a.method)
            for ref in (a.genotype, a.source):
                if ref and "@epoch=stop:" in ref:
                    uses.add(CellMethod.IAC_LTH)  # truncation at the IAC-LTH stopping epoch
        for m in sorted(uses, key=lambda m: m.value):
            out.append(f"variant {v.name!r}: {EXPERIMENTAL_METHODS[m]}")
    return out
