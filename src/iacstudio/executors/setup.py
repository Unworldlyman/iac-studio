"""Run ``scripts/setup_host.sh`` on an execution host (this computer or an SSH server).

For SSH hosts the source tree of this installation is copied with rsync to ``~/.cache/iacstudio/src`` on the server
and installed from there, so a host can be prepared before the repository is published or without network access to
it. After a successful run the interpreter reported by the script is stored in the execution host profile.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path

from iacstudio.executors.base import Executor, load_profiles, save_profiles

REMOTE_SRC = "~/.cache/iacstudio/src"
_EXCLUDES = [".venv", ".git", "__pycache__", "*.egg-info", ".pytest_cache", ".ruff_cache", "runs", "build", "dist"]


def source_tree() -> Path:
    import iacstudio

    root = Path(iacstudio.__file__).resolve().parents[2]
    if not (root / "pyproject.toml").exists() or not (root / "scripts" / "setup_host.sh").exists():
        raise FileNotFoundError("setup-host needs an iacstudio source checkout (pyproject.toml, scripts/setup_host.sh); "
                                "on a server without it run scripts/setup_host.sh from a clone of the repository")
    return root


def _stream(cmd: list[str], on_line: Callable[[str], None]) -> tuple[int, list[str]]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        lines.append(line)
        on_line(line)
    return proc.wait(), lines


def run_setup(executor: Executor, options: list[str], on_line: Callable[[str], None], update_profile: bool = False) -> int:
    root = source_tree()
    p = executor.profile
    if p.kind == "local":
        rc, lines = _stream(["bash", str(root / "scripts" / "setup_host.sh"), *options], on_line)
    else:
        ssh = executor._ssh_base()  # noqa: SLF001
        on_line(f"==> copying the iacstudio source to {p.host}:{REMOTE_SRC}")
        executor.shell(f"mkdir -p {executor._remote_path(REMOTE_SRC)}", timeout=60)  # noqa: SLF001
        excl = [a for e in _EXCLUDES for a in ("--exclude", e)]
        rsync = ["rsync", "-az", "--delete", *excl, "-e", " ".join(shlex.quote(c) for c in ssh[:-1]),
                 f"{root}/", f"{p.host}:{REMOTE_SRC.replace('~/', '', 1)}/"]
        rc, _ = _stream(rsync, on_line)
        if rc != 0:
            return rc
        script = f"bash {REMOTE_SRC}/scripts/setup_host.sh --source {REMOTE_SRC} " + " ".join(shlex.quote(o) for o in options)
        script = script.replace("~/", "$HOME/")
        rc, lines = _stream([*ssh, f"bash -lc {shlex.quote(script)}"], on_line)
    if rc == 0 and update_profile:
        python = next((ln.split("=", 1)[1] for ln in lines if ln.startswith("IACSTUDIO_PYTHON=")), None)
        if python:
            profiles = load_profiles()
            for q in profiles:
                if q.name == p.name:
                    q.python = python
            save_profiles(profiles)
            p.python = python
            on_line(f"==> execution host {p.name!r} now uses {python}")
    return rc
