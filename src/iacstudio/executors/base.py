"""Executor interface, profiles and the local registry of submitted runs."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from iacstudio.config import StudyConfig


def config_home() -> Path:
    base = os.environ.get("IACSTUDIO_CONFIG_HOME") or os.path.join(os.environ.get("XDG_CONFIG_HOME", "~/.config"), "iacstudio")
    p = Path(base).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class ExecutorProfile:
    name: str = "local"
    kind: str = "local"  # local | ssh
    python: str = ""  # interpreter command on the execution host (default: current interpreter / "python3")
    workdir: str = "~/iacstudio-runs"  # where study output directories are created
    host: str = ""  # ssh: host or alias from ~/.ssh/config (user@host also accepted)
    port: int | None = None
    identity_file: str | None = None
    ssh_options: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)  # e.g. {"CUDA_VISIBLE_DEVICES": "0"}

    def to_dict(self) -> dict:
        return asdict(self)


def load_profiles() -> list[ExecutorProfile]:
    path = config_home() / "executors.json"
    profiles = [ExecutorProfile()]
    if path.exists():
        for d in json.loads(path.read_text()):
            p = ExecutorProfile(**d)
            if p.name == "local":
                profiles[0] = p
            else:
                profiles.append(p)
    return profiles


def save_profiles(profiles: list[ExecutorProfile]) -> None:
    (config_home() / "executors.json").write_text(json.dumps([p.to_dict() for p in profiles], indent=2))


@dataclass
class RunHandle:
    run_id: str
    executor: str  # profile name
    output_dir: str  # on the execution host
    pid: int | None = None
    submitted: float = field(default_factory=time.time)
    study_name: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class RunRegistry:
    """Persist submitted runs so the GUI can re-attach after a restart."""

    def __init__(self, path: Path | None = None):
        self.path = path or config_home() / "runs.json"

    def all(self) -> list[RunHandle]:
        if not self.path.exists():
            return []
        return [RunHandle(**d) for d in json.loads(self.path.read_text())]

    def add(self, handle: RunHandle) -> None:
        runs = [r for r in self.all() if r.run_id != handle.run_id] + [handle]
        self.path.write_text(json.dumps([r.to_dict() for r in runs], indent=2))

    def remove(self, run_id: str) -> None:
        self.path.write_text(json.dumps([r.to_dict() for r in self.all() if r.run_id != run_id], indent=2))


class Executor(ABC):
    def __init__(self, profile: ExecutorProfile):
        self.profile = profile

    # -- synchronous CLI calls -------------------------------------------------------------------
    @abstractmethod
    def call(self, args: list[str], config: StudyConfig | None = None, timeout: float = 600) -> str:
        """Run ``python -m iacstudio <args>`` on the execution host; ``{config}`` in args is replaced by a config path."""

    def call_json(self, args: list[str], config: StudyConfig | None = None, timeout: float = 600):
        out = self.call(args, config, timeout)
        start = min([i for i in (out.find("{"), out.find("[")) if i >= 0], default=0)
        return json.loads(out[start:])

    def doctor(self) -> dict:
        return self.call_json(["doctor", "--json"], timeout=120)

    def inspect(self, cfg: StudyConfig) -> dict:
        return self.call_json(["inspect", "{config}"], cfg, timeout=300)

    def estimate(self, cfg: StudyConfig, probe: bool = False, channels: int = 1, classes: int = 2) -> list[dict]:
        args = ["estimate", "{config}", "--json", "--channels", str(channels), "--classes", str(classes)]
        if probe:
            args.append("--probe")
        return self.call_json(args, cfg, timeout=1800 if probe else 300)

    def tf_check(self, cfg: StudyConfig, probe: bool = True) -> dict:
        return self.call_json(["tf-check", "{config}", "--json"] + (["--probe"] if probe else []), cfg, timeout=600)

    # -- asynchronous runs -------------------------------------------------------------------------
    @abstractmethod
    def submit(self, cfg: StudyConfig, run_name: str) -> RunHandle: ...

    @abstractmethod
    def follow(self, handle: RunHandle, on_event: Callable[[dict], None], should_stop: Callable[[], bool]) -> None:
        """Stream events of a run (blocking; call from a worker thread)."""

    @abstractmethod
    def cancel(self, handle: RunHandle, force: bool = False) -> None: ...

    @abstractmethod
    def is_running(self, handle: RunHandle) -> bool: ...

    @abstractmethod
    def fetch(self, handle: RunHandle, destination: Path, include_checkpoints: bool = False) -> Path: ...

    def run_dir(self, run_name: str) -> str:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in run_name)
        return f"{self.profile.workdir.rstrip('/')}/{safe}"
