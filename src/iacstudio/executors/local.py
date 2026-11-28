"""Run studies as detached processes on this machine."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from iacstudio.config import StudyConfig
from iacstudio.executors.base import Executor, RunHandle


class LocalExecutor(Executor):
    def _python(self) -> list[str]:
        return self.profile.python.split() if self.profile.python else [sys.executable]

    def _env(self) -> dict:
        env = dict(os.environ)
        env.update(self.profile.env)
        return env

    def call(self, args: list[str], config: StudyConfig | None = None, timeout: float = 600) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            if config is not None:
                path = Path(tmp) / "study.yaml"
                config.save(path)
                args = [str(path) if a == "{config}" else a for a in args]
            proc = subprocess.run([*self._python(), "-m", "iacstudio", *args], capture_output=True, text=True,
                                  timeout=timeout, env=self._env())
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-4000:] or f"iacstudio {' '.join(args)} failed")
        return proc.stdout

    def submit(self, cfg: StudyConfig, run_name: str) -> RunHandle:
        out = Path(self.run_dir(run_name)).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "STOP").unlink(missing_ok=True)
        cfg = cfg.model_copy(deep=True)
        cfg.output_dir = str(out)
        cfg.save(out / "study.yaml")
        log = open(out / "run.log", "ab")
        proc = subprocess.Popen([*self._python(), "-m", "iacstudio", "run", str(out / "study.yaml"), "--output", str(out),
                                 "--quiet"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=self._env())
        return RunHandle(uuid.uuid4().hex[:12], self.profile.name, str(out), proc.pid, study_name=cfg.name)

    def follow(self, handle: RunHandle, on_event: Callable[[dict], None], should_stop: Callable[[], bool]) -> None:
        path = Path(handle.output_dir) / "events.jsonl"
        pos, buf = 0, ""
        while not should_stop():
            running = self.is_running(handle)
            if path.exists():
                with path.open() as fh:
                    fh.seek(pos)
                    buf += fh.read()
                    pos = fh.tell()
                *lines, buf = buf.split("\n")
                for line in lines:
                    if line.strip():
                        try:
                            on_event(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            if not running:
                return  # all events written before the process ended have been delivered
            time.sleep(0.5)

    def cancel(self, handle: RunHandle, force: bool = False) -> None:
        Path(handle.output_dir, "STOP").touch()
        if force and handle.pid:
            try:
                os.killpg(handle.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def is_running(self, handle: RunHandle) -> bool:
        if not handle.pid:
            return False
        try:
            os.kill(handle.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        try:  # reap our own child if it finished
            pid, _ = os.waitpid(handle.pid, os.WNOHANG)
            return pid == 0
        except ChildProcessError:
            stat = Path(f"/proc/{handle.pid}/stat")
            return not stat.exists() or " Z " not in stat.read_text()

    def fetch(self, handle: RunHandle, destination: Path, include_checkpoints: bool = False) -> Path:
        src = Path(handle.output_dir)
        if destination.resolve() == src.resolve():
            return src
        ignore = None if include_checkpoints else shutil.ignore_patterns("*.pt", "cache")
        shutil.copytree(src, destination, dirs_exist_ok=True, ignore=ignore)
        return destination

