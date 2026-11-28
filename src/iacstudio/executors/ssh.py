"""Run studies on a remote GPU server over SSH (OpenSSH client; keys / agent / ~/.ssh/config are used).

Requirements on the server: the ``iacstudio`` package installed in the interpreter given by the profile
(``python``, e.g. ``/opt/venvs/iacstudio/bin/python`` or ``conda run -n iacstudio python``). Dataset and
weight paths in the study configuration refer to the server file system.

The study runs detached (``nohup setsid``) so it survives a closed laptop or a lost connection; the GUI
re-attaches by tailing ``events.jsonl``. Cancellation is graceful: a ``STOP`` file is created and the
engine stops at the next training step (checkpoints are kept, so the study can be resumed).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from iacstudio.config import StudyConfig
from iacstudio.executors.base import Executor, RunHandle


class SSHExecutor(Executor):
    follow_retries = 30  # reconnects of follow() while the remote study is still running

    def _ssh_base(self) -> list[str]:
        p = self.profile
        if not p.host:
            raise ValueError(f"SSH profile {p.name!r} has no host")
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15"]
        if p.port:
            cmd += ["-p", str(p.port)]
        if p.identity_file:
            cmd += ["-i", str(Path(p.identity_file).expanduser())]
        cmd += list(p.ssh_options)
        return [*cmd, p.host]

    def _python(self) -> str:
        return self.profile.python or "python3"

    def _env_prefix(self) -> str:
        if not self.profile.env:
            return ""
        return "env " + " ".join(f"{k}={shlex.quote(v)}" for k, v in self.profile.env.items()) + " "

    def _remote_path(self, path: str) -> str:
        """Quote a path while keeping a leading ~ expandable by the remote shell."""
        if path.startswith("~/"):
            return '"$HOME"/' + shlex.quote(path[2:])
        return shlex.quote(path)

    def shell(self, command: str, timeout: float = 120, input_text: str | None = None) -> str:
        full = [*self._ssh_base(), f"bash -lc {shlex.quote(command)}"]
        proc = subprocess.run(full, capture_output=True, text=True, timeout=timeout, input=input_text)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-4000:] or f"ssh command failed: {command}")
        return proc.stdout

    def _upload_config(self, cfg: StudyConfig, remote_path: str) -> None:
        parent = remote_path.rsplit("/", 1)[0]
        self.shell(f"mkdir -p {self._remote_path(parent)} && cat > {self._remote_path(remote_path)}",
                   input_text=cfg.dump_yaml())

    def call(self, args: list[str], config: StudyConfig | None = None, timeout: float = 600) -> str:
        tmp = None
        if config is not None:
            tmp = f"{self.profile.workdir.rstrip('/')}/.tmp/{uuid.uuid4().hex}.yaml"
            self._upload_config(config, tmp)
        quoted = " ".join(self._remote_path(tmp) if a == "{config}" else shlex.quote(a) for a in args)
        cmd = f"{self._env_prefix()}{self._python()} -m iacstudio {quoted}"
        try:
            return self.shell(cmd, timeout=timeout)
        finally:
            if tmp:
                try:
                    self.shell(f"rm -f {self._remote_path(tmp)}", timeout=30)
                except Exception:
                    pass

    def submit(self, cfg: StudyConfig, run_name: str) -> RunHandle:
        out = self.run_dir(run_name)
        cfg = cfg.model_copy(deep=True)
        cfg.output_dir = out
        q = self._remote_path(out)
        self._upload_config(cfg, f"{out}/study.yaml")
        # Separate statements: with "a && b && c &" the whole list would run in a background subshell whose output is not
        # redirected, which keeps the SSH channel open until the study ends and makes $! the subshell's PID.
        cmd = (f"cd {q} || exit 1; rm -f STOP; nohup setsid {self._env_prefix()}{self._python()} -m iacstudio run "
               f"study.yaml --output . --quiet > run.log 2>&1 < /dev/null & echo $!")
        pid = int(self.shell(cmd).strip().splitlines()[-1])
        return RunHandle(uuid.uuid4().hex[:12], self.profile.name, out, pid, study_name=cfg.name)

    def follow(self, handle: RunHandle, on_event: Callable[[dict], None], should_stop: Callable[[], bool]) -> None:
        path = self._remote_path(f"{handle.output_dir}/events.jsonl")
        pid = int(handle.pid or 0)
        seen = 0  # complete lines delivered so far; a reconnect resumes after them
        failures = 0
        while True:
            # tail exits on its own once the study process has finished (--pid)
            remote = (f"touch {path} && tail -n +{seen + 1} --pid={pid} -F {path}" if pid
                      else f"tail -n +{seen + 1} {path}")
            proc = subprocess.Popen([*self._ssh_base(), f"bash -lc {shlex.quote(remote)}"], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True, bufsize=1)
            stopped = False
            try:
                for line in proc.stdout:
                    if should_stop():
                        stopped = True
                        break
                    if not line.endswith("\n"):  # partial line of a dropped connection: re-read it
                        break
                    seen += 1
                    failures = 0
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        on_event(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            finally:
                proc.terminate()
                proc.wait()
            if stopped or not pid or should_stop():
                return
            # the stream ended: either the study finished or the SSH connection dropped while it is still running
            try:
                if not self.is_running(handle):
                    return
            except (RuntimeError, OSError, subprocess.TimeoutExpired):
                pass  # host unreachable for the moment: retry
            failures += 1
            if failures > self.follow_retries:
                raise RuntimeError(f"lost the connection to {self.profile.host} while the study is running "
                                   f"(pid {pid}); re-attach later, the study continues on the server")
            time.sleep(min(60, 5 * failures))

    def cancel(self, handle: RunHandle, force: bool = False) -> None:
        cmd = f"touch {self._remote_path(handle.output_dir + '/STOP')}"
        if force and handle.pid:
            cmd += f"; kill -TERM -- -{int(handle.pid)} 2>/dev/null || kill -TERM {int(handle.pid)} 2>/dev/null || true"
        self.shell(cmd)

    def is_running(self, handle: RunHandle) -> bool:
        if not handle.pid:
            return False
        out = self.shell(f"kill -0 {int(handle.pid)} 2>/dev/null && echo running || echo stopped")
        return out.strip().endswith("running")

    def fetch(self, handle: RunHandle, destination: Path, include_checkpoints: bool = False) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        p = self.profile
        ssh_cmd = " ".join(shlex.quote(c) for c in self._ssh_base()[:-1])
        excludes = [] if include_checkpoints else [
            "--exclude", "*.pt", "--exclude", "*.h5", "--exclude", "cache/",  # checkpoints (PyTorch, TF backend)
            "--exclude", "tensorflow/tfrecords/", "--exclude", "tensorflow/work/"]  # data / scratch of the TF backend
        remote = handle.output_dir.replace("~/", "", 1) if handle.output_dir.startswith("~/") else handle.output_dir
        cmd = ["rsync", "-az", *excludes, "-e", ssh_cmd, f"{p.host}:{remote.rstrip('/')}/", f"{destination}/"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-2000:])
        return destination
