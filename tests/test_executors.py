"""Executor tests. The SSH executor is exercised end-to-end with a fake ``ssh`` binary that runs the remote
command locally, so command construction, quoting, config upload, detached start and event streaming are
tested without a server."""

import os
import stat
import subprocess
import sys
import threading
import time
from importlib import resources
from pathlib import Path

import pytest

from iacstudio.config import StudyConfig
from iacstudio.executors import ExecutorProfile, LocalExecutor, SSHExecutor

FAKE_SSH = """#!/usr/bin/env bash
# fake ssh: drop options and the host, run the command locally
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|-p|-i) shift 2;;
    -*) shift;;
    *) shift; break;;
  esac
done
cd "$HOME" && exec bash -c "$*"  # like a real ssh session: start in the remote home
"""


def _tiny_cfg() -> StudyConfig:
    cfg = StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml")
    cfg.runtime.device = "cpu"
    cfg.dataset.synthetic_cases = 6
    cfg.variants = [cfg.variant("iac-lth")]  # experimental, disabled in the preset
    cfg.variants[0].enabled = True
    cfg.search.lth_max_epochs = 3
    cfg.reference.epochs = 1
    cfg.train.epochs = 1
    cfg.evaluation.hd95 = False
    return cfg


@pytest.fixture()
def fake_ssh(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    return tmp_path


def _collect(executor, handle, timeout=600):
    events = []
    t = threading.Thread(target=executor.follow, args=(handle, events.append, lambda: False), daemon=True)
    t.start()
    t.join(timeout)
    return events


def test_local_executor_runs_and_streams(tmp_path):
    ex = LocalExecutor(ExecutorProfile(workdir=str(tmp_path / "runs")))
    info = ex.doctor()
    assert "torch" in info
    insp = ex.inspect(_tiny_cfg())
    assert len(insp["skips"]) == 3 and insp["num_classes"] == 3
    handle = ex.submit(_tiny_cfg(), "local run")
    events = _collect(ex, handle)
    types = [e["type"] for e in events]
    assert types[0] == "study_start" and types[-1] == "study_end" and events[-1]["status"] == "completed"
    assert not ex.is_running(handle)
    dest = ex.fetch(handle, tmp_path / "copy")
    assert (dest / "summary.json").exists() and not list(dest.rglob("*.pt"))


@pytest.mark.skipif(sys.platform != "linux", reason="uses bash/tail --pid")
def test_ssh_executor_with_fake_ssh(fake_ssh):
    ex = SSHExecutor(ExecutorProfile(name="gpu", kind="ssh", host="gpu-server", python=sys.executable,
                                     workdir="~/iacstudio runs", env={"IACSTUDIO_TEST": "1"}))
    assert "torch" in ex.doctor()
    est = ex.estimate(_tiny_cfg(), channels=1, classes=3)
    assert {e["stage"] for e in est} == {"reference", "search", "train", "eval"}
    t0 = time.time()
    handle = ex.submit(_tiny_cfg(), "ssh/run 1")
    # submit must return while the study is still running (the SSH channel must not be held by the study)
    assert time.time() - t0 < 5 and ex.is_running(handle)
    assert handle.output_dir == "~/iacstudio runs/ssh_run_1"
    events = _collect(ex, handle)
    assert events and events[-1]["type"] == "study_end" and events[-1]["status"] == "completed"
    time.sleep(0.2)
    assert not ex.is_running(handle)
    remote_dir = Path(os.environ["HOME"]) / "iacstudio runs" / "ssh_run_1"
    assert (remote_dir / "summary.json").exists()
    if os.system("command -v rsync >/dev/null") == 0:
        dest = ex.fetch(handle, fake_ssh / "fetched")
        assert (dest / "summary.json").exists() and not list(dest.rglob("*.pt"))


def test_ssh_follow_resumes_after_a_dropped_connection(fake_ssh):
    """The first event stream is cut after one second while the study keeps writing: follow() reconnects and
    delivers every event exactly once, in order, until the study process ends."""
    from iacstudio.executors.base import RunHandle

    ssh = fake_ssh / "bin" / "ssh"
    ssh.write_text(FAKE_SSH.replace('cd "$HOME" && exec bash -c "$*"',
                                    'cmd="$*"\nif [[ "$cmd" == *"tail -n"* && ! -e "$HOME/.dropped" ]]; then\n'
                                    '  touch "$HOME/.dropped"; cd "$HOME" && exec timeout 1 bash -c "$cmd"\nfi\n'
                                    'cd "$HOME" && exec bash -c "$cmd"'))
    run = fake_ssh / "home" / "run"
    run.mkdir()
    writer = subprocess.Popen(["bash", "-c", f'for i in $(seq 1 30); do echo "{{\\"i\\": $i}}" >> {run}/events.jsonl; '
                               'sleep 0.1; done'])
    threading.Thread(target=writer.wait, daemon=True).start()  # reap it, so that kill -0 sees the end
    ex = SSHExecutor(ExecutorProfile(name="s", kind="ssh", host="fake"))
    ex.follow_retries = 5
    events = []
    t0 = time.time()
    ex.follow(RunHandle(run_id="r", executor="s", output_dir="~/run", pid=writer.pid), events.append, lambda: False)
    writer.wait()
    assert (fake_ssh / "home" / ".dropped").exists()
    assert [e["i"] for e in events] == list(range(1, 31))
    assert time.time() - t0 < 60
