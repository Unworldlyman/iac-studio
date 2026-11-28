"""Host setup: site configuration defaults and the plan of scripts/setup_host.sh (dry run, nothing installed)."""

import subprocess
from pathlib import Path

from iacstudio.config import StudyConfig

ROOT = Path(__file__).resolve().parents[1]


def test_site_configuration_fills_unset_tf_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("IACSTUDIO_CONFIG_HOME", str(tmp_path))
    (tmp_path / "site.yaml").write_text("python: /envs/iacstudio/bin/python\n"
                                        "tensorflow: {python: /envs/iac-tf/bin/python, repo: /opt/u-net-darts-tensorflow}\n")
    from iacstudio.site import apply_site_defaults

    cfg = apply_site_defaults(StudyConfig())
    assert cfg.backend.tensorflow.repo == "/opt/u-net-darts-tensorflow"
    assert cfg.backend.tensorflow.python == "/envs/iac-tf/bin/python"
    explicit = StudyConfig.model_validate({"backend": {"tensorflow": {"repo": "/mine", "python": "/my/python"}}})
    assert apply_site_defaults(explicit).backend.tensorflow.repo == "/mine"  # explicit values win


def test_setup_script_dry_run_shows_plan(tmp_path):
    out = subprocess.run(["bash", str(ROOT / "scripts" / "setup_host.sh"), "--with-tf", "--torch", "cpu", "--env-root",
                          str(tmp_path / "envs"), "--dry-run"],
                         capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin",
                                                              "IACSTUDIO_CONFIG_HOME": str(tmp_path / "cfg")})
    assert out.returncode == 0, out.stderr
    assert "dry run: nothing changed" in out.stdout and "iac-tf" in out.stdout and "bundled" in out.stdout
    assert not (tmp_path / "envs").exists() and not (tmp_path / "cfg" / "site.yaml").exists()


def test_setup_host_through_local_profile_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("IACSTUDIO_CONFIG_HOME", str(tmp_path / "cfg"))
    from iacstudio.executors import ExecutorProfile, make_executor
    from iacstudio.executors.setup import run_setup

    lines = []
    rc = run_setup(make_executor(ExecutorProfile()), ["--torch", "cpu", "--env-root", str(tmp_path / "e"), "--dry-run"],
                   lines.append)
    assert rc == 0 and any("dry run" in ln for ln in lines)
