import json
import os
import socket
import subprocess
from datetime import datetime, timezone


def _safe_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def write_experiment_manifest_3d(result_path, stage_name, dataset_name, payload):
    os.makedirs(result_path, exist_ok=True)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "git_commit": _safe_git_commit(),
        "stage_name": stage_name,
        "dataset_name": dataset_name,
        **payload,
    }
    with open(os.path.join(result_path, "experiment_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
