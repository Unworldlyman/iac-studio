"""Site configuration of an execution host (written by ``scripts/setup_host.sh``).

``<config home>/site.yaml`` holds host-specific paths (interpreters, the checkout of the TensorFlow reference code), so
that study files stay portable: on every host they only need the dataset location and the output folder.
Values given explicitly in a study file always take precedence.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def site_path() -> Path:
    from iacstudio.executors.base import config_home

    return config_home() / "site.yaml"


def load_site() -> dict:
    try:
        return yaml.safe_load(site_path().read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def apply_site_defaults(cfg):
    """Fill unset host-specific settings of ``cfg`` (in place) from the site configuration; returns ``cfg``."""
    tf = (load_site().get("tensorflow") or {})
    t = cfg.backend.tensorflow
    if not t.repo and tf.get("repo"):
        t.repo = str(tf["repo"])
    if t.python in ("", "python") and tf.get("python"):
        t.python = str(tf["python"])
    return cfg
