"""Bundled copy of the TensorFlow reference implementation of the IAC papers.

The files under ``src/`` are taken from the reference repository (gitlab.com/emil-benedykciuk/u-net-darts-tensorflow,
commit ``63e4834``), limited to the modules the TensorFlow backend uses, with the changes listed in ``UPSTREAM.md``
(each marked ``# iacstudio:`` in the code). The directory is put on ``sys.path`` of the TF interpreter only; it is never
imported by the PyTorch side.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM_URL = "https://gitlab.com/emil-benedykciuk/u-net-darts-tensorflow"
UPSTREAM_COMMIT = "63e4834"


def resolve_repo(repo: str | None) -> Path:
    """The reference code to run: an explicitly configured checkout, otherwise the bundled copy."""
    return Path(repo).expanduser() if repo else ROOT


def is_bundled(repo: str | None) -> bool:
    return not repo or resolve_repo(repo).resolve() == ROOT
