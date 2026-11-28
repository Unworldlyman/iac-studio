"""The bundled TF reference code equals upstream commit 63e4834 except for the documented, marked changes."""

import hashlib
from pathlib import Path

from iacstudio.tf_reference import ROOT, UPSTREAM_COMMIT, is_bundled, resolve_repo

CHANGED = {"src/cnn/utils/architect.py", "src/cnn/utils/cell.py", "src/cnn/utils/network.py", "src/cnn/utils/mixed_operations.py", "src/cnn/utils/nnunet/base_model.py",
           "src/cnn/utils/nnunet/loss.py",
           "src/cnn/utils/operations/consts.py",
           "src/cnn/utils/operations/modules.py",
           *(f"src/cnn/utils/dataset/generators/{d}_tfrecords.py" for d in ("acdc", "amos", "brats", "kits"))}


def test_bundled_copy_matches_upstream_except_documented_changes():
    sums = dict(reversed(line.split()) for line in (ROOT / "upstream.sha256").read_text().splitlines())
    assert len(sums) == 66
    files = {str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")}
    assert files == set(sums)
    differing = {f for f, h in sums.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h}
    assert differing == CHANGED
    diff = (ROOT / "upstream.diff").read_text()
    assert {line[6:] for line in diff.splitlines() if line.startswith("+++ b/")} == CHANGED
    for f in CHANGED:  # every change is marked
        assert "# iacstudio" in (ROOT / f).read_text()
    assert UPSTREAM_COMMIT in (ROOT / "UPSTREAM.md").read_text()


def test_repo_resolution():
    assert resolve_repo("") == ROOT and is_bundled("") and is_bundled(None)
    assert resolve_repo("~/x") == Path("~/x").expanduser() and not is_bundled("~/x")
    assert (ROOT / "src" / "cnn" / "utils" / "network.py").exists()
