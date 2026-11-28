"""Compare components of the PyTorch engine with the TensorFlow reference implementation.

Usage (TensorFlow environment for the layer check, any environment for the rest):

    python scripts/verify_against_tf.py --repo /opt/u-net-darts-tensorflow [--tf-python ~/miniconda3/envs/iac-tf/bin/python]

Checks
  1. Shapley pruning: ``ShapleyPruner.prune`` against the ``prune`` closure of
     ``Architect.fast_simple_search_shapley`` (executed verbatim with NumPy) on random search states.
  2. Operations valued per epoch: ``ShapleyPruner.operations_to_analyze`` against the reference code.
  3. Capped edge normalisation (``--tf-python``): values and gradients of ``capped_tan_softmax`` against
     ``StrengthEdgeWeightLayer`` + ``CustomSoftmaxLayer`` evaluated with TensorFlow.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iacstudio.nas.shapley import ShapleyPruner  # noqa: E402


class _Var:
    def __init__(self, a):
        self.a = a

    def numpy(self):
        return self.a.copy()


def _reference_snippet(architect: str, start: str, end: str) -> str:
    i0 = architect.index(start)
    return textwrap.dedent(architect[i0:architect.index(end, i0)])


def _random_state(rng):
    am = (rng.random((14, 7)) < rng.uniform(0.2, 1.0)).astype(float)
    bm = np.ones(14)
    for e in range(2, 14):
        if rng.random() < 0.25:
            bm[e] = 0
            am[e] = 0
    for s, e in [(2, 4), (5, 8), (9, 13)]:
        if bm[s:e + 1].sum() < 2:
            bm[s:s + 2] = 1
    for e in range(14):
        if bm[e] and am[e].sum() == 0:
            am[e, rng.integers(7)] = 1
    return am, bm


def check_prune(architect: str, n: int, seed: int) -> tuple[int, int]:
    body = _reference_snippet(architect, "        def pruning_by_shapley_values(", "            @tf.function\n            def random_edges_tf")
    inner = textwrap.dedent(body[body.index("    max_zeros_per_segment"):])
    ns = {"np": np, "PRIMITIVES": list(range(7))}
    exec("def make(self):\n" + textwrap.indent(inner, "    ") + "\n    return prune\n", ns)  # noqa: S102
    rng = np.random.default_rng(seed)
    same = 0
    for _ in range(n):
        am, bm = _random_state(rng)
        vals = rng.normal(0, 1, (14, 7)) * am
        net = type("N", (), {})()
        net.alphas_weights_mask, net.betas_weights_mask, net.num_edges = _Var(am), _Var(bm), 14
        with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
            ra, rb = ns["make"](type("S", (), {"network": net})())(vals.copy(), bm.copy(), am.copy())
        p = ShapleyPruner(14, 7, 4)
        p.values = vals.copy()
        a2, b2, _ = p.prune(am.copy(), bm.copy())
        same += int(np.array_equal(np.asarray(ra) > 0, a2 > 0) and np.array_equal(np.asarray(rb) > 0, b2 > 0))
    return same, n


def check_operations(architect: str, n: int, seed: int) -> tuple[int, int]:
    code = _reference_snippet(architect, "            alphas_weights_mask_np = self.network.alphas_weights_mask.numpy()",
                              "            tmp = []")
    ns = {"np": np}
    exec("def f(self, shapley_values, PRIMITIVES):\n" + textwrap.indent(code, "    ")  # noqa: S102
         + "    return ops_to_analyze, shapley_values\n", ns)
    rng = np.random.default_rng(seed)
    same = 0
    for _ in range(n):
        am, bm = _random_state(rng)
        vals = rng.normal(size=(14, 7))
        net = type("N", (), {})()
        net.alphas_weights_mask, net.betas_weights_mask = _Var(am), _Var(bm)
        ref_ops, ref_vals = ns["f"](type("S", (), {"network": net})(), vals.copy(), list(range(7)))
        p = ShapleyPruner(14, 7, 4)
        p.values = vals.copy()
        ops = p.operations_to_analyze(am, bm)
        same += int(sorted(map(tuple, ref_ops)) == sorted(ops) and np.allclose(ref_vals, p.values))
    return same, n


_TF_LAYERS = """
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import tensorflow as tf
from src.cnn.utils.operations.modules import StrengthEdgeWeightLayer, CustomSoftmaxLayer
rng = np.random.default_rng(0); out = []
for n in (2, 3, 4, 5):
    for _ in range(25):
        x = rng.normal(1.0, 0.4, n).astype(np.float32); v = tf.Variable(x)
        with tf.GradientTape() as tape:
            p = CustomSoftmaxLayer()(StrengthEdgeWeightLayer()(v))
            loss = tf.reduce_sum(p * tf.constant(np.arange(1, n + 1), dtype=tf.float32))
        out.append({"x": x.tolist(), "p": p.numpy().tolist(), "g": tape.gradient(loss, v).numpy().tolist()})
print(json.dumps(out))
"""


def check_capped(repo: str, tf_python: str) -> tuple[float, float, int]:
    import torch

    from iacstudio.search_space.arch_params import capped_tan_softmax

    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "layers.py"
        script.write_text(_TF_LAYERS)
        res = subprocess.run([tf_python, str(script), repo], capture_output=True, text=True, check=True, cwd=tmp)
    ref = json.loads(res.stdout.strip().splitlines()[-1])
    dp = dg = 0.0
    for r in ref:
        x = torch.tensor(r["x"], requires_grad=True)
        p = capped_tan_softmax(x, torch.ones_like(x))
        (p * torch.arange(1, len(x) + 1)).sum().backward()
        dp = max(dp, float(np.abs(p.detach().numpy() - r["p"]).max()))
        dg = max(dg, float(np.abs(x.grad.numpy() - r["g"]).max()))
    return dp, dg, len(ref)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="checkout of u-net-darts-tensorflow")
    ap.add_argument("--tf-python", help="Python of a TensorFlow environment (enables the layer check)")
    ap.add_argument("-n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    architect = (Path(a.repo).expanduser() / "src/cnn/utils/architect.py").read_text()
    ok = True
    same, n = check_prune(architect, a.n, a.seed)
    print(f"Shapley pruning decisions identical: {same}/{n}")
    ok &= same == n
    same, n = check_operations(architect, a.n, a.seed)
    print(f"operations valued per epoch identical: {same}/{n}")
    ok &= same == n
    if a.tf_python:
        dp, dg, m = check_capped(str(Path(a.repo).expanduser()), str(Path(a.tf_python).expanduser()))
        print(f"capped edge normalisation, {m} cases: max |weight diff| {dp:.2e}, max |gradient diff| {dg:.2e}")
        ok &= dp < 1e-6 and dg < 1e-4
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
