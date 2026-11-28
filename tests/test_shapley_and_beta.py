"""Shapley-guided pruning, capped-tan edge normalisation and PC-DARTS weight transfer.

``data/tf_reference_values.json`` holds outputs of the TensorFlow reference code (layers evaluated with TF 2.17,
pruning decisions of the ``prune`` closure of ``Architect.fast_simple_search_shapley``), so the comparison runs
without TensorFlow.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from iacstudio.nas.shapley import ShapleyPruner
from iacstudio.search_space.arch_params import ArchitectureParameters, capped_tan_softmax
from iacstudio.search_space.cells import DiscreteCell, SearchCell
from iacstudio.search_space.genotype import Genotype

REF = json.loads((Path(__file__).parent / "data" / "tf_reference_values.json").read_text())


def test_capped_tan_matches_tensorflow_values_and_gradients():
    for case in REF["beta"]:
        x = torch.tensor(case["x"], dtype=torch.float32, requires_grad=True)
        p = capped_tan_softmax(x, torch.ones_like(x))
        (p * torch.arange(1, len(x) + 1)).sum().backward()
        np.testing.assert_allclose(p.detach().numpy(), case["p"], atol=1e-6)
        np.testing.assert_allclose(x.grad.numpy(), case["g"], atol=5e-5)
        q = p.detach()
        assert float(q.max()) <= 0.5 + 1e-6 and abs(float(q.sum()) - 1) < 1e-5


def test_capped_tan_respects_masks_and_genotype():
    a = ArchitectureParameters(beta_normalization="capped_tan")
    with torch.no_grad():
        a.betas.copy_(torch.linspace(0.6, 1.4, a.num_edges))
    mask = np.ones(a.num_edges)
    mask[3] = 0
    a.set_masks(beta_mask=mask)
    b = a.normalized_betas()
    assert float(b[3]) == 0.0
    assert len(a.derive_genotype().edges) >= 8  # discretisation works with capped weights


def test_shapley_pruning_matches_reference_decisions():
    for case in REF["prune"]:
        p = ShapleyPruner(14, 7, 4)
        p.values = np.asarray(case["values"], dtype=np.float64)
        am, bm, info = p.prune(np.asarray(case["alpha_mask"], float), np.asarray(case["beta_mask"], float))
        assert (am > 0).astype(int).tolist() == case["tf_alpha_mask"]
        assert (bm > 0).astype(int).tolist() == case["tf_beta_mask"]


def test_shapley_coalitions_respect_topology():
    rng = np.random.default_rng(0)
    p = ShapleyPruner(14, 7, 4)
    am = (rng.random((14, 7)) < 0.5).astype(float)
    am[np.arange(14), 0] = 1
    bm = np.ones(14)
    bm[[3, 7]] = 0
    am[[3, 7]] = 0
    for _ in range(200):
        ops, edges = p.coalition(rng, am, bm)
        assert edges[0] == edges[1] == 1
        assert not np.any(ops[edges == 0]) and not np.any(ops[am == 0])
        for _node, s, e in p.segments[1:]:
            assert edges[s:e + 1].sum() >= 2 and not np.any(edges[s:e + 1][bm[s:e + 1] == 0])
        assert all(ops[i].sum() >= 1 for i in range(14) if edges[i])
        (o0, e0), (o1, e1) = p.with_and_without(ops, edges, 4, 0)
        assert o1[4, 0] == 1 and e1[4] == 1 and o0[4, 0] == 0


def test_shapley_finishes_with_two_edges_per_node():
    rng = np.random.default_rng(3)
    p = ShapleyPruner(14, 7, 4)
    am, bm = np.ones((14, 7)), np.ones(14)
    for epoch in range(1, 200):
        p.begin_epoch(epoch)
        for e, o in p.operations_to_analyze(am, bm):
            p.values[e, o] += rng.normal()
        am, bm, _ = p.prune(am, bm)
        p.end_epoch()
        if p.finished(am):
            break
    assert p.finished(am)
    for _node, s, e in p.segments:
        assert bm[s:e + 1].sum() == 2 and all(am[i].sum() == 1 for i in range(s, e + 1) if bm[i])


@pytest.mark.parametrize("k", [1, 4])
def test_partial_channel_weights_are_transferred_to_leading_channels(k):
    torch.manual_seed(0)
    search = SearchCell(2, 16, 8, 8, 24, partial_channels=k)
    g = Genotype.parse("Genotype(normal=[('sep_conv_3x3', 0, 0), ('dil_conv_3x3', 0, 1), ('sep_conv_5x5', 1, 2), "
                       "('skip_connect', 1, 0), ('max_pool_3x3', 2, 1), ('dil_conv_5x5', 2, 3), ('avg_pool_3x3', 3, 1), "
                       "('sep_conv_3x3', 3, 4)], normal_concat=range(2, 6))")
    cell = DiscreteCell(2, 16, 8, 8, 24, g)
    cell.load_from_search_cell(search)
    src = search.edges[0].ops[search.primitives.index("sep_conv_3x3")].state_dict()
    dst = cell.ops[cell.op_key("sep_conv_3x3", 0, 0)].state_dict()
    for key, v in src.items():
        t = dst[key]
        assert torch.equal(t[tuple(slice(0, n) for n in v.shape)], v)


def test_shapley_encoder_cache_gives_identical_values():
    import torch.nn.functional as F

    from iacstudio import cost
    from iacstudio.config import DatasetConfig, SkipAssignment, StudyConfig, VariantConfig
    from iacstudio.engine.search import _shapley_epoch

    cfg = StudyConfig(dataset=DatasetConfig(dimensionality=2, patch_size=[64, 64]),
                      variants=[VariantConfig(name="v", default=SkipAssignment(method="iac_shapley"))])
    torch.manual_seed(0)
    model, archs, _ = cost._build(cfg, cfg.variants[0], "search", 1, 3, torch.device("cpu"), None)
    model.eval()
    assert model.supports_encoder_cache
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        for a, b in zip(model(x), model.decode(model.encode(x))):
            assert torch.equal(a, b)
    group, arch = next(iter(archs.items()))
    s = cfg.search
    batches = [(torch.randn(2, 1, 64, 64), torch.randint(0, 3, (2, 64, 64))) for _ in range(2)]

    def loss_fn(outputs, y):
        return F.cross_entropy(outputs[0], y)

    am0, bm0 = arch.alpha_mask.clone().numpy(), arch.beta_mask.clone().numpy()
    values = []
    for cache in (False, True):
        arch.set_masks(alpha_mask=am0, beta_mask=bm0)
        pruner = ShapleyPruner(arch.num_edges, len(arch.primitives), arch.num_nodes, s.shapley_z_threshold,
                               s.shapley_ema_start_epoch, s.shapley_decay)
        _shapley_epoch(model, arch, pruner, iter(batches), loss_fn, torch.device("cpu"), 2, 20, group, lambda: False,
                       cache_encoder=cache)
        values.append(pruner.values.copy())
    assert np.abs(values[0]).sum() > 0
    np.testing.assert_array_equal(values[0], values[1])
