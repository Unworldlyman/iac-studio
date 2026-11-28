import numpy as np

from iacstudio.nas.lth import LTHPruner, js_divergence, prune_edge_operations, reduce_node_edges
from iacstudio.search_space.genotype import num_edges


def test_js_divergence_properties():
    p = np.array([0.2, 0.3, 0.5])
    assert js_divergence(p, p) < 1e-12
    q = np.array([0.5, 0.3, 0.2])
    assert abs(js_divergence(p, q) - js_divergence(q, p)) < 1e-12
    assert 0 < js_divergence(p, q) <= np.log(2)


def test_prune_outlier_below_mean():
    values = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -10.0])
    mask, pruned = prune_edge_operations(values, np.ones(7))
    assert pruned == [6] and mask.sum() == 6


def test_prune_weakest_when_no_outlier():
    values = np.array([0.5, 0.4, 0.6])
    mask, pruned = prune_edge_operations(values, np.ones(3))
    assert pruned == [1] and mask.tolist() == [1, 0, 1]


def test_last_operation_is_never_pruned():
    mask, pruned = prune_edge_operations(np.array([0.1, 0.9]), np.array([0, 1.0]))
    assert pruned == [] and mask.tolist() == [0, 1]


def test_node_edge_reduction_keeps_two_strongest():
    n = 4
    e = num_edges(n)
    values = np.arange(e, dtype=float)
    am, bm = reduce_node_edges(values, np.ones(e), np.ones((e, 3)), n, 2)
    # node 0 (edges 0,1) keeps both; node 3 (edges 9..13) keeps 12 and 13
    assert bm[:2].tolist() == [1, 1]
    assert bm[9:14].tolist() == [0, 0, 0, 1, 1]
    assert am[9].sum() == 0 and am[13].sum() == 3


def test_pruner_converges_to_single_operation():
    rng = np.random.default_rng(0)
    e, o = num_edges(4), 7
    pruner = LTHPruner(e, 4, eps0=1e-6, kappa=2.0)
    theta = rng.uniform(0.5, 1.5, size=(e, o))
    mask = np.ones((e, o))
    for _ in range(200):
        new = theta + rng.normal(0, 1e-4, size=theta.shape)
        mask, _ = pruner.step(theta * mask, new * mask, mask)
        theta = new
        assert (mask.sum(1) >= 1).all()
        if pruner.finished:
            break
    assert pruner.finished
    am, bm = pruner.finalize(theta, mask, np.ones(e))
    for s, cnt in [(0, 2), (2, 3), (5, 4), (9, 5)]:
        assert bm[s:s + cnt].sum() == 2
    assert am.sum() == 8
