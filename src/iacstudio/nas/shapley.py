"""Shapley-guided pruning of the IAC search space (Benedykciuk et al., Scientific Reports 16, 29585, 2026).

Port of ``Architect.fast_simple_search_shapley`` of the TensorFlow reference code. After the warm-up, every epoch
(i) updates the cell weights and the architecture parameters jointly on the search-training data, (ii) estimates
the Shapley value of every live operation on held-out batches with Monte Carlo coalitions, the supernet being
evaluated with *binary* operation / edge masks (inference mode, no softmax), and (iii) prunes operations and edges:

* operation outliers per edge: z-score < -z over the 7 operation values of the edge (pruned entries count as 0),
  only on active edges with more than one active operation;
* edge outliers per node: z-score of the summed operation values of the edges of the node, only while the node has
  more than two active edges (with the index handling of the reference code, see :meth:`ShapleyPruner.prune`);
* if no operation outlier was found, the weakest operation of the cell is removed; if it is the last operation of
  its edge, the edge is removed instead, but only if its node keeps at least two edges (otherwise the next weakest
  candidate is tried);
* the search stops when the cell has ``2 * num_nodes`` active operations (two edges per node, one operation each).

Shapley values are recomputed from scratch before ``ema_start_epoch``; afterwards the new estimate is added to
``decay`` times the previous one (``Θ ← Θ_new + 0.3 Θ_prev`` in the reference code).
"""

from __future__ import annotations

import numpy as np

from iacstudio.search_space.genotype import edge_offset


def _node_segments(num_nodes: int) -> list[tuple[int, int, int]]:
    """(node, first edge, last edge) for every intermediate node."""
    return [(i, edge_offset(i), edge_offset(i) + i + 1) for i in range(num_nodes)]


def _lower_outliers(data: np.ndarray, active: np.ndarray, z: float) -> list[int]:
    data = np.asarray(data, dtype=np.float64)
    mean, std = data.mean(), data.std()
    if std == 0:
        return []
    zs = (data - mean) / std
    return [i for i in range(len(data)) if abs(zs[i]) > z and data[i] < mean and active[i]]


class ShapleyPruner:
    def __init__(self, num_edges: int, num_ops: int, num_nodes: int, z_threshold: float = 2.0,
                 ema_start_epoch: int = 50, decay: float = 0.3):
        self.num_edges, self.num_ops, self.num_nodes = num_edges, num_ops, num_nodes
        self.z = z_threshold
        self.ema_start_epoch = ema_start_epoch
        self.decay = decay
        self.values: np.ndarray | None = None
        self.segments = _node_segments(num_nodes)

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict:
        return {"values": None if self.values is None else self.values.tolist()}

    def load_state_dict(self, d: dict) -> None:
        self.values = None if d.get("values") is None else np.asarray(d["values"], dtype=np.float64)

    def begin_epoch(self, epoch: int) -> np.ndarray:
        if epoch < self.ema_start_epoch or self.values is None:
            self.values = np.zeros((self.num_edges, self.num_ops), dtype=np.float64)
        return self.values

    def end_epoch(self) -> None:
        self.values = self.values * self.decay

    def finished(self, alpha_mask: np.ndarray) -> bool:
        return int(np.sum(alpha_mask > 0)) == 2 * self.num_nodes

    # ------------------------------------------------------------------ which operations are valued
    def operations_to_analyze(self, alpha_mask: np.ndarray, beta_mask: np.ndarray) -> list[tuple[int, int]]:
        am, bm = alpha_mask > 0, beta_mask > 0
        values = self.values
        out = []
        for node, s, e in self.segments:
            many_edges = node > 0 and bm[s:e + 1].sum() > 2  # node 0 has exactly two (input) edges
            for edge in range(s, e + 1):
                if many_edges or am[edge].sum() > 1:
                    for op in range(self.num_ops):
                        if am[edge, op]:
                            out.append((edge, op))
                        else:
                            values[edge, op] = 0.0
                else:
                    values[edge, ~am[edge]] = 0.0
        return out

    # ------------------------------------------------------------------ Monte Carlo coalitions
    def coalition(self, rng: np.random.Generator, alpha_mask: np.ndarray, beta_mask: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Random sub-cell: per node a random subset (at least two) of the active edges, unless the node is already
        down to two edges; per selected edge a random non-empty subset of its active operations."""
        am, bm = alpha_mask > 0, beta_mask > 0
        edges = np.zeros(self.num_edges, dtype=np.int64)
        for node, s, e in self.segments:
            seg = np.arange(s, e + 1)
            if node == 0:
                edges[seg] = 1
                continue
            active = seg[bm[seg]]
            zeros = int((~bm[seg]).sum())
            if zeros >= node or len(active) < 2:
                edges[seg] = bm[seg].astype(np.int64)
            else:
                k = int(rng.integers(2, len(active) + 1))
                edges[rng.permutation(active)[:k]] = 1
        ops = np.zeros((self.num_edges, self.num_ops), dtype=np.int64)
        for i in range(self.num_edges):
            if not edges[i]:
                continue
            idx = np.where(am[i])[0]
            if len(idx) > 1:
                k = int(rng.integers(1, len(idx) + 1))
                ops[i, rng.permutation(idx)[:k]] = 1
            else:
                ops[i] = am[i].astype(np.int64)
        return ops, edges

    @staticmethod
    def with_and_without(ops: np.ndarray, edges: np.ndarray, edge: int, op: int):
        """(ops, edges) of the coalition without and with operation ``op`` on ``edge``."""
        o0, e0 = ops.copy(), edges.copy()
        o0[edge, op] = 0
        e0[edge] = int(o0[edge].any())
        o1, e1 = ops.copy(), edges.copy()
        o1[edge, op] = 1
        e1[edge] = 1
        return (o0, e0), (o1, e1)

    # ------------------------------------------------------------------ pruning
    def prune(self, alpha_mask: np.ndarray, beta_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        values = self.values
        mask_ops = (alpha_mask > 0).astype(np.float64)
        mask_edges = (beta_mask > 0).astype(np.float64)
        new_alpha = mask_ops.copy()
        new_beta = mask_edges.copy()
        edges_importance = np.zeros(self.num_edges)
        ops_importance = np.zeros((self.num_edges, self.num_ops))
        pruned_ops, pruned_edges = [], []
        num_op_outliers = 0
        for i in range(self.num_edges):
            if mask_edges[i] and mask_ops[i].sum() > 1:
                edges_importance[i] += values[i].sum()
                ops_importance[i] = values[i] * mask_ops[i]
                outs = _lower_outliers(ops_importance[i], mask_ops[i] > 0, self.z)
                num_op_outliers += len(outs)
                for idx in outs:
                    new_alpha[i, idx] = 0.0
                    pruned_ops.append((i, idx))
        for node, s, e in self.segments:
            if node == 0 or mask_edges[s:e + 1].sum() <= 2:
                continue
            for j in _lower_outliers(edges_importance[s:e + 1], mask_edges[s:e + 1] > 0, self.z):
                # Reproduces the reference code, which compares the index *within the node* with the absolute
                # edge range (and then prunes that index). With population statistics |z| <= sqrt(n - 1) <= 2 for the
                # <= 5 edges of a node, so edge outliers practically never occur for 4-node cells.
                if s <= j <= e and mask_edges[s:e + 1].sum() > 2:
                    new_beta[j] = 0.0
                    new_alpha[j] = 0.0
                    pruned_edges.append(j)
        if not num_op_outliers:
            ranked = np.where(mask_ops == 1, ops_importance, np.inf)
            order = np.argsort(ranked.flatten())
            coords = list(zip(*np.unravel_index(order, ranked.shape)))
            work = mask_ops.copy()
            for x, y in coords:
                if not np.isfinite(ranked[x, y]):
                    break
                changed = False
                if work[x].sum() == 1:
                    node, s, e = next(seg for seg in self.segments if seg[1] <= x <= seg[2])
                    if mask_edges[s:e + 1].sum() > 2:
                        new_alpha[x, y] = 0.0
                        new_beta[x] = 0.0
                        pruned_edges.append(int(x))
                        changed = True
                else:
                    new_alpha[x, y] = 0.0
                    pruned_ops.append((int(x), int(y)))
                    changed = True
                work[x, y] = 0.0
                if changed:
                    break
        info = {"pruned_ops": [list(map(int, p)) for p in pruned_ops], "pruned_edges": sorted(set(map(int, pruned_edges))),
                "active_ops": int(new_alpha.sum()), "active_edges": int(new_beta.sum())}
        return new_alpha, new_beta, info

    def finalize(self, alpha_mask: np.ndarray, beta_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Discretise when the epoch cap is reached: best operation per edge and two best edges per node (by the
        accumulated Shapley values)."""
        values = self.values if self.values is not None else np.zeros_like(alpha_mask, dtype=np.float64)
        am, bm = (alpha_mask > 0).copy(), (beta_mask > 0).copy()
        new_alpha = np.zeros_like(alpha_mask, dtype=np.float64)
        new_beta = np.zeros_like(beta_mask, dtype=np.float64)
        score = np.full(self.num_edges, -np.inf)
        best = np.zeros(self.num_edges, dtype=np.int64)
        for i in range(self.num_edges):
            idx = np.where(am[i])[0]
            if bm[i] and len(idx):
                best[i] = idx[np.argmax(values[i, idx])]
                score[i] = values[i, idx].sum()
        for _node, s, e in self.segments:
            seg = [i for i in range(s, e + 1) if np.isfinite(score[i])]
            for i in sorted(seg, key=lambda i: -score[i])[:2]:
                new_beta[i] = 1.0
                new_alpha[i, best[i]] = 1.0
        return new_alpha, new_beta
