"""IAC-LTH: Jensen-Shannon stability-driven operation pruning.

Faithful re-implementation of the procedure described in the IAC-LTH manuscript (Algorithm 1) and the
TensorFlow reference code:

1. Operation importance on each edge: ``Theta = alpha * beta`` (raw parameters, masked).
2. After every search epoch (starting one epoch after the end of warm-up), the JS divergence between
   the per-edge importance distributions before and after the epoch is computed.
3. If ``JS <= eps_e`` the edge is considered stable: operations whose importance is a lower outlier
   (``|z| > z_threshold`` and below the mean of active operations) are pruned; if there is no outlier,
   the single weakest active operation is pruned. At least one operation is always kept. The edge
   threshold is reset to ``eps0``.
4. Otherwise the edge threshold is relaxed: ``eps_e <- kappa * eps_e``.
5. Search stops when every edge has exactly one active operation; then every node keeps only the
   ``edges_per_node`` incoming edges with the largest summed importance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from iacstudio.search_space.genotype import edge_offset


def js_divergence(old: np.ndarray, new: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence between two non-negative vectors (normalised internally)."""
    p = np.clip(np.abs(np.asarray(old, dtype=np.float64)), eps, None)
    p = p / p.sum()
    q = np.clip(np.abs(np.asarray(new, dtype=np.float64)), eps, None)
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def prune_edge_operations(values: np.ndarray, mask_row: np.ndarray, z_threshold: float = 2.0) -> tuple[np.ndarray, list[int]]:
    """Prune lower-outlier operations on one edge (or the weakest one). Returns the new mask row and pruned ids."""
    mask_row = np.asarray(mask_row, dtype=np.float64).copy()
    active = np.where(mask_row > 0)[0]
    if len(active) <= 1:
        return mask_row, []
    data = np.asarray(values, dtype=np.float64) * mask_row
    mean = float(np.mean(data[active]))
    std = float(np.std(data[active]))
    pruned: list[int] = []
    if std > 0:
        for i in active:
            z = (data[i] - mean) / std
            if abs(z) > z_threshold and data[i] < mean:
                pruned.append(int(i))
    if not pruned:
        pruned = [int(active[np.argmin(np.asarray(values)[active])])]
    for i in pruned:
        mask_row[i] = 0.0
    return mask_row, pruned


def reduce_node_edges(edge_values: np.ndarray, beta_mask: np.ndarray, alpha_mask: np.ndarray, num_nodes: int,
                      edges_per_node: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Keep the ``edges_per_node`` strongest incoming edges of every node."""
    beta_mask = np.asarray(beta_mask, dtype=np.float64).copy()
    alpha_mask = np.asarray(alpha_mask, dtype=np.float64).copy()
    for node in range(num_nodes):
        s, n = edge_offset(node), node + 2
        if n <= edges_per_node:
            continue
        drop = np.argsort(edge_values[s : s + n], kind="stable")[: n - edges_per_node]
        for j in drop:
            beta_mask[s + j] = 0.0
            alpha_mask[s + j, :] = 0.0
    return alpha_mask, beta_mask


@dataclass
class LTHPruner:
    """Stateful IAC-LTH pruning controller for one search group."""

    num_edges: int
    num_nodes: int
    eps0: float = 1e-6
    kappa: float = 2.0
    z_threshold: float = 2.0
    edges_per_node: int = 2
    eps: np.ndarray = field(init=False)
    finished: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.eps = np.full(self.num_edges, float(self.eps0))

    def step(self, theta_old: np.ndarray, theta_new: np.ndarray, alpha_mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Process one epoch. Returns the updated alpha mask and a list of per-edge events."""
        alpha_mask = np.asarray(alpha_mask, dtype=np.float64).copy()
        events: list[dict] = []
        for e in range(self.num_edges):
            js = js_divergence(theta_old[e], theta_new[e])
            stable = js <= self.eps[e]
            event = {"edge": e, "js": js, "threshold": float(self.eps[e]), "stable": bool(stable), "pruned": []}
            if stable:
                alpha_mask[e], pruned = prune_edge_operations(theta_new[e], alpha_mask[e], self.z_threshold)
                event["pruned"] = pruned
                self.eps[e] = self.eps0
            else:
                self.eps[e] *= self.kappa
            events.append(event)
        self.finished = bool(np.all(alpha_mask.sum(axis=1) <= 1))
        return alpha_mask, events

    def finalize(self, theta: np.ndarray, alpha_mask: np.ndarray, beta_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        edge_values = np.sum(theta * alpha_mask, axis=-1)
        return reduce_node_edges(edge_values, beta_mask, alpha_mask, self.num_nodes, self.edges_per_node)

    def state_dict(self) -> dict:
        return {"eps": self.eps.tolist(), "finished": self.finished}

    def load_state_dict(self, state: dict) -> None:
        self.eps = np.asarray(state["eps"], dtype=np.float64)
        self.finished = bool(state["finished"])
