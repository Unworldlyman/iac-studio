"""Architecture parameters (operation logits alpha, edge logits beta) and their masks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import contextmanager
from enum import Enum

import numpy as np
import torch
from torch import nn

from iacstudio.search_space.genotype import Genotype, edge_endpoints, edge_offset, num_edges
from iacstudio.search_space.primitives import DEFAULT_PRIMITIVES


class AlphaNormalization(str, Enum):
    """How operation logits are normalised in the forward pass.

    ``global``: one masked softmax over all active (edge, operation) entries jointly. This reproduces
    the TensorFlow reference implementation (``CustomMaskedSoftmax`` applied to the full alpha matrix).
    ``per_edge``: masked softmax over the operations of each edge (standard DARTS relaxation).
    """

    GLOBAL = "global"
    PER_EDGE = "per_edge"


class BetaNormalization(str, Enum):
    """How the edge logits of one node are normalised.

    ``softmax``: masked softmax over the incoming edges (PC-DARTS edge normalisation).
    ``capped_tan``: reference code of 2024 (``StrengthEdgeWeightLayer`` + ``CustomSoftmaxLayer``), described in the
    IEEE Access IAC paper: logits are sharpened by ``tan(pi / 2.4 * (x - 1)) + 1`` (the two strongest entries are
    shifted by +0.2 first), soft-maxed, and if the largest weight exceeds 0.5 it is set to 0.5 and the other
    weights are rescaled to sum to 0.5.
    """

    SOFTMAX = "softmax"
    CAPPED_TAN = "capped_tan"


def _tan_transform(x: torch.Tensor) -> torch.Tensor:
    return torch.tan(math.pi / 2.4 * (x - 1.0)) + 1.0


def capped_tan_softmax(logits: torch.Tensor, mask: torch.Tensor, cap: float = 0.5) -> torch.Tensor:
    """Edge weights of one node as in the 2024 reference code (masked entries get weight 0)."""
    active = mask > 0
    x = logits[active]
    if x.numel() == 0:
        return torch.zeros_like(logits)
    # second largest value of (x, 0): the reference appends a 0 before taking the top-k values
    ext = torch.cat([x.detach(), x.new_zeros(1)])
    k = min(3, ext.numel())
    thr = torch.topk(ext, k).values[-2] if k >= 2 else ext.max()
    strong = (x >= thr).to(x.dtype)
    s = _tan_transform(x + strong * 0.2)
    p = torch.softmax(s, dim=0)
    if float(p.detach().max()) > cap:
        i = int(torch.argmax(p))
        others = torch.ones_like(p, dtype=torch.bool)
        others[i] = False
        below = others & (p < cap)
        scale = cap / p[below].sum().clamp_min(1e-12)
        p = torch.where(below, p * scale, p)
        p = torch.where(~others, torch.full_like(p, cap), p)
    out = torch.zeros_like(logits)
    out[active] = p
    return out


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int | None) -> torch.Tensor:
    mask = mask > 0
    neg_inf = torch.finfo(logits.dtype).min
    if dim is None:
        flat = logits.masked_fill(~mask, neg_inf).reshape(-1)
        out = torch.softmax(flat, dim=0).reshape(logits.shape)
    else:
        out = torch.softmax(logits.masked_fill(~mask, neg_inf), dim=dim)
    return out * mask


class ArchitectureParameters(nn.Module):
    """Alpha [E, O] and beta [E] parameters of one search group (shared by all its cells)."""

    def __init__(
        self,
        num_nodes: int = 4,
        primitives: Sequence[str] = DEFAULT_PRIMITIVES,
        alpha_normalization: AlphaNormalization | str = AlphaNormalization.GLOBAL,
        init_value: float = 1.0,
        num_concat: int | None = None,
        beta_normalization: BetaNormalization | str = BetaNormalization.SOFTMAX,
    ):
        super().__init__()
        self.beta_normalization = BetaNormalization(beta_normalization)
        self._override: tuple[torch.Tensor, torch.Tensor] | None = None
        self.num_nodes = num_nodes
        self.num_concat = num_concat if num_concat is not None else num_nodes
        self.primitives = tuple(primitives)
        self.alpha_normalization = AlphaNormalization(alpha_normalization)
        e, o = num_edges(num_nodes), len(self.primitives)
        # The reference implementation initialises all logits to a constant (1.0).
        self.alphas = nn.Parameter(torch.full((e, o), float(init_value)))
        self.betas = nn.Parameter(torch.full((e,), float(init_value)))
        self.register_buffer("alpha_mask", torch.ones(e, o))
        self.register_buffer("beta_mask", torch.ones(e))
        self._refresh_host_masks()

    # ------------------------------------------------------------------ masks
    @property
    def num_edges(self) -> int:
        return self.alphas.shape[0]

    def _refresh_host_masks(self) -> None:
        if self.alpha_mask.is_meta:  # cost estimation on the meta device: everything active
            self.op_active = [[True] * self.alpha_mask.shape[1] for _ in range(self.alpha_mask.shape[0])]
            self.edge_active = [True] * self.beta_mask.shape[0]
            return
        am = self.alpha_mask.detach().cpu().numpy() > 0
        bm = self.beta_mask.detach().cpu().numpy() > 0
        self.op_active: list[list[bool]] = am.tolist()
        self.edge_active: list[bool] = bm.tolist()

    def set_masks(self, alpha_mask: np.ndarray | None = None, beta_mask: np.ndarray | None = None) -> None:
        with torch.no_grad():
            if alpha_mask is not None:
                self.alpha_mask.copy_(torch.as_tensor(alpha_mask, dtype=self.alpha_mask.dtype))
            if beta_mask is not None:
                self.beta_mask.copy_(torch.as_tensor(beta_mask, dtype=self.beta_mask.dtype))
        self._refresh_host_masks()

    def _load_from_state_dict(self, *args, **kwargs):  # keep host masks in sync after loading
        super()._load_from_state_dict(*args, **kwargs)
        self._refresh_host_masks()

    # ------------------------------------------------------------------ weights
    def normalized_alphas(self) -> torch.Tensor:
        dim = None if self.alpha_normalization == AlphaNormalization.GLOBAL else -1
        return masked_softmax(self.alphas, self.alpha_mask, dim=dim)

    def normalized_betas(self) -> torch.Tensor:
        """Edge weights over the incoming edges of each node (``beta_normalization``)."""
        parts = []
        for node in range(self.num_nodes):
            s, n = edge_offset(node), node + 2
            if self.beta_normalization == BetaNormalization.CAPPED_TAN and not self.betas.is_meta:
                parts.append(capped_tan_softmax(self.betas[s : s + n], self.beta_mask[s : s + n]))
            else:
                parts.append(masked_softmax(self.betas[s : s + n], self.beta_mask[s : s + n], dim=0))
        return torch.cat(parts)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._override is not None:
            return self._override
        return self.normalized_alphas(), self.normalized_betas()

    # ------------------------------------------------------------------ fixed (binary) weights
    @contextmanager
    def fixed_weights(self, alpha_weights: np.ndarray, beta_weights: np.ndarray):
        """Use the given operation / edge weights instead of the normalised parameters (e.g. binary coalition masks
        for Shapley estimates, as the reference evaluates the supernet with masks in inference mode)."""
        dev = self.alphas.device
        a = torch.as_tensor(alpha_weights, dtype=self.alphas.dtype, device=dev)
        b = torch.as_tensor(beta_weights, dtype=self.betas.dtype, device=dev)
        saved = (self._override, self.op_active, self.edge_active)
        self._override = (a, b)
        self.op_active = (np.asarray(alpha_weights) > 0).tolist()
        self.edge_active = (np.asarray(beta_weights) > 0).tolist()
        try:
            yield
        finally:
            self._override, self.op_active, self.edge_active = saved

    @torch.no_grad()
    def raw_importance(self) -> np.ndarray:
        """Theta = alpha * beta on the raw (unnormalised) parameters, masked (as in the reference IAC-LTH)."""
        theta = self.betas[:, None] * self.alphas * self.alpha_mask
        return theta.detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def normalized_importance(self) -> np.ndarray:
        a = torch.softmax(self.alphas, dim=-1) * self.alpha_mask
        b = self.normalized_betas()
        return (b[:, None] * a).detach().cpu().numpy().astype(np.float64)

    # ------------------------------------------------------------------ discretisation
    @torch.no_grad()
    def derive_genotype(self, edges_per_node: int = 2, op_threshold: float | None = 0.3) -> Genotype:
        """Standard IAC discretisation from the continuous weights.

        Following the reference code, alphas are soft-maxed per edge and multiplied by the per-node
        soft-maxed betas; each node keeps the ``edges_per_node`` edges with the strongest operation, and
        on each kept edge every operation with weight above ``op_threshold`` (or the single best one).
        """
        alphas = torch.softmax(self.alphas, dim=-1).cpu().numpy()
        betas = self.normalized_betas().cpu().numpy()
        weights = alphas * betas[:, None]
        edges = []
        for node in range(self.num_nodes):
            s, n = edge_offset(node), node + 2
            w = weights[s : s + n]
            order = sorted(range(n), key=lambda j: -w[j].max())[:edges_per_node]
            for j in order:
                chosen = [] if op_threshold is None else [k for k in range(w.shape[1]) if w[j][k] > op_threshold]
                if not chosen:
                    chosen = [int(np.argmax(w[j]))]
                edges.extend((self.primitives[k], node, j) for k in chosen)
        return Genotype.from_edges(edges, concat=self._concat(), num_nodes=self.num_nodes)

    @torch.no_grad()
    def derive_genotype_from_masks(self) -> Genotype:
        """Genotype defined by the current masks (used after IAC-LTH pruning)."""
        importance = self.raw_importance()
        am = self.alpha_mask.cpu().numpy() > 0
        bm = self.beta_mask.cpu().numpy() > 0
        edges = []
        for e, (node, src) in enumerate(edge_endpoints(self.num_nodes)):
            if not bm[e] or not am[e].any():
                continue
            candidates = np.where(am[e])[0]
            k = int(candidates[np.argmax(importance[e][candidates])])
            edges.append((self.primitives[k], node, src))
        return Genotype.from_edges(edges, concat=self._concat(), num_nodes=self.num_nodes)

    def _concat(self) -> tuple[int, ...]:
        return tuple(range(self.num_nodes - self.num_concat + 2, self.num_nodes + 2))
