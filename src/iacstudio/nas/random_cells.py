"""Random-cell controls.

* ``random``          - operations and valid inputs sampled uniformly (unconstrained).
* ``random_matched``  - the operation multiset of a source genotype shuffled over random valid inputs
                        (``random-matched`` control in the IAC-LTH study).
* ``random_budget``   - operations and inputs sampled uniformly, accepted only if the operation-only
                        parameter count and FLOP proxy are within ``tolerance`` of the source genotype
                        (``uniform_budget_matched`` control in the IAC-LTH study).

All generators are deterministic for a given seed and never return the source topology.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from iacstudio.search_space.genotype import Genotype
from iacstudio.search_space.primitives import DEFAULT_PRIMITIVES, OPERATION_FAMILIES, OpStyle


@dataclass(frozen=True)
class StageShape:
    """Cell width and spatial shape at one skip connection (for cost profiles)."""

    channels: int
    spatial: tuple[int, ...]


def _sample_topology(rng: random.Random, num_nodes: int, edges_per_node: int) -> list[tuple[int, int]]:
    out = []
    for node in range(num_nodes):
        for src in rng.sample(range(node + 2), edges_per_node):
            out.append((node, src))
    return out


def uniform_random_genotype(seed: int, num_nodes: int = 4, edges_per_node: int = 2,
                            primitives: Sequence[str] = DEFAULT_PRIMITIVES, num_concat: int | None = None) -> Genotype:
    rng = random.Random(seed)
    edges = [(rng.choice(list(primitives)), node, src) for node, src in _sample_topology(rng, num_nodes, edges_per_node)]
    num_concat = num_concat or num_nodes
    return Genotype.from_edges(edges, concat=range(num_nodes - num_concat + 2, num_nodes + 2), num_nodes=num_nodes)


def matched_random_genotypes(source: Genotype, count: int, seed: int, edges_per_node: int = 2,
                             max_attempts: int | None = None) -> list[Genotype]:
    rng = random.Random(seed)
    ops = [op for op, _, _ in source.edges]
    needed = source.num_nodes * edges_per_node
    if len(ops) != needed:
        raise ValueError(f"Source genotype must have {needed} edges, got {len(ops)}.")
    excluded = {source.canonical()}
    out: list[Genotype] = []
    attempts, max_attempts = 0, max_attempts or max(1000, 1000 * count)
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        shuffled = list(ops)
        rng.shuffle(shuffled)
        topo = _sample_topology(rng, source.num_nodes, edges_per_node)
        cand = Genotype.from_edges([(shuffled[i], n, s) for i, (n, s) in enumerate(topo)], source.concat, source.num_nodes)
        if cand.canonical() in excluded:
            continue
        excluded.add(cand.canonical())
        out.append(cand)
    if len(out) != count:
        raise RuntimeError(f"Could only generate {len(out)} unique matched random genotypes.")
    return out


def operation_cost(op: str, channels: int, spatial: Sequence[int], style: OpStyle) -> tuple[int, int]:
    """Operation-only (params, FLOP proxy) for one op instance. Adapters are excluded (identical for all cells)."""
    ndim = len(spatial)
    voxels = math.prod(spatial)
    family = OPERATION_FAMILIES[op]
    c = channels
    with_bn = style != OpStyle.TF2D
    if family == "skip":
        return 0, 0
    if family == "pool":
        kvol = 3**ndim
        return (4 * c if with_bn else 0), voxels * c * (kvol + (5 if with_bn else 0))
    k = 3 if family == "conv_3x3" else 5
    kvol = k**ndim
    if style == OpStyle.TF3D:  # full conv + BN + ReLU
        return kvol * c * c + 4 * c, 2 * voxels * kvol * c * c + 5 * voxels * c
    if style == OpStyle.DARTS:  # ReLU + separable conv + BN
        return kvol * c + c * c + 4 * c, 2 * voxels * (kvol * c + c * c) + 6 * voxels * c
    # separable conv + ReLU
    return kvol * c + c * c, 2 * voxels * (kvol * c + c * c) + voxels * c


def genotype_cost_profile(genotype: Genotype, stages: Sequence[StageShape], style: OpStyle) -> dict:
    params = flops = 0
    for op, _, _ in genotype.edges:
        for st in stages:
            p, f = operation_cost(op, st.channels, st.spatial, style)
            params += p
            flops += f
    return {
        "operation_parameters": int(params),
        "operation_flops_proxy": int(flops),
        "operation_histogram": genotype.operation_histogram(),
        "operation_family_histogram": dict(sorted(Counter(OPERATION_FAMILIES[o] for o, _, _ in genotype.edges).items())),
    }


def budget_matched_random_genotypes(source: Genotype, count: int, seed: int, stages: Sequence[StageShape],
                                    style: OpStyle, tolerance: float = 0.05, edges_per_node: int = 2,
                                    primitives: Sequence[str] = DEFAULT_PRIMITIVES,
                                    max_attempts: int = 1_000_000) -> list[tuple[Genotype, dict]]:
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must be in (0, 1)")
    rng = random.Random(seed)
    src_profile = genotype_cost_profile(source, stages, style)
    src_hist = Counter(op for op, _, _ in source.edges)
    excluded = {source.canonical()}
    out: list[tuple[Genotype, dict]] = []
    attempts = 0
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        topo = _sample_topology(rng, source.num_nodes, edges_per_node)
        cand = Genotype.from_edges([(rng.choice(list(primitives)), n, s) for n, s in topo], source.concat, source.num_nodes)
        if cand.canonical() in excluded or Counter(op for op, _, _ in cand.edges) == src_hist:
            continue
        prof = genotype_cost_profile(cand, stages, style)
        errs = []
        for key in ("operation_parameters", "operation_flops_proxy"):
            ref = src_profile[key]
            errs.append(0.0 if ref == 0 and prof[key] == 0 else abs(prof[key] - ref) / max(ref, 1))
        if max(errs) > tolerance:
            continue
        excluded.add(cand.canonical())
        prof.update({"parameter_relative_error": errs[0], "flops_proxy_relative_error": errs[1], "accepted_at_attempt": attempts})
        out.append((cand, prof))
    if len(out) != count:
        raise RuntimeError(
            f"Could only generate {len(out)} budget-matched genotypes after {attempts} attempts; increase the tolerance."
        )
    return out
