"""Function-preserving ("identity") initialisation of a discrete cell (``train.cell_init: identity``).

A cell replaces ``cat(dec, skip)``. With linear input and output adapters (``cell.input_adapter: linear``,
``cell.output_adapter: linear``) and 2D reference operations (separable convolution + ReLU, pooling and skip without
normalisation), the cell can be set so that its output equals ``cat(dec, skip)`` at initialisation, i.e. the network
starts from the reference prediction and Stage III can only move away from it through training:

* the input adapters copy ``dec`` / ``skip`` into chosen channels and add a per-channel shift ``b`` (from training
  data), so that those channels are positive and the ReLU of the convolution operations is the identity on them;
* every convolution operation on the way to the output is set to "pass" (depthwise kernel = centre tap 1, pointwise
  = identity: exactly the identity on positive inputs), "zero" (pointwise weights scaled by ``eps``: almost no output,
  but gradients still flow) or keeps its random initialisation when its output is not needed;
* the output adapter reads ``dec + b`` and ``skip + b`` from one "carrier" node each and subtracts ``b``.

All ops act channel-wise at this initialisation, so each channel is analysed symbolically: a value is zero, ``k*A``
(shifted ``dec``), ``k*B`` (shifted ``skip``) or junk (pooling of a non-zero input, a random op, a mixture of A and B).
Two layouts are tried: *shared* (dec and skip in the same channels, needs ``inner >= channels``) and *split* (dec and
skip in disjoint channels, needs ``inner >= dec + skip channels``; pooling of the zero half is then exactly zero).
"""
from __future__ import annotations

from itertools import product

import torch

from iacstudio.search_space.genotype import Genotype

CONV_OPS = ("sep_conv_3x3", "sep_conv_5x5", "dil_conv_3x3", "dil_conv_5x5")
POOL_OPS = ("max_pool_3x3", "avg_pool_3x3")
MODES = ("random", "zero", "pass")
J = "J"  # junk


def _apply(op: str, v, mode: str):
    if v is None:
        return None  # every op maps zero to zero (no biases inside ops; pooling of zeros is zero)
    if op == "skip_connect":
        return v
    if op in POOL_OPS:
        return J
    if mode == "zero":
        return None
    if mode == "pass":
        return v  # positive input: ReLU is the identity
    return J


def _add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a == J or b == J or a[0] != b[0]:
        return J
    return (a[0], a[1] + b[1])


def solve(genotype: Genotype, s0, s1, targets: tuple[str, ...]):
    """Cheapest choice of conv modes such that, for every symbol in ``targets``, a concatenated node holds ``k * sym``.

    ``s0`` / ``s1``: ``"A"``, ``"B"`` or ``None`` (zero) in this block of channels. Returns
    ``(modes per edge, {sym: (state index, k)})`` or ``None``. Cost: number of edges not left random, then of "pass"."""
    edges = list(genotype.edges)
    convs = [i for i, (op, _, _) in enumerate(edges) if op in CONV_OPS]
    start = [None if s is None else (s, 1) for s in (s0, s1)]
    best = None
    for choice in product(MODES, repeat=len(convs)):
        modes = dict.fromkeys(range(len(edges)), "random")
        modes.update(zip(convs, choice))
        states = list(start)
        for node in range(genotype.num_nodes):
            acc = None
            for i, (op, n, src) in enumerate(edges):
                if n == node:
                    acc = _add(acc, _apply(op, states[src], modes[i]))
            states.append(acc)
        carriers = {}
        for sym in targets:
            hits = [(s, states[s][1]) for s in genotype.concat if states[s] not in (None, J) and states[s][0] == sym]
            if not hits:
                break
            carriers[sym] = hits[0]
        else:
            cost = (sum(m != "random" for m in choice), sum(m == "pass" for m in choice))
            if best is None or cost < best[0]:
                best = (cost, modes, carriers)
    return None if best is None else best[1:]


@torch.no_grad()
def init_identity(cell, dec_shift: torch.Tensor, skip_shift: torch.Tensor, eps: float = 1e-3) -> dict:
    """Set ``cell`` (a DiscreteCell with linear adapters and TF2D ops, already randomly initialised) so that
    ``cell(dec, skip) == cat(dec, skip)`` wherever ``dec + dec_shift > 0`` and ``skip + skip_shift > 0``
    (up to ``eps`` from the "zero" operations). Returns a description of the plan (layout, modes, carriers)."""
    from iacstudio.search_space.primitives import OpStyle, SeparableConvReLU

    if cell.style != OpStyle.TF2D:
        raise ValueError("cell_init: identity needs the 2D reference operations (cell.op_style tf2d)")
    pre0, pre1, post = (m.block[0] for m in (cell.pre0, cell.pre1, cell.post))
    if any(len(m.block) != 1 for m in (cell.pre0, cell.pre1, cell.post)):
        raise ValueError("cell_init: identity needs cell.input_adapter: linear and cell.output_adapter: linear")
    cd, cs, ci = dec_shift.numel(), skip_shift.numel(), cell.inner_channels
    g = cell.genotype
    layouts = []
    if cd == cs and ci >= cd:
        layouts.append(("shared", [("A", "B", list(range(cd)))]))
    if ci >= cd + cs:
        layouts.append(("split", [("A", None, list(range(cd))), (None, "B", list(range(cd, cd + cs)))]))
    plan = None
    for name, blocks in layouts:
        sols = [solve(g, s0, s1, tuple(s for s in (s0, s1) if s)) for s0, s1, _ in blocks]
        if all(sols):
            plan = (name, blocks, sols)
            break
    if plan is None:
        need = "a wider cell (inner channels >= decoder + skip channels)" if ci < cd + cs else "a different genotype"
        raise ValueError(f"cell_init: identity is not possible for {g.to_string()} with {ci} inner channels; "
                         f"use {need}")
    name, blocks, sols = plan

    shift = {"A": dec_shift.to(pre0.weight), "B": skip_shift.to(pre0.weight)}
    for conv, sym_of in ((pre0, lambda b: b[0]), (pre1, lambda b: b[1])):
        if conv.bias is None:
            raise ValueError("cell_init: identity needs input adapters with bias")
        for blk in blocks:
            rows = blk[2]
            conv.weight[rows] = 0
            conv.bias[rows] = 0
            sym = sym_of(blk)
            if sym:
                for j, r in enumerate(rows):
                    conv.weight[(r, j) + (0,) * (conv.weight.dim() - 2)] = 1
                    conv.bias[r] = shift[sym][j]
    edges = list(g.edges)
    for (_, _, rows), (modes, _) in zip(blocks, sols):
        for i, (op, node, src) in enumerate(edges):
            if modes[i] == "random":
                continue
            m = cell.ops[cell.op_key(op, node, src)]
            if not isinstance(m, SeparableConvReLU):
                raise ValueError(f"unexpected operation module {type(m).__name__}")
            if modes[i] == "zero":
                m.pointwise.weight[rows] *= eps
                continue
            k = m.depthwise.weight.shape[2:]
            m.depthwise.weight[rows] = 0
            m.depthwise.weight[(rows, 0) + tuple(s // 2 for s in k)] = 1
            m.pointwise.weight[rows] = 0
            m.pointwise.weight[(rows, rows) + (0,) * (m.pointwise.weight.dim() - 2)] = 1
    post.weight.zero_()
    post.bias.zero_()
    outs = {"A": list(range(cd)), "B": list(range(cd, cd + cs))}
    for (_, _, rows), (_, carriers) in zip(blocks, sols):
        for sym, (state, k) in carriers.items():
            pos = g.concat.index(state)
            for j, r in enumerate(rows[:len(outs[sym])]):
                o = outs[sym][j]
                post.weight[(o, pos * ci + r) + (0,) * (post.weight.dim() - 2)] = 1.0 / k
                post.bias[o] = -shift[sym][j]
    return {"layout": name,
            "blocks": [{"inputs": [s0, s1], "modes": {f"{edges[i][0]}@{edges[i][1]}<-{edges[i][2]}": m
                                                         for i, m in modes.items() if m != "random"},
                        "carriers": {s: c[0] for s, c in carriers.items()}}
                       for (s0, s1, _), (modes, carriers) in zip(blocks, sols)]}


@torch.no_grad()
def init_identity_adapter_only(cell, dec_shift: torch.Tensor, skip_shift: torch.Tensor) -> dict:
    """Adapter-only cell ``post(cat(pre0(dec), pre1(skip)))`` with linear adapters: copy dec / skip and read them back."""
    pre0, pre1, post = (m.block[0] for m in (cell.pre0, cell.pre1, cell.post))
    if any(len(m.block) != 1 for m in (cell.pre0, cell.pre1, cell.post)):
        raise ValueError("cell_init: identity needs cell.input_adapter: linear and cell.output_adapter: linear")
    cd, cs, ci = dec_shift.numel(), skip_shift.numel(), cell.inner_channels
    if ci < max(cd, cs):
        raise ValueError("cell_init: identity of an adapter-only cell needs inner channels >= decoder/skip channels")
    tail = (0,) * (post.weight.dim() - 2)
    post.weight.zero_()
    post.bias.zero_()
    for conv, c, off in ((pre0, cd, 0), (pre1, cs, cd)):
        conv.weight[:c] = 0
        conv.bias[:c] = 0
        for j in range(c):
            conv.weight[(j, j) + tail] = 1
            post.weight[(off + j, (ci if off else 0) + j) + tail] = 1
    return {"layout": "adapter_only"}
