"""Implantable Adaptive Cells.

An IAC replaces the concatenation ``cat(decoder, skip)`` of a U-Net decoder stage. Both inputs are
projected by 1x1 adapters to ``inner_channels`` feature maps, processed by a DAG with ``num_nodes``
intermediate nodes, the last ``num_concat`` node states are concatenated and a 1x1 adapter projects
the result back to ``out_channels`` (by default the channel count of the original concatenation, so
the pretrained decoder block that follows receives a tensor of the expected shape).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from iacstudio.search_space.genotype import Genotype, edge_index, edge_offset, num_edges
from iacstudio.search_space.primitives import DEFAULT_PRIMITIVES, OpStyle, batch_norm_nd, build_op, conv_nd


class PointwiseAdapter(nn.Module):
    """1x1 projection used at the cell inputs and output.

    TF2D order: conv -> ReLU -> BN (Keras ``Conv2D(activation='relu')`` followed by BatchNorm).
    TF3D order: conv -> BN -> ReLU.
    DARTS order: ReLU -> conv -> BN.
    ``linear=True``: a single 1x1 convolution with bias (linear output layer, as the stitching layer of model
    stitching); used with ``cell.output_adapter: linear`` / ``cell.input_adapter: linear``.
    """

    def __init__(self, ndim: int, in_channels: int, out_channels: int, style: OpStyle, linear: bool = False):
        super().__init__()
        if linear:
            self.block = nn.Sequential(conv_nd(ndim)(in_channels, out_channels, kernel_size=1, bias=True))
            return
        conv = conv_nd(ndim)(in_channels, out_channels, kernel_size=1, bias=False)
        norm = batch_norm_nd(ndim, out_channels)
        act = nn.ReLU(inplace=False)
        layers = {OpStyle.TF2D: [conv, act, norm], OpStyle.DARTS: [act, conv, norm]}.get(style, [conv, norm, act])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    b, c = x.shape[:2]
    spatial = x.shape[2:]
    x = x.view(b, groups, c // groups, *spatial).transpose(1, 2).contiguous()
    return x.view(b, c, *spatial)


class MixedOp(nn.Module):
    """Weighted sum of all candidate operations on one edge (optionally partial-channel)."""

    def __init__(self, ndim: int, channels: int, primitives: Sequence[str], style: OpStyle, partial_channels: int = 1):
        super().__init__()
        if channels % partial_channels:
            raise ValueError("channels must be divisible by partial_channels")
        self.k = partial_channels
        self.primitives = tuple(primitives)
        self.ops = nn.ModuleList(build_op(p, ndim, channels // self.k, style) for p in self.primitives)

    def forward(self, x: torch.Tensor, weights: torch.Tensor, active: Sequence[bool] | None = None) -> torch.Tensor:
        if self.k > 1:
            c = x.shape[1] // self.k
            x1, x2 = x[:, :c], x[:, c:]
        else:
            x1, x2 = x, None
        out = None
        for w_idx, op in enumerate(self.ops):
            # Pruned (masked) operations have weight exactly zero; skipping them is numerically identical
            # in the forward pass and saves compute once IAC-LTH starts pruning.
            if active is not None and not active[w_idx]:
                continue
            y = weights[w_idx] * op(x1)
            out = y if out is None else out + y
        if out is None:
            out = torch.zeros_like(x1)
        if x2 is not None:
            out = channel_shuffle(torch.cat([out, x2], dim=1), self.k)
        return out


class _CellBase(nn.Module):
    def __init__(
        self,
        ndim: int,
        decoder_channels: int,
        skip_channels: int,
        inner_channels: int,
        out_channels: int,
        num_nodes: int,
        num_concat: int,
        style: OpStyle | str | None,
        output_adapter: str = "style",
        input_adapter: str = "style",
    ):
        super().__init__()
        for name, value in (("output_adapter", output_adapter), ("input_adapter", input_adapter)):
            if value not in ("style", "linear"):
                raise ValueError(f"unknown {name} {value!r}")
        self.ndim = ndim
        self.style = OpStyle(style) if style is not None else OpStyle.default_for(ndim)
        self.num_nodes = num_nodes
        self.num_concat = num_concat
        self.inner_channels = inner_channels
        self.out_channels = out_channels
        self.pre0 = PointwiseAdapter(ndim, decoder_channels, inner_channels, self.style, linear=input_adapter == "linear")
        self.pre1 = PointwiseAdapter(ndim, skip_channels, inner_channels, self.style, linear=input_adapter == "linear")
        self.post = PointwiseAdapter(ndim, inner_channels * num_concat, out_channels, self.style,
                                     linear=output_adapter == "linear")


class SearchCell(_CellBase):
    """Continuous relaxation of the cell (all candidate edges and operations)."""

    def __init__(
        self,
        ndim: int,
        decoder_channels: int,
        skip_channels: int,
        inner_channels: int,
        out_channels: int,
        num_nodes: int = 4,
        num_concat: int = 4,
        primitives: Sequence[str] = DEFAULT_PRIMITIVES,
        style: OpStyle | str | None = None,
        partial_channels: int = 1,
        output_adapter: str = "style",
        input_adapter: str = "style",
    ):
        super().__init__(ndim, decoder_channels, skip_channels, inner_channels, out_channels, num_nodes, num_concat, style,
                         output_adapter, input_adapter)
        self.primitives = tuple(primitives)
        self.edges = nn.ModuleList(
            MixedOp(ndim, inner_channels, self.primitives, self.style, partial_channels) for _ in range(num_edges(num_nodes))
        )

    def forward(
        self,
        dec: torch.Tensor,
        skip: torch.Tensor,
        alphas: torch.Tensor,
        betas: torch.Tensor,
        op_active: Sequence[Sequence[bool]] | None = None,
        edge_active: Sequence[bool] | None = None,
    ) -> torch.Tensor:
        """``alphas``: [E, O] normalised operation weights; ``betas``: [E] normalised edge weights.

        ``op_active`` / ``edge_active`` are host-side masks used to skip pruned operations/edges.
        """
        states = [self.pre0(dec), self.pre1(skip)]
        for node in range(self.num_nodes):
            offset = edge_offset(node)
            acc = None
            for src, h in enumerate(states):
                e = offset + src
                if edge_active is not None and not edge_active[e]:
                    continue  # pruned edge
                y = betas[e] * self.edges[e](h, alphas[e], None if op_active is None else op_active[e])
                acc = y if acc is None else acc + y
            states.append(acc if acc is not None else torch.zeros_like(states[0]))
        out = torch.cat(states[-self.num_concat :], dim=1)
        return self.post(out)


class DiscreteCell(_CellBase):
    """Cell instantiated from a genotype."""

    def __init__(
        self,
        ndim: int,
        decoder_channels: int,
        skip_channels: int,
        inner_channels: int,
        out_channels: int,
        genotype: Genotype,
        style: OpStyle | str | None = None,
        output_adapter: str = "style",
        input_adapter: str = "style",
    ):
        super().__init__(
            ndim, decoder_channels, skip_channels, inner_channels, out_channels,
            genotype.num_nodes, len(genotype.concat), style, output_adapter, input_adapter,
        )
        self.genotype = genotype
        self.ops = nn.ModuleDict()
        for op, node, src in genotype.edges:
            key = self.op_key(op, node, src)
            if key in self.ops:
                raise ValueError(f"Duplicate genotype edge {key}")
            self.ops[key] = build_op(op, ndim, inner_channels, self.style)

    @staticmethod
    def op_key(op: str, node: int, src: int) -> str:
        return f"n{node}_s{src}_{op}"

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        states = [self.pre0(dec), self.pre1(skip)]
        for node in range(self.num_nodes):
            acc = None
            for op, src in self.genotype.node_inputs(node):
                y = self.ops[self.op_key(op, node, src)](states[src])
                acc = y if acc is None else acc + y
            states.append(acc if acc is not None else torch.zeros_like(states[0]))
        out = torch.cat([states[i] for i in self.genotype.concat], dim=1)
        return self.post(out)

    def init_identity(self, dec_shift: torch.Tensor, skip_shift: torch.Tensor, eps: float = 1e-3) -> dict:
        """Function-preserving initialisation: ``cell(dec, skip) == cat(dec, skip)`` (see ``identity_init``)."""
        from iacstudio.search_space.identity_init import init_identity
        return init_identity(self, dec_shift, skip_shift, eps)

    @torch.no_grad()
    def load_from_search_cell(self, cell: SearchCell) -> None:
        """Copy adapter and selected-operation weights from a search cell (weight rewinding/inheritance)."""
        if cell.inner_channels != self.inner_channels:
            raise ValueError("Search cell and discrete cell widths differ.")
        self.pre0.load_state_dict(cell.pre0.state_dict())
        self.pre1.load_state_dict(cell.pre1.state_dict())
        if tuple(range(2 + self.num_nodes - self.num_concat, 2 + self.num_nodes)) == tuple(self.genotype.concat):
            self.post.load_state_dict(cell.post.state_dict())
        for op, node, src in self.genotype.edges:
            mixed = cell.edges[edge_index(node, src)]
            source_op = mixed.ops[mixed.primitives.index(op)]
            _load_leading(self.ops[self.op_key(op, node, src)], source_op.state_dict())


@torch.no_grad()
def _load_leading(module: nn.Module, state: dict) -> None:
    """Load ``state``; tensors of a partial-channel search op (PC-DARTS, K > 1) are smaller than those of the final
    op and are written into the leading channels, the rest keeps its initialisation (as ``Network.load_weights`` of
    the reference code: ``weight[:, :, :c, :g].assign(data)``)."""
    own = module.state_dict()
    for k, v in state.items():
        t = own[k]
        if t.shape == v.shape:
            t.copy_(v)
        elif t.dim() == v.dim() and all(a <= b for a, b in zip(v.shape, t.shape)):
            t[tuple(slice(0, n) for n in v.shape)].copy_(v)
        else:
            raise ValueError(f"cannot transfer {k}: {tuple(v.shape)} -> {tuple(t.shape)}")


class AdapterOnlyCell(_CellBase):
    """Ablation: only the pointwise adapters, no searchable DAG (``cat(pre0, pre1) -> post``)."""

    def __init__(self, ndim: int, decoder_channels: int, skip_channels: int, inner_channels: int, out_channels: int,
                 style: OpStyle | str | None = None, output_adapter: str = "style", input_adapter: str = "style"):
        super().__init__(ndim, decoder_channels, skip_channels, inner_channels, out_channels, 2, 2, style, output_adapter,
                         input_adapter)

    def init_identity(self, dec_shift: torch.Tensor, skip_shift: torch.Tensor, eps: float = 1e-3) -> dict:
        from iacstudio.search_space.identity_init import init_identity_adapter_only
        return init_identity_adapter_only(self, dec_shift, skip_shift)

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.post(torch.cat([self.pre0(dec), self.pre1(skip)], dim=1))
