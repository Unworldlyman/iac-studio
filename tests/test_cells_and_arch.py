import pytest
import torch

from iacstudio.search_space.arch_params import ArchitectureParameters
from iacstudio.search_space.cells import DiscreteCell, SearchCell
from iacstudio.search_space.genotype import Genotype, edge_index, num_edges
from iacstudio.search_space.primitives import AVAILABLE_PRIMITIVES, DEFAULT_PRIMITIVES, build_op

GENO = Genotype.parse(
    "Genotype(normal=[('sep_conv_5x5', 0, 0), ('avg_pool_3x3', 0, 1), ('max_pool_3x3', 1, 0), ('dil_conv_3x3', 1, 2), "
    "('sep_conv_3x3', 2, 0), ('max_pool_3x3', 2, 2), ('skip_connect', 3, 0), ('dil_conv_5x5', 3, 4)], normal_concat=range(2, 6))"
)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("op", AVAILABLE_PRIMITIVES)
def test_ops_preserve_shape(ndim, op):
    x = torch.randn(2, 4, *([5] * ndim))
    assert build_op(op, ndim, 4)(x).shape == x.shape


def test_avg_pool_tiny_3d_input():
    x = torch.randn(1, 4, 2, 6, 6)  # smaller than the kernel along depth (deepest 3D skip)
    assert build_op("avg_pool_3x3", 3, 4)(x).shape == x.shape


@pytest.mark.parametrize("ndim", [2, 3])
def test_search_cell_matches_discrete_cell_with_one_hot_weights(ndim):
    torch.manual_seed(0)
    search = SearchCell(ndim, 6, 5, 4, 11).eval()
    discrete = DiscreteCell(ndim, 6, 5, 4, 11, GENO).eval()
    discrete.load_from_search_cell(search)
    e, o = num_edges(4), len(DEFAULT_PRIMITIVES)
    alphas, betas = torch.zeros(e, o), torch.zeros(e)
    for op, node, src in GENO.edges:
        alphas[edge_index(node, src), DEFAULT_PRIMITIVES.index(op)] = 1.0
        betas[edge_index(node, src)] = 1.0
    dec, skip = torch.randn(2, 6, *([8] * ndim)), torch.randn(2, 5, *([8] * ndim))
    with torch.no_grad():
        a = search(dec, skip, alphas, betas)
        b = discrete(dec, skip)
    assert a.shape == (2, 11, *([8] * ndim))
    torch.testing.assert_close(a, b)


def test_masked_operations_are_skipped_without_changing_output():
    torch.manual_seed(0)
    cell = SearchCell(2, 4, 4, 4, 8).eval()
    arch = ArchitectureParameters()
    mask = torch.ones(14, 7)
    mask[:, 3:] = 0
    arch.set_masks(alpha_mask=mask.numpy())
    a, b = arch()
    x, s = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        full = cell(x, s, a, b)
        skipped = cell(x, s, a, b, arch.op_active, arch.edge_active)
    torch.testing.assert_close(full, skipped)


def test_alpha_normalizations():
    g = ArchitectureParameters(alpha_normalization="global")
    with torch.no_grad():
        g.alphas.normal_()
    assert torch.isclose(g.normalized_alphas().sum(), torch.tensor(1.0))
    p = ArchitectureParameters(alpha_normalization="per_edge")
    assert torch.allclose(p.normalized_alphas().sum(1), torch.ones(14))
    betas = p.normalized_betas()
    assert torch.isclose(betas[0:2].sum(), torch.tensor(1.0)) and torch.isclose(betas[9:14].sum(), torch.tensor(1.0))


def test_derive_genotypes():
    arch = ArchitectureParameters()
    with torch.no_grad():
        arch.alphas.normal_()
        arch.betas.normal_()
    g = arch.derive_genotype(op_threshold=None)
    g.validate(strict=True)
    # after LTH-style masking every edge has one op and every node two edges
    am = torch.zeros(14, 7)
    am[:, 2] = 1
    bm = torch.zeros(14)
    for s in [0, 2, 5, 9]:
        bm[s] = bm[s + 1] = 1
    arch.set_masks(am.numpy(), bm.numpy())
    gm = arch.derive_genotype_from_masks()
    gm.validate(strict=True)
    assert {op for op, _, _ in gm.edges} == {"avg_pool_3x3"}


def test_arch_state_dict_restores_host_masks():
    a = ArchitectureParameters()
    m = torch.ones(14, 7)
    m[0, 0] = 0
    a.set_masks(alpha_mask=m.numpy())
    b = ArchitectureParameters()
    b.load_state_dict(a.state_dict())
    assert b.op_active[0][0] is False


def test_darts_order_and_linear_output_adapter():
    import torch
    from torch import nn

    from iacstudio.search_space.cells import DiscreteCell, PointwiseAdapter
    from iacstudio.search_space.genotype import Genotype
    from iacstudio.search_space.primitives import OpStyle, ReLUSeparableConvBN, build_op

    op = build_op("sep_conv_3x3", 2, 4, OpStyle.DARTS)
    assert isinstance(op, ReLUSeparableConvBN)
    assert isinstance(build_op("max_pool_3x3", 2, 4, OpStyle.DARTS).norm, nn.BatchNorm2d)
    assert isinstance(build_op("max_pool_3x3", 2, 4, OpStyle.TF2D).norm, nn.Identity)
    a = PointwiseAdapter(2, 4, 4, OpStyle.DARTS)
    assert [type(m) for m in a.block] == [nn.ReLU, nn.Conv2d, nn.BatchNorm2d]
    a = PointwiseAdapter(2, 4, 4, OpStyle.TF2D)
    assert [type(m) for m in a.block] == [nn.Conv2d, nn.ReLU, nn.BatchNorm2d]
    geno = Genotype.parse("Genotype(normal=[('sep_conv_3x3', 0, 0), ('skip_connect', 0, 1), ('max_pool_3x3', 1, 0), "
                          "('dil_conv_3x3', 1, 2)], normal_concat=range(2, 4))")
    for style in (OpStyle.TF2D, OpStyle.DARTS):
        cell = DiscreteCell(2, 4, 4, 4, 8, geno, style, output_adapter="linear")
        assert [type(m) for m in cell.post.block] == [nn.Conv2d] and cell.post.block[0].bias is not None
        y = cell(torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8))
        assert y.shape == (2, 8, 8, 8) and (y < 0).any()  # linear output keeps the sign
