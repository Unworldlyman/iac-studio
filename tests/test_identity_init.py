import pytest
import torch

from iacstudio.search_space.cells import AdapterOnlyCell, DiscreteCell
from iacstudio.search_space.genotype import Genotype
from iacstudio.search_space.weight_init import init_weights

GENOS = {
    # BraTS IAC (pooling-heavy), BraTS Shapley (all conv), KiTS IAC (mostly max_pool), KiTS Shapley (all conv)
    "brats_iac": "Genotype(normal=[('max_pool_3x3', 0, 1), ('dil_conv_5x5', 0, 0), ('max_pool_3x3', 1, 2), "
                 "('max_pool_3x3', 1, 0), ('max_pool_3x3', 2, 1), ('dil_conv_3x3', 2, 3), ('skip_connect', 3, 0), "
                 "('skip_connect', 3, 1)], normal_concat=range(2, 6))",
    "brats_shap": "Genotype(normal=[('dil_conv_3x3', 0, 0), ('sep_conv_5x5', 0, 1), ('sep_conv_5x5', 1, 1), "
                  "('sep_conv_3x3', 1, 2), ('dil_conv_3x3', 2, 0), ('sep_conv_3x3', 2, 3), ('sep_conv_5x5', 3, 0), "
                  "('dil_conv_3x3', 3, 4)], normal_concat=range(2, 6))",
    "kits_iac": "Genotype(normal=[('dil_conv_5x5', 0, 0), ('max_pool_3x3', 0, 1), ('max_pool_3x3', 1, 0), "
                "('max_pool_3x3', 1, 2), ('max_pool_3x3', 2, 3), ('max_pool_3x3', 2, 0), ('max_pool_3x3', 3, 0), "
                "('dil_conv_5x5', 3, 4)], normal_concat=range(2, 6))",
    "kits_shap": "Genotype(normal=[('dil_conv_5x5', 0, 0), ('sep_conv_5x5', 0, 1), ('sep_conv_3x3', 1, 0), "
                 "('sep_conv_3x3', 1, 2), ('sep_conv_5x5', 2, 0), ('sep_conv_3x3', 2, 1), ('dil_conv_5x5', 3, 0), "
                 "('dil_conv_5x5', 3, 1)], normal_concat=range(2, 6))",
    "skip_only": "Genotype(normal=[('skip_connect', 0, 0), ('skip_connect', 0, 1), ('skip_connect', 1, 0), "
                 "('skip_connect', 1, 1), ('skip_connect', 2, 0), ('skip_connect', 2, 1), ('skip_connect', 3, 0), "
                 "('skip_connect', 3, 1)], normal_concat=range(2, 6))",
}
C = 8


def _inputs():
    g = torch.Generator().manual_seed(0)
    dec = torch.randn(2, C, 12, 12, generator=g) * 2 - 0.5  # signed, as the upsampled decoder tensor
    skip = torch.nn.functional.leaky_relu(torch.randn(2, C, 12, 12, generator=g), 0.01)
    shift = [(t.transpose(0, 1).flatten(1).min(1).values.neg().clamp_min(0) + t.transpose(0, 1).flatten(1).std(1))
             for t in (dec, skip)]
    return dec, skip, shift


def _cell(geno, inner, **kw):
    cell = DiscreteCell(2, C, C, inner, 2 * C, Genotype.parse(GENOS[geno]), "tf2d", output_adapter="linear",
                        input_adapter="linear", **kw)
    return init_weights(cell, "glorot_uniform")


@pytest.mark.parametrize("geno,inner,layout", [
    ("brats_shap", C, "shared"), ("kits_shap", C, "shared"), ("brats_iac", 2 * C, "split"),
    ("skip_only", 2 * C, "split"), ("brats_shap", 2 * C, "shared")])
def test_identity_init_reproduces_concat(geno, inner, layout):
    dec, skip, shift = _inputs()
    cell = _cell(geno, inner)
    plan = cell.init_identity(shift[0], shift[1], eps=0.0)
    assert plan["layout"] == layout
    out = cell(dec, skip)
    assert torch.allclose(out, torch.cat([dec, skip], 1), atol=1e-5)
    # with eps > 0 the "zero" operations still pass a (tiny) signal, so they can learn
    cell = _cell(geno, inner)
    cell.init_identity(shift[0], shift[1], eps=1e-3)
    assert (cell(dec, skip) - torch.cat([dec, skip], 1)).abs().max() < 1e-2


@pytest.mark.parametrize("geno", ["brats_iac", "skip_only"])
def test_identity_init_reports_infeasible_width(geno):
    dec, skip, shift = _inputs()
    with pytest.raises(ValueError, match="wider cell"):
        _cell(geno, C).init_identity(shift[0], shift[1])


def test_identity_init_reports_infeasible_genotype():
    # KiTS IAC genotype: the skip features enter the cell only through max pooling
    _, _, shift = _inputs()
    with pytest.raises(ValueError, match="different genotype"):
        _cell("kits_iac", 2 * C).init_identity(shift[0], shift[1])


def test_identity_init_needs_linear_adapters():
    _, _, shift = _inputs()
    cell = DiscreteCell(2, C, C, C, 2 * C, Genotype.parse(GENOS["brats_shap"]), "tf2d")
    with pytest.raises(ValueError, match="linear"):
        cell.init_identity(shift[0], shift[1])


def test_identity_init_adapter_only():
    dec, skip, shift = _inputs()
    cell = init_weights(AdapterOnlyCell(2, C, C, C, 2 * C, "tf2d", "linear", "linear"), "glorot_uniform")
    cell.init_identity(shift[0], shift[1])
    assert torch.allclose(cell(dec, skip), torch.cat([dec, skip], 1), atol=1e-6)
