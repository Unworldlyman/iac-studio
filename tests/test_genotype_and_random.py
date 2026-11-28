import pytest

from iacstudio.nas.random_cells import (
    StageShape,
    budget_matched_random_genotypes,
    genotype_cost_profile,
    matched_random_genotypes,
    uniform_random_genotype,
)
from iacstudio.search_space.genotype import Genotype, edge_index, num_edges
from iacstudio.search_space.primitives import OpStyle

# A genotype string in the format written by the TensorFlow reference implementation.
TF_GENOTYPE = (
    "Genotype(normal=[('sep_conv_5x5', 0, 1), ('sep_conv_5x5', 0, 0), ('dil_conv_5x5', 1, 2), "
    "('sep_conv_5x5', 1, 0), ('sep_conv_5x5', 2, 0), ('sep_conv_5x5', 2, 1), ('dil_conv_3x3', 3, 2), "
    "('sep_conv_5x5', 3, 1)], normal_concat=range(2, 6))"
)


def test_parse_roundtrip():
    g = Genotype.parse(TF_GENOTYPE)
    assert g.num_nodes == 4 and g.concat == (2, 3, 4, 5) and len(g.edges) == 8
    g.validate(strict=True)
    assert Genotype.parse(g.to_string()) == g
    assert Genotype.from_dict(g.to_dict()) == g


def test_invalid_source_rejected():
    with pytest.raises(ValueError):
        Genotype.from_edges([("skip_connect", 0, 2)])
    with pytest.raises(ValueError):
        Genotype.from_edges([("conv_9x9", 0, 0)])


def test_edge_indexing():
    assert num_edges(4) == 14
    assert edge_index(0, 0) == 0 and edge_index(1, 0) == 2 and edge_index(3, 4) == 13


def test_uniform_random_deterministic_and_valid():
    a, b = uniform_random_genotype(7), uniform_random_genotype(7)
    assert a == b
    a.validate(strict=True)
    assert uniform_random_genotype(8) != a


def test_matched_random_preserves_histogram_and_excludes_source():
    src = Genotype.parse(TF_GENOTYPE)
    out = matched_random_genotypes(src, 5, seed=3)
    assert len({g.canonical() for g in out}) == 5
    for g in out:
        g.validate(strict=True)
        assert g.operation_histogram() == src.operation_histogram()
        assert g.canonical() != src.canonical()


def test_budget_matched_within_tolerance():
    src = Genotype.parse(TF_GENOTYPE)
    stages = [StageShape(32, (8, 16, 16)), StageShape(16, (16, 32, 32))]
    out = budget_matched_random_genotypes(src, 2, seed=1, stages=stages, style=OpStyle.TF3D, tolerance=0.2)
    ref = genotype_cost_profile(src, stages, OpStyle.TF3D)
    for g, prof in out:
        assert abs(prof["operation_parameters"] - ref["operation_parameters"]) / ref["operation_parameters"] <= 0.2
        assert g.operation_histogram() != src.operation_histogram()


def test_tf3d_cost_formula_matches_reference():
    # reference: conv_5x5 family -> 125 * f * f + 4 * f parameters per stage (3D, full conv + BN)
    g = Genotype.from_edges([("sep_conv_5x5", 0, 0), ("skip_connect", 0, 1)], num_nodes=1)
    prof = genotype_cost_profile(g, [StageShape(10, (2, 2, 2))], OpStyle.TF3D)
    assert prof["operation_parameters"] == 125 * 100 + 40
