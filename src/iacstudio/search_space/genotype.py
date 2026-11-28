"""Discrete cell descriptions (genotypes).

A genotype is a list of ``(operation, node, source)`` triples, where ``node`` indexes the intermediate
nodes (0-based) and ``source`` indexes the input states of that node: 0 = decoder (upsampled) features,
1 = encoder skip features, ``k >= 2`` = intermediate node ``k - 2``. ``concat`` lists the state indices
concatenated to form the cell output.

The textual representation is compatible with the TensorFlow reference implementation, e.g.::

    Genotype(normal=[('sep_conv_5x5', 0, 0), ('avg_pool_3x3', 0, 1), ...], normal_concat=range(2, 6))
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field

from iacstudio.search_space.primitives import AVAILABLE_PRIMITIVES

GenotypeEdge = tuple[str, int, int]


def num_edges(num_nodes: int) -> int:
    """Number of candidate edges in a fully connected cell with two input states."""
    return sum(i + 2 for i in range(num_nodes))


def edge_offset(node: int) -> int:
    """Index of the first candidate edge entering ``node``."""
    return sum(i + 2 for i in range(node))


def edge_index(node: int, source: int) -> int:
    if not 0 <= source < node + 2:
        raise ValueError(f"Source {source} is not a valid input of node {node}.")
    return edge_offset(node) + source


def edge_endpoints(num_nodes: int) -> list[tuple[int, int]]:
    """``(node, source)`` for every candidate edge index."""
    return [(i, j) for i in range(num_nodes) for j in range(i + 2)]


@dataclass(frozen=True)
class Genotype:
    edges: tuple[GenotypeEdge, ...]
    concat: tuple[int, ...]
    num_nodes: int = field(default=4)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_edges(cls, edges, concat=None, num_nodes: int | None = None) -> Genotype:
        edges = tuple((str(op), int(node), int(src)) for op, node, src in edges)
        if num_nodes is None:
            num_nodes = max(node for _, node, _ in edges) + 1 if edges else 4
        if concat is None:
            concat = tuple(range(2, num_nodes + 2))
        genotype = cls(edges=edges, concat=tuple(int(c) for c in concat), num_nodes=int(num_nodes))
        genotype.validate(strict=False)
        return genotype

    @classmethod
    def parse(cls, text: str) -> Genotype:
        """Parse the TF-compatible string representation (no ``eval``)."""
        text = str(text).strip()
        normal_match = re.search(r"normal\s*=\s*(\[.*?\])\s*,\s*normal_concat", text, flags=re.DOTALL)
        concat_match = re.search(r"normal_concat\s*=\s*range\(\s*(\d+)\s*,\s*(\d+)\s*\)", text)
        concat_list_match = re.search(r"normal_concat\s*=\s*(\[[^\]]*\]|\([^)]*\))", text)
        if not normal_match:
            raise ValueError(f"Unsupported genotype format: {text}")
        try:
            raw_edges = ast.literal_eval(normal_match.group(1))
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid genotype edge list: {text}") from exc
        edges = []
        for item in raw_edges:
            if len(item) < 3:
                raise ValueError(
                    f"Genotype edge {item!r} must be (operation, node, source); "
                    "the legacy (operation, source) format is not supported."
                )
            edges.append((str(item[0]), int(item[1]), int(item[2])))
        if concat_match:
            concat = tuple(range(int(concat_match.group(1)), int(concat_match.group(2))))
        elif concat_list_match:
            concat = tuple(int(v) for v in ast.literal_eval(concat_list_match.group(1)))
        else:
            concat = None
        num_nodes = max(node for _, node, _ in edges) + 1
        if concat:
            num_nodes = max(num_nodes, max(concat) - 1)
        return cls.from_edges(edges, concat=concat, num_nodes=num_nodes)

    # ------------------------------------------------------------------ representation
    def to_string(self) -> str:
        concat = self.concat
        if concat == tuple(range(concat[0], concat[-1] + 1)):
            concat_txt = f"range({concat[0]}, {concat[-1] + 1})"
        else:
            concat_txt = repr(list(concat))
        return f"Genotype(normal={list(self.edges)!r}, normal_concat={concat_txt})"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.to_string()

    def to_dict(self) -> dict:
        return {"edges": [list(e) for e in self.edges], "concat": list(self.concat), "num_nodes": self.num_nodes}

    @classmethod
    def from_dict(cls, data: dict) -> Genotype:
        return cls.from_edges(data["edges"], data.get("concat"), data.get("num_nodes"))

    # ------------------------------------------------------------------ queries
    def validate(self, strict: bool = True, edges_per_node: int = 2) -> None:
        """Check structural validity.

        ``strict`` additionally requires exactly ``edges_per_node`` distinct inputs per node (the
        standard IAC discretisation rule).
        """
        for op, node, src in self.edges:
            if op not in AVAILABLE_PRIMITIVES:
                raise ValueError(f"Unsupported operation {op!r}.")
            if not 0 <= node < self.num_nodes:
                raise ValueError(f"Node {node} outside 0..{self.num_nodes - 1}.")
            if not 0 <= src < node + 2:
                raise ValueError(f"Invalid source {src} for node {node}.")
        for c in self.concat:
            if not 0 <= c < self.num_nodes + 2:
                raise ValueError(f"Concat index {c} out of range.")
        if strict:
            for node in range(self.num_nodes):
                sources = {src for _, n, src in self.edges if n == node}
                if len(sources) != edges_per_node:
                    raise ValueError(f"Node {node} must have {edges_per_node} distinct inputs, got {sorted(sources)}.")

    def node_inputs(self, node: int) -> list[tuple[str, int]]:
        return [(op, src) for op, n, src in self.edges if n == node]

    def operation_histogram(self) -> dict[str, int]:
        return dict(sorted(Counter(op for op, _, _ in self.edges).items()))

    def canonical(self) -> tuple:
        """Order-independent key (used to detect duplicates among random controls)."""
        return tuple(tuple(sorted((op, src) for op, n, src in self.edges if n == node)) for node in range(self.num_nodes))
