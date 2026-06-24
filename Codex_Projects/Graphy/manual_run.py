from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from example_graphs import G_base, make_ab_model
from matcher import WILDCARD
from searcher import PatternMatch, find_pattern
from model import Model
from aggregation import glue_patterns
from function_node import apply_function
from vis import visualize_glued_graph


def node_pattern(*, label: str = WILDCARD, type: str = WILDCARD) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("n", label=label, type=type)
    return pattern


def ab_pattern() -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("a", label="a", type="node")
    pattern.add_node("b", label="b", type="node")
    pattern.add_edge("a", "b", type="N")
    return pattern


def make_label_sequence_model(labels: list[str]) -> Model:
    model = Model()
    nodes = [model.add_node(label=label, type="node") for label in labels]
    model.G_base.add_edges_from(
        (source, target, {"type": "N"})
        for source, target in zip(nodes, nodes[1:])
    )
    model.G_current = model.G_base.copy()
    return model


def label_type(data: dict[str, Any]) -> tuple[Any, Any]:
    return data.get("label"), data.get("type")


def print_matches(title: str, pattern: nx.DiGraph, matches: list[PatternMatch]) -> None:
    print(title)
    print("=" * len(title))
    if not matches:
        print("No matches found.\n")
        return

    for index, match in enumerate(matches, start=1):
        print(f"match {index}")
        print(f"  mapping: {match.mapping}")
        print("  (label, type) | (label, type)")
        for pattern_key, node_index in match.mapping.items():
            left = label_type(dict(pattern.nodes[pattern_key]))
            right = label_type(dict(G_base.nodes[node_index]))
            print(f"  {left} | {right}")
        print()


COUNT_NODES_FUNCTION_TEXT = """
def count_nodes(input_subgraph):
    output = nx.DiGraph()
    output.add_node("count", label=str(input_subgraph.number_of_nodes()), type="node")
    return output
"""


if __name__ == "__main__":
    searches = [
        ("search: label a, type $X", node_pattern(label="a", type=WILDCARD)),
        ("search: a -> b", ab_pattern()),
        ("search: label $X, type $X", node_pattern(label=WILDCARD, type=WILDCARD)),
    ]

    #for title, pattern in searches:
    #    print_matches(title, pattern, find_pattern(G_base, pattern))

    output_dir = Path(__file__).with_name("glued_graphs")
    glue_runs = [
        ("glue_label_a", node_pattern(label="a", type=WILDCARD)),
        ("glue_ab", ab_pattern()),
        ("glue_wildcard_label_type", node_pattern(label=WILDCARD, type=WILDCARD)),
    ]

    graph_runs = [
        ("ab", make_ab_model),
        ("abcab", lambda: make_label_sequence_model(["a", "b", "c", "a", "b"])),
    ]

    for graph_name, model_factory in graph_runs:
        for pattern_name, pattern in glue_runs:
            model = model_factory()
            # print(f"graph: {graph_name}")
            # print(model.G_base.nodes(data=True))
            # print(model.G_base.edges(data=True))
            matches = find_pattern(model.G_base, pattern)
            pattern_id = model.add_pattern(pattern)
            glued_graph = glue_patterns(model, matches, pattern_id)
            image_path = output_dir / f"{graph_name}_{pattern_name}.png"
            title = f"{graph_name} {pattern_name}".replace("_", " ")
            visualize_glued_graph(glued_graph, image_path, title=title)
            print(f"saved: {image_path}")
            # print()
            # print(glued_graph.nodes(data=True))
            # print(glued_graph.edges(data=True))

    for graph_name, model_factory in graph_runs:
        for pattern_name, pattern in glue_runs:
            model = model_factory()
            matches = find_pattern(model.G_base, pattern)
            pattern_id = model.add_pattern(pattern)
            glue_patterns(model, matches, pattern_id)
            model.add_function("count_nodes", COUNT_NODES_FUNCTION_TEXT, pattern_id)
            output_graphs = apply_function(model, function_name="count_nodes")
            count_labels = [
                data["label"]
                for output_graph in output_graphs
                for _, data in output_graph.nodes(data=True)
            ]
            print(f"{graph_name} {pattern_name} count_nodes labels: {count_labels}")

            image_path = output_dir / f"{graph_name}_{pattern_name}_count_nodes.png"
            title = f"{graph_name} {pattern_name} count nodes".replace("_", " ")
            visualize_glued_graph(model.G_base, image_path, title=title)
            print(f"saved: {image_path}")
