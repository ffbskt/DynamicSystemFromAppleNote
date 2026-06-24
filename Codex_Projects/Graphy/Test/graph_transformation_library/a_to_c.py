from __future__ import annotations

import networkx as nx

if __package__:
    from .helpers import check_example_module, make_label_sequence_model, save_final_png
else:
    from helpers import check_example_module, make_label_sequence_model, save_final_png

NAME = "a_to_c"
PATTERN_TO_TRANSFORM = [(0, "c")]


def initial_model():
    return make_label_sequence_model(["a", "b"])


def pattern_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", label="a", type="$X")
    return graph


def transform_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("c", label="c", type="node")
    return graph


INITIAL_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node"}),
        (1, {"label": "b", "type": "node"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
    ],
}


FULL_TRANSFORMATION_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node"}),
        (1, {"label": "b", "type": "node"}),
        (2, {"label": "a", "type": "$X"}),
        (3, {"label": "$Ep", "type": "$Ep"}),
        (4, {"label": "$Ea", "type": "$Ea"}),
        (5, {"label": "c", "type": "node"}),
        (6, {"label": "$Etr", "type": "$Etr"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (0, 4, {"type": "T"}),
        (0, 2, {"type": "M"}),
        (2, 5, {"type": "Tr"}),
        (3, 2, {"type": "T"}),
        (3, 6, {"type": "Tr"}),
        (4, 3, {"type": "T"}),
        (5, 6, {"type": "T"}),
    ],
}


FINAL_RESULT_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node"}),
        (1, {"label": "b", "type": "node"}),
        (2, {"label": "a", "type": "$X"}),
        (3, {"label": "$Ep", "type": "$Ep"}),
        (4, {"label": "$Ea", "type": "$Ea"}),
        (5, {"label": "c", "type": "node"}),
        (6, {"label": "$Etr", "type": "$Etr"}),
        (7, {"label": "c", "type": "node"}),
        (8, {"label": "$Ea", "type": "$Ea"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (0, 4, {"type": "T"}),
        (0, 2, {"type": "M"}),
        (2, 5, {"type": "Tr"}),
        (3, 2, {"type": "T"}),
        (3, 6, {"type": "Tr"}),
        (4, 3, {"type": "T"}),
        (4, 8, {"type": "Tr"}),
        (5, 6, {"type": "T"}),
        (5, 7, {"type": "M"}),
        (6, 8, {"type": "O"}),
        (7, 8, {"type": "T"}),
        (7, 1, {"type": "N"}),
    ],
}


def run() -> None:
    import sys
    check_example_module(sys.modules[__name__])
    output_path = save_final_png(sys.modules[__name__])
    print(f"saved: {output_path}")


if __name__ == "__main__":
    run()
