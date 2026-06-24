from __future__ import annotations

import networkx as nx

if __package__:
    from .helpers import check_example_module, make_label_sequence_model, save_final_png
else:
    from helpers import check_example_module, make_label_sequence_model, save_final_png

NAME = "x1_x2_to_x1_x2_x2"
PATTERN_TO_TRANSFORM = [(0, "x1"), (1, "x2a"), (1, "x2b")]


def initial_model():
    return make_label_sequence_model(["a", "b"])


def pattern_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("x1", label="$X1", type="$X")
    graph.add_node("x2", label="$X2", type="$X")
    graph.add_edge("x1", "x2", type="N")
    return graph


def transform_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("x1", label="$X1", type="$X")
    graph.add_node("x2a", label="$X2", type="$X")
    graph.add_node("x2b", label="$X2", type="$X")
    graph.add_edge("x1", "x2a", type="N")
    graph.add_edge("x2a", "x2b", type="N")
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
        (2, {"label": "$X1", "type": "$X"}),
        (3, {"label": "$X2", "type": "$X"}),
        (4, {"label": "$Ep", "type": "$Ep"}),
        (5, {"label": "$Ea", "type": "$Ea"}),
        (6, {"label": "$X1", "type": "$X"}),
        (7, {"label": "$X2", "type": "$X"}),
        (8, {"label": "$X2", "type": "$X"}),
        (9, {"label": "$Etr", "type": "$Etr"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (0, 5, {"type": "T"}),
        (0, 2, {"type": "M"}),
        (1, 5, {"type": "T"}),
        (1, 3, {"type": "M"}),
        (2, 3, {"type": "N"}),
        (2, 6, {"type": "Tr"}),
        (3, 7, {"type": "Tr"}),
        (3, 8, {"type": "Tr"}),
        (4, 2, {"type": "T"}),
        (4, 3, {"type": "T"}),
        (4, 9, {"type": "Tr"}),
        (5, 4, {"type": "T"}),
        (6, 7, {"type": "N"}),
        (6, 9, {"type": "T"}),
        (7, 8, {"type": "N"}),
        (7, 9, {"type": "T"}),
        (8, 9, {"type": "T"}),
    ],
}


FINAL_RESULT_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node"}),
        (1, {"label": "b", "type": "node"}),
        (2, {"label": "$X1", "type": "$X"}),
        (3, {"label": "$X2", "type": "$X"}),
        (4, {"label": "$Ep", "type": "$Ep"}),
        (5, {"label": "$Ea", "type": "$Ea"}),
        (6, {"label": "$X1", "type": "$X"}),
        (7, {"label": "$X2", "type": "$X"}),
        (8, {"label": "$X2", "type": "$X"}),
        (9, {"label": "$Etr", "type": "$Etr"}),
        (10, {"label": "a", "type": "node"}),
        (11, {"label": "b", "type": "node"}),
        (12, {"label": "b", "type": "node"}),
        (13, {"label": "$Ea", "type": "$Ea"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (0, 5, {"type": "T"}),
        (0, 2, {"type": "M"}),
        (1, 5, {"type": "T"}),
        (1, 3, {"type": "M"}),
        (2, 3, {"type": "N"}),
        (2, 6, {"type": "Tr"}),
        (3, 7, {"type": "Tr"}),
        (3, 8, {"type": "Tr"}),
        (4, 2, {"type": "T"}),
        (4, 3, {"type": "T"}),
        (4, 9, {"type": "Tr"}),
        (5, 4, {"type": "T"}),
        (5, 13, {"type": "Tr"}),
        (6, 7, {"type": "N"}),
        (6, 9, {"type": "T"}),
        (6, 10, {"type": "M"}),
        (7, 8, {"type": "N"}),
        (7, 9, {"type": "T"}),
        (7, 11, {"type": "M"}),
        (8, 9, {"type": "T"}),
        (8, 12, {"type": "M"}),
        (9, 13, {"type": "O"}),
        (10, 11, {"type": "N"}),
        (10, 13, {"type": "T"}),
        (11, 12, {"type": "N"}),
        (11, 13, {"type": "T"}),
        (12, 13, {"type": "T"}),
    ],
}


def run() -> None:
    import sys
    check_example_module(sys.modules[__name__])
    output_path = save_final_png(sys.modules[__name__])
    print(f"saved: {output_path}")


if __name__ == "__main__":
    run()
