from __future__ import annotations

import networkx as nx

if __package__:
    from .helpers import check_example_module, make_label_sequence_model, save_final_png
else:
    from helpers import check_example_module, make_label_sequence_model, save_final_png

NAME = "hamabm_ab_to_cc"
PATTERN_TO_TRANSFORM = [(0, "c1"), (1, "c2")]


def initial_model():
    return make_label_sequence_model(["h", "a", "m", "a", "b", "m"])


def pattern_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", label="a", type="node")
    graph.add_node("b", label="b", type="node")
    graph.add_edge("a", "b", type="N")
    return graph


def transform_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("c1", label="c", type="node")
    graph.add_node("c2", label="c", type="node")
    graph.add_edge("c1", "c2", type="N")
    return graph


INITIAL_GRAPH = {
    "nodes": [
        (0, {"label": "h", "type": "node"}),
        (1, {"label": "a", "type": "node"}),
        (2, {"label": "m", "type": "node"}),
        (3, {"label": "a", "type": "node"}),
        (4, {"label": "b", "type": "node"}),
        (5, {"label": "m", "type": "node"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (1, 2, {"type": "N"}),
        (2, 3, {"type": "N"}),
        (3, 4, {"type": "N"}),
        (4, 5, {"type": "N"}),
    ],
}


FULL_TRANSFORMATION_GRAPH = {
    "nodes": [
        (0, {"label": "h", "type": "node"}),
        (1, {"label": "a", "type": "node"}),
        (2, {"label": "m", "type": "node"}),
        (3, {"label": "a", "type": "node"}),
        (4, {"label": "b", "type": "node"}),
        (5, {"label": "m", "type": "node"}),
        (6, {"label": "a", "type": "node"}),
        (7, {"label": "b", "type": "node"}),
        (8, {"label": "$Ep", "type": "$Ep"}),
        (9, {"label": "$Ea", "type": "$Ea"}),
        (10, {"label": "c", "type": "node"}),
        (11, {"label": "c", "type": "node"}),
        (12, {"label": "$Etr", "type": "$Etr"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (1, 2, {"type": "N"}),
        (2, 3, {"type": "N"}),
        (3, 4, {"type": "N"}),
        (3, 9, {"type": "T"}),
        (3, 6, {"type": "M"}),
        (4, 5, {"type": "N"}),
        (4, 9, {"type": "T"}),
        (4, 7, {"type": "M"}),
        (6, 7, {"type": "N"}),
        (6, 10, {"type": "Tr"}),
        (7, 11, {"type": "Tr"}),
        (8, 6, {"type": "T"}),
        (8, 7, {"type": "T"}),
        (8, 12, {"type": "Tr"}),
        (9, 8, {"type": "T"}),
        (10, 11, {"type": "N"}),
        (10, 12, {"type": "T"}),
        (11, 12, {"type": "T"}),
    ],
}


FINAL_RESULT_GRAPH = {
    "nodes": [
        (0, {"label": "h", "type": "node"}),
        (1, {"label": "a", "type": "node"}),
        (2, {"label": "m", "type": "node"}),
        (3, {"label": "a", "type": "node"}),
        (4, {"label": "b", "type": "node"}),
        (5, {"label": "m", "type": "node"}),
        (6, {"label": "a", "type": "node"}),
        (7, {"label": "b", "type": "node"}),
        (8, {"label": "$Ep", "type": "$Ep"}),
        (9, {"label": "$Ea", "type": "$Ea"}),
        (10, {"label": "c", "type": "node"}),
        (11, {"label": "c", "type": "node"}),
        (12, {"label": "$Etr", "type": "$Etr"}),
        (13, {"label": "c", "type": "node"}),
        (14, {"label": "c", "type": "node"}),
        (15, {"label": "$Ea", "type": "$Ea"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (1, 2, {"type": "N"}),
        (2, 3, {"type": "N"}),
        (2, 13, {"type": "N"}),
        (3, 4, {"type": "N"}),
        (3, 9, {"type": "T"}),
        (3, 6, {"type": "M"}),
        (4, 5, {"type": "N"}),
        (4, 9, {"type": "T"}),
        (4, 7, {"type": "M"}),
        (6, 7, {"type": "N"}),
        (6, 10, {"type": "Tr"}),
        (7, 11, {"type": "Tr"}),
        (8, 6, {"type": "T"}),
        (8, 7, {"type": "T"}),
        (8, 12, {"type": "Tr"}),
        (9, 8, {"type": "T"}),
        (9, 15, {"type": "Tr"}),
        (10, 11, {"type": "N"}),
        (10, 12, {"type": "T"}),
        (10, 13, {"type": "M"}),
        (11, 12, {"type": "T"}),
        (11, 14, {"type": "M"}),
        (12, 15, {"type": "O"}),
        (13, 14, {"type": "N"}),
        (13, 15, {"type": "T"}),
        (14, 15, {"type": "T"}),
        (14, 5, {"type": "N"}),
    ],
}


def run() -> None:
    import sys
    check_example_module(sys.modules[__name__])
    output_path = save_final_png(sys.modules[__name__])
    print(f"saved: {output_path}")


if __name__ == "__main__":
    run()
