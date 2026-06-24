from __future__ import annotations

from model import Model


def make_ab_model() -> Model:
    model = Model()
    a = model.add_node(label="a", type="node")
    b = model.add_node(label="b", type="node")
    model.add_edge(a, b, type="N")
    return model


G_base = make_ab_model().G_base


if __name__ == "__main__":
    print(f"nodes: {list(G_base.nodes(data=True))}")
    print(f"edges: {list(G_base.edges(data=True))}")
    print(make_ab_model().NC.nodes_collection)
