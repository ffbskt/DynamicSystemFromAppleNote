from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import networkx as nx


class NodeCollection:
    """Copied from Collections.py and kept local for the Steppy toy module."""

    def __init__(self):
        self.nodes_collection = {}
        self.type2nodes = defaultdict(list)
        self.label2nodes = defaultdict(list)

    def __getitem__(self, key):
        return self.nodes_collection[key]

    def __contains__(self, key):
        return key in self.nodes_collection

    def __setitem__(self, key, value):
        self.nodes_collection[key] = value
        self.type2nodes[value["type"]].append(key)
        self.label2nodes[value["label"]].append(key)

    def __len__(self):
        return len(self.nodes_collection)

    def add_new_node(self, node_data):
        node_id = len(self.nodes_collection)
        self.nodes_collection[node_id] = node_data
        for data_name in ["type", "label"]:
            if data_name in node_data:
                getattr(self, data_name + "2nodes")[node_data[data_name]].append(node_id)
        return node_id


class Model:
    def __init__(self):
        self.NC = NodeCollection()
        self.G_base = nx.DiGraph()
        self.G_current = self.G_base.copy()

    def load_graph(self, G: nx.DiGraph) -> None:
        self.NC = NodeCollection()
        self.G_base = G.copy()
        self.G_current = self.G_base.copy()
        for node_id, data in self.G_base.nodes(data=True):
            self.NC[node_id] = dict(data)

    def _add_node(self, G: nx.DiGraph, node_data: Dict[str, Any]) -> int:
        node_id = self.NC.add_new_node(dict(node_data))
        G.add_node(node_id, **dict(node_data))
        return node_id

    def input(
        self,
        obs: Any = None,
        act: Any = None,
        reward: Any = None,
        done: Any = None,
        obs_data: Dict[str, Any] | None = None,
    ) -> nx.DiGraph:
        """
        Add one toy transition line to G_base:
            obs -> act -> rew -> done
        """
        if obs_data is not None:
            obs = obs_data.get("obs")
            act = obs_data.get("act")
            reward = obs_data.get("reward")
            done = obs_data.get("done")

        data_map = {"obs": obs, "act": act, "reward": reward, "done": done}
        missing = [k for k, v in data_map.items() if v is None]
        if missing:
            raise ValueError(f"Missing input fields: {', '.join(missing)}")

        obs_node = self._add_node(self.G_base, {"type": "obs", "label": str(obs)})
        act_node = self._add_node(self.G_base, {"type": "act", "label": str(act)})
        rew_node = self._add_node(self.G_base, {"type": "rew", "label": str(reward)})
        done_node = self._add_node(self.G_base, {"type": "done", "label": str(done)})

        self.G_base.add_edge(obs_node, act_node, type="F")
        self.G_base.add_edge(act_node, rew_node, type="F")
        self.G_base.add_edge(rew_node, done_node, type="F")

        self.G_current = self.G_base.copy()
        return self.G_base

    def lift_type_and_label_to_property_nodes(
        self,
        G: nx.DiGraph | None = None,
        save_tl: bool = True,
        update_current: bool = True,
    ) -> nx.DiGraph:
        """
        DFS2-style lift, but every new property node is created through NC.
        """
        if G is None:
            G = self.G_current
        H = G.copy()

        node_types: Set[Any] = set()
        node_labels: Set[Any] = set()
        node_props: Dict[Any, Tuple[Any, Any]] = {}

        for n, data in list(H.nodes(data=True)):
            t = data.get("type")
            l = data.get("label")
            node_props[n] = (t, l)
            if t is not None:
                node_types.add(t)
            if l is not None:
                node_labels.add(l)

        type_nodes = {}
        label_nodes = {}

        for t in sorted(node_types, key=str):
            node_id = self._add_node(H, {"type": "type", "label": t})
            type_nodes[t] = node_id

        for l in sorted(node_labels, key=str):
            node_id = self._add_node(H, {"type": "label", "label": l})
            label_nodes[l] = node_id

        seen_type_label_pairs: Set[Tuple[Any, Any]] = set()

        for n, (t, l) in node_props.items():
            if not save_tl:
                if "type" in H.nodes[n]:
                    del H.nodes[n]["type"]
                if "label" in H.nodes[n]:
                    del H.nodes[n]["label"]

            if t is not None:
                H.add_edge(n, type_nodes[t], type="T", role="type")

            if l is not None:
                H.add_edge(n, label_nodes[l], type="T", role="label")

            if t is not None and l is not None:
                seen_type_label_pairs.add((t, l))

        for t, l in seen_type_label_pairs:
            if not H.has_edge(type_nodes[t], label_nodes[l]):
                H.add_edge(type_nodes[t], label_nodes[l], type="T", role="type-label")

        if update_current:
            self.G_current = H
        return H

    def g2eng(
        self,
        G: nx.DiGraph | nx.MultiDiGraph | None = None,
        update_current: bool = True,
    ) -> nx.DiGraph | nx.MultiDiGraph:
        """
        DFS2 g2eng adapted to allocate every EN node through NC.
        """
        if G is None:
            G = self.G_current

        if not isinstance(G, (nx.DiGraph, nx.MultiDiGraph)):
            raise TypeError("g2eng supports only nx.DiGraph or nx.MultiDiGraph.")

        H = G.copy()

        if isinstance(H, nx.MultiDiGraph):
            edges = list(H.edges(keys=True, data=True))
            for _, (u, v, k, data) in enumerate(edges):
                if H.has_edge(u, v, key=k):
                    H.remove_edge(u, v, key=k)

                en = self._add_node(H, {"type": "EN", "label": "EN"})
                attrs = dict(data) if data else {}
                H.add_edge(u, en, **attrs)
                H.add_edge(en, v, **attrs)
        else:
            edges = list(H.edges(data=True))
            for _, (u, v, data) in enumerate(edges):
                if H.has_edge(u, v):
                    H.remove_edge(u, v)

                en = self._add_node(H, {"type": "EN", "label": "EN"})
                attrs = dict(data) if data else {}
                H.add_edge(u, en, **attrs)
                H.add_edge(en, v, **attrs)

        if update_current:
            self.G_current = H
        return H

    def eng2g(
        self,
        G: nx.DiGraph | nx.MultiDiGraph | None = None,
        *,
        type_attr: str = "type",
        update_current: bool = True,
    ) -> nx.DiGraph | nx.MultiDiGraph:
        """
        DFS2 eng2g kept as graph rewrite. It does not create nodes, so NC is unchanged.
        """
        if G is None:
            G = self.G_current

        H = G.copy()
        en_nodes = [
            n for n, d in H.nodes(data=True)
            if d.get(type_attr) in ("EN", "noEN")
        ]

        for en in en_nodes:
            if en not in H:
                continue

            t = H.nodes[en].get(type_attr)
            if t == "noEN":
                H.remove_node(en)
                continue

            in_edges = list(H.in_edges(en, keys=True, data=True)) if isinstance(H, nx.MultiDiGraph) else list(H.in_edges(en, data=True))
            out_edges = list(H.out_edges(en, keys=True, data=True)) if isinstance(H, nx.MultiDiGraph) else list(H.out_edges(en, data=True))

            if not in_edges or not out_edges:
                H.remove_node(en)
                continue

            if isinstance(H, nx.MultiDiGraph):
                v, _, _, attr = in_edges[0]
                _, u, _, _ = out_edges[0]
                H.add_edge(v, u, **(attr or {}))
            else:
                v, _, attr = in_edges[0]
                _, u, _ = out_edges[0]
                H.add_edge(v, u, **(attr or {}))

            H.remove_node(en)

        if update_current:
            self.G_current = H
        return H

    def to_en_graph(self, save_tl: bool = False) -> nx.DiGraph:
        lifted = self.lift_type_and_label_to_property_nodes(save_tl=save_tl, update_current=False)
        return self.g2eng(lifted, update_current=True)


def visualize_glued_graph(
    G: nx.Graph,
    path: str | Path,
    *,
    title: str = "Glued Graph",
    seed: int = 7,
    figsize: tuple[int, int] = (16, 11),
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    node_types = sorted({str(data.get("type", "<missing>")) for _, data in G.nodes(data=True)})
    palette = [
        "#4E79A7",
        "#F28E2B",
        "#59A14F",
        "#E15759",
        "#76B7B2",
        "#EDC948",
        "#B07AA1",
        "#FF9DA7",
        "#9C755F",
        "#BAB0AC",
    ]
    type_to_color = {node_type: palette[i % len(palette)] for i, node_type in enumerate(node_types)}
    node_colors = [type_to_color[str(data.get("type", "<missing>"))] for _, data in G.nodes(data=True)]
    node_sizes = [520 + min(int(data.get("count", 1)), 260) * 5 for _, data in G.nodes(data=True)]

    labels = {}
    for node, data in G.nodes(data=True):
        node_type = data.get("type", "?")
        label = data.get("label", node)
        count = data.get("count")
        labels[node] = f"{node_type}:{label}\n{node}"
        if count is not None:
            labels[node] += f" x{count}"

    weights = [max(1, data.get("weight", 1)) for _, _, data in G.edges(data=True)]
    max_weight = max(weights, default=1)
    edge_widths = [0.8 + 4.2 * (weight / max_weight) for weight in weights]
    edge_labels = {
        (source, target): str(data.get("weight", 1))
        for source, target, data in G.edges(data=True)
        if data.get("weight", 1) > 1
    }

    def type_rank(node: Any) -> tuple[int, str]:
        data = G.nodes[node]
        node_type = str(data.get("type", "<missing>"))
        order = {"obs": 0, "act": 1, "rew": 2, "done": 3, "EN": 4, "type": 5, "label": 6}
        return order.get(node_type, 99), str(node)

    ordered_nodes = sorted(G.nodes(), key=type_rank)
    shell_groups = []
    for node_type in ["obs", "act", "rew", "done", "EN", "type", "label"]:
        group = [node for node in ordered_nodes if str(G.nodes[node].get("type")) == node_type]
        if group:
            shell_groups.append(group)
    other = [node for node in ordered_nodes if str(G.nodes[node].get("type")) not in {"obs", "act", "rew", "done", "EN", "type", "label"}]
    if other:
        shell_groups.append(other)

    shell_pos = nx.shell_layout(G, nlist=shell_groups, scale=6.0)
    pos = nx.spring_layout(
        G,
        pos=shell_pos,
        seed=seed,
        k=2.4,
        weight=None,
        iterations=500,
        scale=7.0,
    )

    # Push nodes apart after spring layout. This is intentionally simple and
    # deterministic; it only needs to make small glued graphs readable.
    min_dist = 1.15
    for _ in range(120):
        moved = False
        nodes = list(G.nodes())
        for i, source in enumerate(nodes):
            for target in nodes[i + 1:]:
                dx = pos[target][0] - pos[source][0]
                dy = pos[target][1] - pos[source][1]
                dist = math.hypot(dx, dy)
                if dist >= min_dist:
                    continue
                if dist == 0:
                    dx, dy, dist = 0.01, 0.01, math.hypot(0.01, 0.01)
                push = (min_dist - dist) / 2.0
                ux, uy = dx / dist, dy / dist
                pos[source][0] -= ux * push
                pos[source][1] -= uy * push
                pos[target][0] += ux * push
                pos[target][1] += uy * push
                moved = True
        if not moved:
            break

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, fontsize=18, pad=18)
    ax.axis("off")

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        width=edge_widths,
        arrows=True,
        arrowsize=18,
        alpha=0.45,
        edge_color="#555555",
        connectionstyle="arc3,rad=0.12",
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#222222",
        linewidths=1.2,
        alpha=0.94,
    )
    label_pos = {node: (xy[0], xy[1] + 0.18) for node, xy in pos.items()}
    nx.draw_networkx_labels(G, label_pos, labels=labels, ax=ax, font_size=7, font_color="#111111")
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        ax=ax,
        font_size=7,
        label_pos=0.55,
        rotate=False,
        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75},
    )

    legend_items = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=node_type,
            markerfacecolor=color,
            markeredgecolor="#222222",
            markersize=10,
        )
        for node_type, color in type_to_color.items()
    ]
    ax.legend(
        handles=legend_items,
        title="node type",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
