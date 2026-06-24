from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import networkx as nx


def apply_square_layout(graph: nx.Graph, focus: Any | None = None) -> dict[Any, tuple[float, float]]:
    """Place nodes into stable type columns for readable example diagrams."""
    type_columns = {
        "$S": 0,
        "action_option": 1,
        "pointer": 2,
        "$Ep": 3,
        "$Ea": 4,
        "$Etr": 5,
        "func": 5,
        "node": 6,
        "act": 6,
        "obs": 7,
        "rew": 8,
        "done": 9,
        "done_status": 10,
        "En": 11,
        "count": 12,
        "max_num": 12,
        "connection_type": 13,
        "loop": 14,
    }
    groups: dict[int, list[Any]] = {}
    for node, data in graph.nodes(data=True):
        column = type_columns.get(str(data.get("type")), 15)
        if node == focus:
            column = 5
        groups.setdefault(column, []).append(node)

    pos: dict[Any, tuple[float, float]] = {}
    for column, nodes in sorted(groups.items()):
        ordered = sorted(nodes, key=lambda node: _node_order_key(graph, node))
        count = max(len(ordered), 1)
        for index, node in enumerate(ordered):
            y = -index + (count - 1) / 2
            pos[node] = (float(column), float(y))
    nx.set_node_attributes(graph, pos, "pos")
    return pos


def transformation_neighborhood_view(
    graph_or_model: Any,
    etr_id: Any,
    *,
    radius: int = 3,
) -> nx.Graph:
    """Return a radius-limited `$Etr` neighborhood with quadrant positions."""
    graph = graph_or_model.G_base if hasattr(graph_or_model, "G_base") else graph_or_model
    if etr_id not in graph:
        raise KeyError(f"Etr node not found: {etr_id!r}")

    undirected = graph.to_undirected()
    distances = nx.single_source_shortest_path_length(undirected, etr_id, cutoff=radius)
    neighborhood = graph.subgraph(distances.keys()).copy()
    pos = transformation_neighborhood_pos(neighborhood, etr_id)
    nx.set_node_attributes(neighborhood, pos, "pos")
    return neighborhood


def transformation_neighborhood_pos(graph: nx.DiGraph, etr_id: Any) -> dict[Any, tuple[float, float]]:
    """Square quadrant layout for one transformation neighborhood.

    Quadrants:
    input concrete nodes     x < 0, y > 1
    input $Ea                x <= 0, y = 1
    $Ep and pattern nodes    x > 0, y > 0
    $Etr and transform nodes x > 0, y <= 0
    output $Ea               x <= 0, y = 0
    output concrete nodes    x < 0, y < 0
    """
    ep_nodes = sorted(
        (
            source
            for source in graph.predecessors(etr_id)
            if graph.edges[source, etr_id].get("type") == "Tr"
            and graph.nodes[source].get("type") == "$Ep"
        ),
        key=str,
    )
    ep_node = ep_nodes[0] if ep_nodes else None

    input_ea_nodes = []
    if ep_node is not None:
        input_ea_nodes = sorted(
            (
                source
                for source in graph.predecessors(ep_node)
                if graph.edges[source, ep_node].get("type") == "T"
                and graph.nodes[source].get("type") == "$Ea"
            ),
            key=str,
        )

    output_ea_nodes = sorted(
        (
            target
            for target in graph.successors(etr_id)
            if graph.edges[etr_id, target].get("type") == "O"
            and graph.nodes[target].get("type") == "$Ea"
        ),
        key=str,
    )

    pattern_nodes = _pattern_members(graph, ep_node) if ep_node is not None else []
    transform_nodes = _aggregation_members(graph, etr_id)
    input_nodes_by_ea = {ea_node: _aggregation_members(graph, ea_node) for ea_node in input_ea_nodes}
    output_nodes_by_ea = {ea_node: _aggregation_members(graph, ea_node) for ea_node in output_ea_nodes}

    pos: dict[Any, tuple[float, float]] = {}

    for index, ea_node in enumerate(input_ea_nodes):
        pos[ea_node] = (-float(index), 1.0)
        _place_nodes_in_cluster(
            pos,
            input_nodes_by_ea[ea_node],
            center=(-0.75 - index * 1.5, 2.2),
            width=0.9,
            row_step=0.65,
        )

    for index, ea_node in enumerate(output_ea_nodes):
        pos[ea_node] = (-float(index), 0.0)
        _place_nodes_in_cluster(
            pos,
            output_nodes_by_ea[ea_node],
            center=(-0.75 - index * 1.5, -1.2),
            width=0.9,
            row_step=0.65,
        )

    if ep_node is not None:
        pos[ep_node] = (1.0, 1.0)
    pos[etr_id] = (1.0, 0.0)

    _place_nodes_in_cluster(pos, pattern_nodes, center=(2.4, 2.2), width=1.4, row_step=0.65)
    _place_nodes_in_cluster(pos, transform_nodes, center=(2.4, -1.2), width=1.4, row_step=0.65)

    remaining_nodes = [node for node in graph.nodes if node not in pos]
    if remaining_nodes:
        _place_nodes_in_cluster(
            pos,
            sorted(remaining_nodes, key=str),
            center=(0.0, 0.0),
            width=3.0,
            row_step=0.8,
        )
    return pos


def visualize_transformation_neighborhood(
    graph_or_model: Any,
    etr_id: Any,
    path: str | Path,
    *,
    title: str = "Transformation Neighborhood",
    radius: int = 3,
    figsize: tuple[int, int] = (16, 11),
) -> Path:
    """Render a transformation neighborhood using the square quadrant layout."""
    view = transformation_neighborhood_view(graph_or_model, etr_id, radius=radius)
    return visualize_graph(view, path, title=title, figsize=figsize)


def visualize_graph(
    graph: nx.Graph,
    path: str | Path,
    *,
    title: str = "Graph",
    figsize: tuple[int, int] = (16, 11),
    seed: int = 7,
) -> Path:
    """Render a graph to PNG, respecting existing `pos` node attributes."""
    warnings.filterwarnings("ignore", message=".*deprecated.*", category=Warning)
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    draw_graph = graph.copy()
    if _all_nodes_have_2d_pos(draw_graph):
        pos = {
            node: (float(data["pos"][0]), float(data["pos"][1]))
            for node, data in draw_graph.nodes(data=True)
        }
    else:
        apply_square_layout(draw_graph)
        if _all_nodes_have_2d_pos(draw_graph):
            pos = {
                node: (float(data["pos"][0]), float(data["pos"][1]))
                for node, data in draw_graph.nodes(data=True)
            }
        else:
            pos = nx.spring_layout(draw_graph, seed=seed, weight=None)

    node_types = sorted({str(data.get("type", "<missing>")) for _, data in draw_graph.nodes(data=True)})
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
    type_to_color = {node_type: palette[index % len(palette)] for index, node_type in enumerate(node_types)}
    node_colors = [type_to_color[str(data.get("type", "<missing>"))] for _, data in draw_graph.nodes(data=True)]
    labels = {
        node: f"{data.get('type', '?')}:{data.get('label', node)}\n{node}"
        for node, data in draw_graph.nodes(data=True)
    }
    edge_labels = {
        (source, target): _edge_label(data)
        for source, target, data in draw_graph.edges(data=True)
        if _edge_label(data)
    }

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, fontsize=18, pad=18)
    ax.axis("off")
    nx.draw_networkx_edges(
        draw_graph,
        pos,
        ax=ax,
        arrows=True,
        arrowsize=18,
        width=1.8,
        alpha=0.48,
        edge_color="#555555",
        connectionstyle="arc3,rad=0.12",
    )
    nx.draw_networkx_nodes(
        draw_graph,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=1050,
        edgecolors="#222222",
        linewidths=1.2,
        alpha=0.96,
    )
    label_pos = {node: (xy[0], xy[1] + 0.16) for node, xy in pos.items()}
    nx.draw_networkx_labels(draw_graph, label_pos, labels=labels, ax=ax, font_size=7, font_color="#111111")
    nx.draw_networkx_edge_labels(
        draw_graph,
        pos,
        edge_labels=edge_labels,
        ax=ax,
        font_size=7,
        label_pos=0.55,
        rotate=False,
        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.78},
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
    if legend_items:
        ax.legend(handles=legend_items, title="node type", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _node_order_key(graph: nx.Graph, node: Any) -> tuple[int, str, str, str]:
    data = graph.nodes[node]
    step = data.get("step", -1)
    step_text = str(step)
    step_value = int(step_text) if step_text.lstrip("-").isdigit() else -1
    return step_value, str(data.get("type")), str(data.get("label")), str(node)


def _all_nodes_have_2d_pos(graph: nx.Graph) -> bool:
    for _, data in graph.nodes(data=True):
        pos = data.get("pos")
        if not isinstance(pos, (tuple, list)) or len(pos) != 2:
            return False
    return graph.number_of_nodes() > 0


def _edge_label(data: dict[str, Any]) -> str:
    edge_type = data.get("type")
    role = data.get("role")
    if edge_type and role:
        return f"{edge_type}:{role}"
    if edge_type:
        return str(edge_type)
    if role:
        return str(role)
    return ""


def _aggregation_members(graph: nx.DiGraph, aggregation_id: Any) -> list[Any]:
    if aggregation_id not in graph:
        return []
    return sorted(
        (
            source
            for source in graph.predecessors(aggregation_id)
            if graph.edges[source, aggregation_id].get("type") == "T"
        ),
        key=str,
    )


def _pattern_members(graph: nx.DiGraph, pattern_id: Any) -> list[Any]:
    if pattern_id not in graph:
        return []
    return sorted(
        (
            target
            for target in graph.successors(pattern_id)
            if graph.edges[pattern_id, target].get("type") == "T"
        ),
        key=str,
    )


def _place_nodes_in_cluster(
    pos: dict[Any, tuple[float, float]],
    nodes: list[Any],
    *,
    center: tuple[float, float],
    width: float,
    row_step: float,
) -> None:
    if not nodes:
        return
    columns = max(1, math.ceil(math.sqrt(len(nodes))))
    x_step = width / max(columns - 1, 1)
    rows = math.ceil(len(nodes) / columns)
    for index, node in enumerate(nodes):
        row = index // columns
        column = index % columns
        row_width = min(columns, len(nodes) - row * columns)
        x_offset = (column - (row_width - 1) / 2.0) * x_step
        y_offset = ((rows - 1) / 2.0 - row) * row_step
        pos[node] = (center[0] + x_offset, center[1] + y_offset)
