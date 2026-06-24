from __future__ import annotations

from collections import deque
from html import escape
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

import networkx as nx


def _resolve_func_node(graph: nx.DiGraph, func_node: Any) -> Any:
    if func_node in graph:
        return func_node
    for node, data in graph.nodes(data=True):
        if data.get("type") == "func" and data.get("label") == func_node:
            return node
    raise KeyError(f"Function node not found: {func_node}")


def get_f_output(
    graph: nx.DiGraph,
    func_node: Any,
    list_nodes: Iterable[Any] | str = "All",
) -> nx.DiGraph:
    func_node = _resolve_func_node(graph, func_node)
    selected_nodes = None if list_nodes == "All" else set(list_nodes)
    transform_nodes = set()

    for occurrence_node in graph.predecessors(func_node):
        occurrence_edge = graph.edges[occurrence_node, func_node]
        occurrence_data = graph.nodes[occurrence_node]
        if occurrence_edge.get("type") != "T" or occurrence_data.get("type") != "$E":
            continue
        if occurrence_data.get("func") != func_node:
            continue
        source = occurrence_data.get("source")
        target = occurrence_data.get("target")
        if selected_nodes is not None and source not in selected_nodes and target not in selected_nodes:
            continue

        for transform_node in graph.predecessors(occurrence_node):
            transform_edge = graph.edges[transform_node, occurrence_node]
            transform_data = graph.nodes[transform_node]
            if transform_edge.get("type") == "T" and transform_data.get("type") == "$T":
                transform_nodes.add(transform_node)

    output_nodes = set()
    for transform_node in transform_nodes:
        for child in graph.successors(transform_node):
            edge_data = graph.edges[transform_node, child]
            if edge_data.get("type") == "Tr":
                output_nodes.add(child)

    queue = deque(output_nodes)
    while queue:
        node = queue.popleft()
        for successor in graph.successors(node):
            edge_data = graph.edges[node, successor]
            if edge_data.get("type") == "Tr":
                continue
            if successor not in output_nodes:
                output_nodes.add(successor)
                queue.append(successor)

    output = nx.DiGraph()
    for node in output_nodes:
        output.add_node(node, **dict(graph.nodes[node]))

    for source, target, data in graph.edges(data=True):
        if source in output_nodes and target in output_nodes and data.get("type") != "Tr":
            output.add_edge(source, target, **dict(data))

    return output


def local_subg(
    graph: nx.DiGraph,
    node_list: Iterable[Any] | Any | None = None,
    depth: int = 5,
    lim_nodes: int | None = 10,
    seed: int | None = None,
) -> nx.DiGraph:
    if graph.number_of_nodes() == 0:
        return graph.copy()

    rng = random.Random(seed)
    if node_list is None:
        start_nodes = [rng.choice(list(graph.nodes))]
    elif isinstance(node_list, (str, bytes)) or node_list in graph:
        start_nodes = [node_list]
    else:
        start_nodes = list(node_list)

    visited = set(start_nodes)
    stack = [(node, 0) for node in start_nodes if node in graph]

    while stack:
        node, current_depth = stack.pop()
        if current_depth >= depth:
            continue
        successors = list(graph.successors(node))
        predecessors = list(graph.predecessors(node))
        if lim_nodes is not None:
            if len(successors) > lim_nodes:
                successors = rng.sample(successors, lim_nodes)
            if len(predecessors) > lim_nodes:
                predecessors = rng.sample(predecessors, lim_nodes)
        neighbors = set(successors) | set(predecessors)
        for neighbor in neighbors:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            stack.append((neighbor, current_depth + 1))

    return graph.subgraph(visited).copy()


def _node_text(data: dict[str, Any], fallback: Any) -> str:
    return f"{data.get('label', fallback)}\n({data.get('type', '?')})"


def _all_nodes_have_2d_pos(G: nx.Graph) -> bool:
    if G.number_of_nodes() == 0:
        return False
    for _, data in G.nodes(data=True):
        pos = data.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            return False
        try:
            float(pos[0])
            float(pos[1])
        except (TypeError, ValueError):
            return False
    return True


def visualize_graph_1d(
    G: nx.Graph,
    path: str | Path,
    *,
    title: str = "Graph 1D",
) -> Path:
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered_nodes = list(G.nodes())
    pos = {node: (index, 0) for index, node in enumerate(ordered_nodes)}
    labels = {node: _node_text(data, node) for node, data in G.nodes(data=True)}
    edge_labels = {(source, target): data.get("type", "") for source, target, data in G.edges(data=True)}

    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.set_title(title, fontsize=13)
    ax.axis("off")
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowsize=18, width=2.0, edge_color="#555555")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#8ecae6", node_size=1800, edgecolors="#1d3557", linewidths=1.5)
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=10)
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        ax=ax,
        font_size=10,
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def visualize_graph_3d(
    G: nx.Graph,
    path: str | Path,
    *,
    title: str = "Graph 3D",
    seed: int = 7,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = nx.spring_layout(G, dim=3, seed=seed)

    nodes = [
        {
            "id": str(node),
            "label": str(data.get("label", node)),
            "type": str(data.get("type", "?")),
            "x": float(pos[node][0]),
            "y": float(pos[node][1]),
            "z": float(pos[node][2]),
        }
        for node, data in G.nodes(data=True)
    ]
    edges = [
        {
            "source": str(source),
            "target": str(target),
            "type": str(data.get("type", "")),
        }
        for source, target, data in G.edges(data=True)
    ]
    graph_json = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=True)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: #f8fafc;
      color: #111827;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{
      box-sizing: border-box;
      width: 100%;
      height: 100%;
      min-height: 520px;
      padding: 18px;
      display: grid;
      grid-template-rows: auto 1fr;
      gap: 12px;
    }}
    h1 {{
      margin: 0;
      font-size: 18px;
      font-weight: 650;
      letter-spacing: 0;
    }}
    canvas {{
      width: 100%;
      height: 100%;
      min-height: 460px;
      border: 1px solid #cbd5e1;
      background: #ffffff;
      display: block;
    }}
  </style>
</head>
<body>
  <main>
    <h1>{escape(title)}</h1>
    <canvas id="graph"></canvas>
  </main>
  <script>
    const graph = {graph_json};
    const canvas = document.getElementById("graph");
    const ctx = canvas.getContext("2d");
    let angleY = -0.72;
    let angleX = 0.42;

    function resize() {{
      const rect = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(rect.width * ratio));
      canvas.height = Math.max(1, Math.floor(rect.height * ratio));
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      draw();
    }}

    function rotate(point) {{
      const cy = Math.cos(angleY);
      const sy = Math.sin(angleY);
      const cx = Math.cos(angleX);
      const sx = Math.sin(angleX);
      const x1 = point.x * cy - point.z * sy;
      const z1 = point.x * sy + point.z * cy;
      const y1 = point.y * cx - z1 * sx;
      const z2 = point.y * sx + z1 * cx;
      return {{x: x1, y: y1, z: z2}};
    }}

    function project(point, width, height) {{
      const rotated = rotate(point);
      const scale = Math.min(width, height) * 0.34;
      const depth = 2.8 / (2.8 + rotated.z);
      return {{
        x: width / 2 + rotated.x * scale * depth,
        y: height / 2 + rotated.y * scale * depth,
        z: rotated.z,
        depth
      }};
    }}

    function drawArrow(from, to) {{
      const headLength = 12;
      const angle = Math.atan2(to.y - from.y, to.x - from.x);
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(to.x, to.y);
      ctx.lineTo(to.x - headLength * Math.cos(angle - Math.PI / 7), to.y - headLength * Math.sin(angle - Math.PI / 7));
      ctx.lineTo(to.x - headLength * Math.cos(angle + Math.PI / 7), to.y - headLength * Math.sin(angle + Math.PI / 7));
      ctx.closePath();
      ctx.fill();
    }}

    function draw() {{
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      ctx.clearRect(0, 0, width, height);
      const projected = new Map(graph.nodes.map(node => [node.id, project(node, width, height)]));

      ctx.lineWidth = 2;
      ctx.strokeStyle = "#475569";
      ctx.fillStyle = "#475569";
      ctx.font = "13px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (const edge of graph.edges) {{
        const source = projected.get(edge.source);
        const target = projected.get(edge.target);
        drawArrow(source, target);
        const mx = (source.x + target.x) / 2;
        const my = (source.y + target.y) / 2 - 14;
        ctx.fillStyle = "#334155";
        ctx.fillText(edge.type, mx, my);
        ctx.fillStyle = "#475569";
      }}

      const sortedNodes = [...graph.nodes].sort((a, b) => projected.get(a.id).z - projected.get(b.id).z);
      for (const node of sortedNodes) {{
        const p = projected.get(node.id);
        const radius = 32 * p.depth;
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = "#8ecae6";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#1d3557";
        ctx.stroke();
        ctx.fillStyle = "#111827";
        ctx.font = `${{Math.max(11, 13 * p.depth)}}px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif`;
        ctx.fillText(node.label, p.x, p.y - 5);
        ctx.font = `${{Math.max(9, 10 * p.depth)}}px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif`;
        ctx.fillStyle = "#475569";
        ctx.fillText(`(${{node.type}})`, p.x, p.y + 11);
      }}
    }}

    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    canvas.addEventListener("pointerdown", event => {{
      dragging = true;
      lastX = event.clientX;
      lastY = event.clientY;
      canvas.setPointerCapture(event.pointerId);
    }});
    canvas.addEventListener("pointermove", event => {{
      if (!dragging) return;
      const dx = event.clientX - lastX;
      const dy = event.clientY - lastY;
      lastX = event.clientX;
      lastY = event.clientY;
      angleY += dx * 0.01;
      angleX += dy * 0.01;
      draw();
    }});
    canvas.addEventListener("pointerup", () => {{
      dragging = false;
    }});
    window.addEventListener("resize", resize);
    resize();
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path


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
    edge_labels = {}
    for source, target, data in G.edges(data=True):
        edge_type = data.get("type")
        weight = data.get("weight", 1)
        if edge_type is not None:
            edge_labels[(source, target)] = str(edge_type)
        elif weight > 1:
            edge_labels[(source, target)] = str(weight)

    if _all_nodes_have_2d_pos(G):
        pos = {
            node: (float(data["pos"][0]), float(data["pos"][1]))
            for node, data in G.nodes(data=True)
        }
    else:
        def type_rank(node: Any) -> tuple[int, str]:
            data = G.nodes[node]
            node_type = str(data.get("type", "<missing>"))
            order = {
                "obs": 0,
                "act": 1,
                "rew": 2,
                "done": 3,
                "$Ea": 4,
                "$Ep": 5,
                "EN": 6,
                "type": 7,
                "label": 8,
            }
            return order.get(node_type, 99), str(node)

        ordered_nodes = sorted(G.nodes(), key=type_rank)
        shell_groups = []
        ordered_node_types = ["obs", "act", "rew", "done", "$Ea", "$Ep", "EN", "type", "label"]
        for node_type in ordered_node_types:
            group = [node for node in ordered_nodes if str(G.nodes[node].get("type")) == node_type]
            if group:
                shell_groups.append(group)
        other = [
            node
            for node in ordered_nodes
            if str(G.nodes[node].get("type")) not in set(ordered_node_types)
        ]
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


def visualize_transformation_neighborhood(
    graph_or_model: Any,
    etr_id: Any,
    path: str | Path,
    *,
    title: str = "Transformation Neighborhood",
    radius: int = 3,
    figsize: tuple[int, int] = (16, 11),
) -> Path:
    graph = graph_or_model.G_base if hasattr(graph_or_model, "G_base") else graph_or_model
    if etr_id not in graph:
        raise KeyError(f"Etr node not found: {etr_id}")

    undirected = graph.to_undirected()
    distances = nx.single_source_shortest_path_length(undirected, etr_id, cutoff=radius)
    neighborhood = graph.subgraph(distances.keys()).copy()
    pos = _transformation_neighborhood_pos(neighborhood, etr_id)
    nx.set_node_attributes(neighborhood, pos, "pos")
    return visualize_glued_graph(
        neighborhood,
        path,
        title=title,
        figsize=figsize,
    )


def _transformation_neighborhood_pos(graph: nx.DiGraph, etr_id: Any) -> dict[Any, tuple[float, float]]:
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
    input_nodes_by_ea = {
        ea_node: _aggregation_members(graph, ea_node)
        for ea_node in input_ea_nodes
    }
    output_nodes_by_ea = {
        ea_node: _aggregation_members(graph, ea_node)
        for ea_node in output_ea_nodes
    }

    pos: dict[Any, tuple[float, float]] = {}

    for index, ea_node in enumerate(input_ea_nodes):
        x = -float(index)
        pos[ea_node] = (x, 1.0)
        _place_nodes_in_cluster(
            pos,
            input_nodes_by_ea[ea_node],
            center=(-0.75 - index * 1.5, 2.2),
            width=0.9,
            row_step=0.65,
        )

    for index, ea_node in enumerate(output_ea_nodes):
        x = -float(index)
        pos[ea_node] = (x, 0.0)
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

    _place_nodes_in_cluster(
        pos,
        pattern_nodes,
        center=(2.4, 2.2),
        width=1.4,
        row_step=0.65,
    )
    _place_nodes_in_cluster(
        pos,
        transform_nodes,
        center=(2.4, -1.2),
        width=1.4,
        row_step=0.65,
    )

    used_nodes = set(pos)
    remaining_nodes = [node for node in graph.nodes if node not in used_nodes]
    if remaining_nodes:
        _place_nodes_in_cluster(
            pos,
            sorted(remaining_nodes, key=str),
            center=(0.0, 0.0),
            width=3.0,
            row_step=0.8,
        )
    return pos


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
