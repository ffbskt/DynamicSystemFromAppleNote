from __future__ import annotations

from collections import defaultdict, deque
import json
from pathlib import Path
from typing import Any

import networkx as nx


PALETTE = [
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

EDGE_COLORS = {
    "F": "#555555",
    "T": "#E15759",
    "Tr": "#B07AA1",
}


def _edge_step(edge_type: str, direction: int) -> tuple[float, float, float]:
    if edge_type == "T":
        return 0.0, float(direction), 0.0
    if edge_type == "Tr":
        return 0.0, 0.0, float(direction)
    return float(direction), 0.0, 0.0


def transformation_layout_3d(graph: nx.DiGraph) -> dict[Any, tuple[float, float, float]]:
    if graph.number_of_nodes() == 0:
        return {}

    start = sorted(graph.nodes, key=str)[0]
    pos = {start: (0.0, 0.0, 0.0)}
    queue = deque([start])

    while queue:
        node = queue.popleft()
        x, y, z = pos[node]

        for successor in graph.successors(node):
            if successor in pos:
                continue
            edge_type = str(graph.edges[node, successor].get("type", "F"))
            dx, dy, dz = _edge_step(edge_type, 1)
            pos[successor] = (x + dx, y + dy, z + dz)
            queue.append(successor)

        for predecessor in graph.predecessors(node):
            if predecessor in pos:
                continue
            edge_type = str(graph.edges[predecessor, node].get("type", "F"))
            dx, dy, dz = _edge_step(edge_type, -1)
            pos[predecessor] = (x + dx, y + dy, z + dz)
            queue.append(predecessor)

    for node in graph.nodes:
        if node not in pos:
            pos[node] = (float(len(pos)), 0.0, 0.0)

    buckets: dict[tuple[float, float, float], list[Any]] = defaultdict(list)
    for node, xyz in pos.items():
        buckets[xyz].append(node)

    adjusted = dict(pos)
    for xyz, nodes in buckets.items():
        if len(nodes) == 1:
            continue
        for index, node in enumerate(sorted(nodes, key=str)):
            adjusted[node] = (
                xyz[0] + (index % 5) * 0.12,
                xyz[1] + ((index // 5) % 5) * 0.12,
                xyz[2] + (index // 25) * 0.12,
            )

    return adjusted


def visualize_graph_3d(
    graph: nx.DiGraph,
    path: str | Path,
    *,
    title: str = "3D Transformation Graph",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pos = transformation_layout_3d(graph)
    node_types = sorted({str(data.get("type", "<missing>")) for _, data in graph.nodes(data=True)})
    type_to_color = {
        node_type: PALETTE[index % len(PALETTE)]
        for index, node_type in enumerate(node_types)
    }

    traces: list[dict[str, Any]] = []
    for edge_type in sorted({str(data.get("type", "<missing>")) for _, _, data in graph.edges(data=True)}):
        xs, ys, zs = [], [], []
        for source, target, data in graph.edges(data=True):
            if str(data.get("type", "<missing>")) != edge_type:
                continue
            sx, sy, sz = pos[source]
            tx, ty, tz = pos[target]
            xs.extend([sx, tx, None])
            ys.extend([sy, ty, None])
            zs.extend([sz, tz, None])
        traces.append({
            "type": "scatter3d",
            "x": xs,
            "y": ys,
            "z": zs,
            "mode": "lines",
            "name": f"edge {edge_type}",
            "line": {
                "color": EDGE_COLORS.get(edge_type, "#777777"),
                "width": 6 if edge_type == "Tr" else 4 if edge_type == "T" else 3,
            },
            "hoverinfo": "name",
        })

    for node_type in node_types:
        nodes = [
            node for node, data in graph.nodes(data=True)
            if str(data.get("type", "<missing>")) == node_type
        ]
        traces.append({
            "type": "scatter3d",
            "x": [pos[node][0] for node in nodes],
            "y": [pos[node][1] for node in nodes],
            "z": [pos[node][2] for node in nodes],
            "mode": "markers+text",
            "name": f"type {node_type}",
            "text": [str(graph.nodes[node].get("label", node)) for node in nodes],
            "textposition": "top center",
            "marker": {
                "size": [
                    8 + min(int(graph.nodes[node].get("count", 1)), 20)
                    for node in nodes
                ],
                "color": type_to_color[node_type],
                "line": {"color": "#222222", "width": 1},
                "opacity": 0.94,
            },
            "customdata": [str(node) for node in nodes],
            "hovertemplate": (
                "id=%{customdata}<br>"
                "label=%{text}<br>"
                f"type={node_type}<extra></extra>"
            ),
        })

    layout = {
        "title": title,
        "showlegend": True,
        "scene": {
            "xaxis": {"title": "F / sequence"},
            "yaxis": {"title": "T / abstraction"},
            "zaxis": {"title": "Tr / transformation"},
            "aspectmode": "data",
        },
        "margin": {"l": 0, "r": 0, "t": 42, "b": 0},
        "template": "plotly_white",
    }
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    html, body, #graph {{ width: 100%; height: 100%; margin: 0; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  </style>
</head>
<body>
  <div id="graph"></div>
  <script>
    const data = {json.dumps(traces)};
    const layout = {json.dumps(layout)};
    Plotly.newPlot("graph", data, layout, {{responsive: true}});
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path
