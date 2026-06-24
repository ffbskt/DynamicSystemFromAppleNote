from __future__ import annotations

import random
from collections import Counter
from typing import Any

import networkx as nx


def expand_path(
    graph: nx.DiGraph,
    *,
    runs: int = 10,
    max_length: int = 10,
    seed: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    src_nodes = [node for node, data in graph.nodes(data=True) if data.get("type") == "src"]
    trg_nodes = [node for node, data in graph.nodes(data=True) if data.get("type") == "trg"]
    starts = [
        target
        for src in src_nodes
        for _, target, data in graph.out_edges(src, data=True)
        if data.get("type") == "N"
    ]
    targets = {
        target
        for trg in trg_nodes
        for _, target, data in graph.out_edges(trg, data=True)
        if data.get("type") == "N"
    }
    live_nodes = _reverse_reachable_semantic_nodes(graph, targets)
    outputs = []
    attempts = 0
    max_attempts = max(runs * 100, runs)
    while len(outputs) < runs and attempts < max_attempts:
        attempts += 1
        if not starts:
            break
        current = rng.choice(starts)
        path = [current]
        probability = 1.0 / len(starts)
        edge_visits: dict[Any, int] = {}
        for _step in range(max_length - 1):
            if current in targets:
                break
            outgoing = _live_outgoing(graph, current, edge_visits, live_nodes)
            if not outgoing:
                break
            total = sum(weight for _, _, weight in outgoing)
            point = rng.random() * total
            upto = 0.0
            chosen = outgoing[-1]
            for option in outgoing:
                upto += option[2]
                if point <= upto:
                    chosen = option
                    break
            edge_node, current, weight = chosen
            probability *= weight / total
            edge_visits[edge_node] = edge_visits.get(edge_node, 0) + 1
            path.append(current)
            if current in targets:
                break
        if path[-1] in targets:
            outputs.append({"path": path, "probability": probability})
    return outputs


def expand_path_dfs(
    graph: nx.DiGraph,
    *,
    max_length: int = 10,
) -> list[dict[str, Any]]:
    src_nodes = [node for node, data in graph.nodes(data=True) if data.get("type") == "src"]
    trg_nodes = [node for node, data in graph.nodes(data=True) if data.get("type") == "trg"]
    starts = [
        target
        for src in src_nodes
        for _, target, data in graph.out_edges(src, data=True)
        if data.get("type") == "N"
    ]
    targets = {
        target
        for trg in trg_nodes
        for _, target, data in graph.out_edges(trg, data=True)
        if data.get("type") == "N"
    }
    live_nodes = _reverse_reachable_semantic_nodes(graph, targets)
    outputs = []
    stack = [([start], 1.0 / max(len(starts), 1), {}) for start in starts]
    while stack:
        path, probability, edge_visits = stack.pop()
        current = path[-1]
        if current in targets:
            outputs.append({"path": path, "probability": probability})
            continue
        if len(path) >= max_length:
            continue
        outgoing = _live_outgoing(graph, current, edge_visits, live_nodes)
        total = sum(weight for _, _, weight in outgoing)
        for edge_node, target, weight in reversed(outgoing):
            visits = dict(edge_visits)
            visits[edge_node] = visits.get(edge_node, 0) + 1
            stack.append((path + [target], probability * weight / total, visits))
    return outputs


def down_path(graph: nx.DiGraph) -> nx.DiGraph:
    output = graph.copy()
    for source_ea, edge_node, edge_data in list(graph.edges(data=True)):
        if edge_data.get("type") != "N" or graph.nodes[source_ea].get("type") != "$Ea":
            continue
        if graph.nodes[edge_node].get("type") != "En":
            continue
        target_eas = [
            target
            for _, target, data in graph.out_edges(edge_node, data=True)
            if data.get("type") == "N" and graph.nodes[target].get("type") == "$Ea"
        ]
        if not target_eas:
            continue
        source_nodes = _ea_action_nodes(graph, source_ea)
        count_nodes = [
            target
            for _, target, data in graph.out_edges(edge_node, data=True)
            if data.get("type") == "N" and graph.nodes[target].get("type") == "count"
        ]
        for target_ea in target_eas:
            for source_node in source_nodes:
                for target_node in _ea_action_nodes(graph, target_ea):
                    lowered_edge = f"{edge_node}_{source_node}_{target_node}"
                    output.add_node(
                        lowered_edge,
                        label=graph.nodes[edge_node].get("label", "En"),
                        type="En",
                        weight=graph.nodes[edge_node].get("weight", edge_data.get("weight", 1.0)),
                        lowered_from=edge_node,
                    )
                    output.add_edge(source_node, lowered_edge, type="N", weight=edge_data.get("weight", 1.0))
                    output.add_edge(lowered_edge, target_node, type="N")
                    for count_node in count_nodes:
                        output.add_edge(lowered_edge, count_node, type="N")
                    output.add_edge(source_ea, lowered_edge, type="T")
                    output.add_edge(target_ea, lowered_edge, type="T")
    return output


def build_memory_family(
    memory_nodes: list[dict[str, Any]],
    memory_edges: list[dict[str, Any]],
    *,
    limit: int = 100,
    policy: str = "global_merge",
) -> nx.DiGraph:
    selected_nodes = memory_nodes[:limit]
    selected_ids = {node["id"] for node in selected_nodes}
    selected_edges = [
        edge
        for edge in memory_edges
        if edge["from"] in selected_ids and edge["to"] in selected_ids
    ]
    if policy == "global_merge":
        return _build_global_memory_family(selected_nodes, selected_edges)
    if policy == "context_subpath":
        return _build_context_memory_family(selected_nodes, selected_edges)
    raise ValueError(f"unknown memory family policy: {policy}")


def family_stats(graph: nx.DiGraph) -> dict[str, Any]:
    node_types = Counter(str(data.get("type")) for _, data in graph.nodes(data=True))
    count_labels = Counter(
        str(data.get("label"))
        for _, data in graph.nodes(data=True)
        if data.get("type") == "count"
    )
    en_count = sum(1 for _, data in graph.nodes(data=True) if data.get("type") == "En")
    missing_count = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "En" and _edge_count_limit(graph, node) is None
    ]
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "node_types": dict(sorted(node_types.items())),
        "count_labels": dict(sorted(count_labels.items())),
        "en": en_count,
        "en_missing_count": len(missing_count),
        "loops": loop_stats(graph),
    }


def build_sequence_family(labels: list[str], *, node_type: str = "node") -> nx.DiGraph:
    nodes = [
        {"id": f"m:{index}", "label": str(label), "type": node_type, "step": index, "game": 1}
        for index, label in enumerate(labels)
    ]
    edges = [
        {"from": f"m:{index}", "to": f"m:{index + 1}", "type": "N", "role": "next"}
        for index in range(len(nodes) - 1)
    ]
    return _build_context_memory_family(nodes, edges)


def loop_stats(graph: nx.DiGraph) -> list[dict[str, Any]]:
    stats = []
    for node, data in graph.nodes(data=True):
        if data.get("type") != "$Ea" or data.get("stype") != "$Ea_loop":
            continue
        count_nodes = [
            target
            for _, target, edge_data in graph.out_edges(node, data=True)
            if edge_data.get("type") == "T" and graph.nodes[target].get("type") == "count"
        ]
        member_nodes = [
            target
            for _, target, edge_data in graph.out_edges(node, data=True)
            if edge_data.get("type") == "T" and graph.nodes[target].get("type") != "count"
        ]
        stats.append(
            {
                "id": node,
                "label": data.get("label"),
                "body": data.get("body"),
                "loop_kind": data.get("loop_kind"),
                "count": graph.nodes[count_nodes[0]].get("label") if count_nodes else None,
                "members": len(member_nodes),
                "contained": [graph.nodes[member].get("label") for member in member_nodes],
            }
        )
    return stats


def _ea_action_nodes(graph: nx.DiGraph, ea_node: Any) -> list[Any]:
    return [
        target
        for _, target, data in graph.out_edges(ea_node, data=True)
        if data.get("type") == "T" and graph.nodes[target].get("type") == "act"
    ]


def _build_global_memory_family(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Ea_memory_global", label="first 100 memory global merge", type="$Ea", stype="$Ea_family")
    graph.add_node("src", label="src", type="src")
    graph.add_node("trg", label="trg", type="trg")
    graph.add_node("count_inf", label="inf", type="count")
    node_map = {}
    for node in nodes:
        family_node = _memory_token(node)
        node_map[node["id"]] = family_node
        if family_node not in graph:
            graph.add_node(
                family_node,
                label=f"{node['type']}:{node['label']}",
                type=node["type"],
                memory_label=str(node["label"]),
            )
            graph.add_edge("Ea_memory_global", family_node, type="T")
    graph.add_edge("src", node_map[nodes[0]["id"]], type="N")
    graph.add_edge("trg", node_map[nodes[-1]["id"]], type="N")

    transition_counts = Counter((node_map[edge["from"]], node_map[edge["to"]], edge.get("role", "N")) for edge in edges)
    for (source, target, role), count in sorted(transition_counts.items()):
        edge_node = f"En_{source}_{target}_{role}".replace(":", "_")
        graph.add_node(edge_node, label="En", type="En", role=role, weight=float(count), observed_count=count)
        graph.add_edge(source, edge_node, type="N", weight=float(count), role=role)
        graph.add_edge(edge_node, target, type="N", role=role)
        graph.add_edge(edge_node, "count_inf", type="N")
    return graph


def _build_context_memory_family(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Ea_memory_context", label="first 100 memory context subpath", type="$Ea", stype="$Ea_family")
    graph.add_node("src", label="src", type="src")
    graph.add_node("trg", label="trg", type="trg")
    graph.add_node("count_inf", label="inf", type="count")
    for node in nodes:
        graph.add_node(
            node["id"],
            label=f"{node['type']}:{node['label']}",
            type=node["type"],
            memory_label=str(node["label"]),
            step=node.get("step"),
            game=node.get("game"),
        )
        graph.add_edge("Ea_memory_context", node["id"], type="T")
    graph.add_edge("src", nodes[0]["id"], type="N")
    graph.add_edge("trg", nodes[-1]["id"], type="N")
    for index, edge in enumerate(edges):
        edge_node = f"En_{edge['from'].replace(':', '_')}_{edge['to'].replace(':', '_')}_{index}"
        graph.add_node(edge_node, label="En", type="En", role=edge.get("role", "N"), weight=1.0)
        graph.add_edge(edge["from"], edge_node, type="N", role=edge.get("role", "N"), weight=1.0)
        graph.add_edge(edge_node, edge["to"], type="N", role=edge.get("role", "N"))
        graph.add_edge(edge_node, "count_inf", type="N")

    _add_repeated_value_eas(graph, nodes)
    _add_repeated_pair_eas(graph, nodes, edges)
    _add_repeated_run_loop_eas(graph, nodes)
    _add_repeated_subpath_loop_eas(graph, nodes)
    return graph


def _add_repeated_value_eas(graph: nx.DiGraph, nodes: list[dict[str, Any]]) -> None:
    by_token: dict[str, list[str]] = {}
    for node in nodes:
        by_token.setdefault(_memory_token(node), []).append(node["id"])
    for token, ids in sorted(by_token.items()):
        if len(ids) < 2:
            continue
        ea = f"Ea_value_{token}".replace(":", "_")
        graph.add_node(ea, label=f"value {token} x{len(ids)}", type="$Ea", stype="$Ea_repeated_value")
        for node_id in ids:
            graph.add_edge(ea, node_id, type="T")


def _add_repeated_pair_eas(
    graph: nx.DiGraph,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> None:
    node_by_id = {node["id"]: node for node in nodes}
    by_pair: dict[tuple[str, str, str], list[tuple[str, str]]] = {}
    for edge in edges:
        source = node_by_id[edge["from"]]
        target = node_by_id[edge["to"]]
        key = (_memory_token(source), _memory_token(target), str(edge.get("role", "N")))
        by_pair.setdefault(key, []).append((edge["from"], edge["to"]))
    for (source_token, target_token, role), pairs in sorted(by_pair.items()):
        if len(pairs) < 2:
            continue
        safe = f"{source_token}_{role}_{target_token}".replace(":", "_")
        ea = f"Ea_pair_{safe}"
        graph.add_node(
            ea,
            label=f"{source_token}->{target_token} {role} x{len(pairs)}",
            type="$Ea",
            stype="$Ea_repeated_pair",
        )
        for source_id, target_id in pairs:
            graph.add_edge(ea, source_id, type="T")
            graph.add_edge(ea, target_id, type="T")


def _add_repeated_run_loop_eas(graph: nx.DiGraph, nodes: list[dict[str, Any]]) -> None:
    index = 0
    while index < len(nodes):
        token = _memory_token(nodes[index])
        end = index + 1
        while end < len(nodes) and _memory_token(nodes[end]) == token:
            end += 1
        run_len = end - index
        if run_len >= 2:
            count = run_len - 1
            count_node = _ensure_count_node(graph, str(count))
            ea = f"Ea_loop_{token}_{index}_{end - 1}".replace(":", "_")
            graph.add_node(
                ea,
                label=f"loop {token}->{token} n={count}",
                type="$Ea",
                stype="$Ea_loop",
                body=f"{token}->{token}",
                loop_kind="run",
            )
            for node in nodes[index:end]:
                graph.add_edge(ea, node["id"], type="T")
            graph.add_edge(ea, count_node, type="T")
        index = end


def _add_repeated_subpath_loop_eas(graph: nx.DiGraph, nodes: list[dict[str, Any]]) -> None:
    path_nodes = _main_path_nodes(nodes)
    tokens = [_memory_token(node) for node in path_nodes]
    candidates = []
    max_len = min(8, len(tokens) // 2)
    for length in range(2, max_len + 1):
        by_body: dict[tuple[str, ...], list[int]] = {}
        for start in range(0, len(tokens) - length + 1):
            body = tuple(tokens[start : start + length])
            by_body.setdefault(body, []).append(start)
        for body, starts in by_body.items():
            non_overlapping = _non_overlapping_starts(starts, length)
            if len(non_overlapping) >= 2:
                candidates.append((length, len(non_overlapping), body, non_overlapping))

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    seen_bodies: set[tuple[str, ...]] = set()
    for length, count, body, starts in candidates[:30]:
        if body in seen_bodies:
            continue
        seen_bodies.add(body)
        safe_body = "_".join(body).replace(":", "_").replace(".", "_")
        ea = f"Ea_loop_subpath_{safe_body}_{len(seen_bodies)}"
        count_node = _ensure_count_node(graph, str(count))
        graph.add_node(
            ea,
            label=f"loop {'->'.join(body)} x{count}",
            type="$Ea",
            stype="$Ea_loop",
            body="->".join(body),
            loop_kind="repeated_subpath",
        )
        for start in starts:
            for node in path_nodes[start : start + length]:
                graph.add_edge(ea, node["id"], type="T")
        graph.add_edge(ea, count_node, type="T")


def _main_path_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if any(node.get("type") == "rew" for node in nodes):
        return [node for node in nodes if node.get("type") != "rew"]
    return nodes


def _non_overlapping_starts(starts: list[int], length: int) -> list[int]:
    result = []
    next_allowed = -1
    for start in starts:
        if start < next_allowed:
            continue
        result.append(start)
        next_allowed = start + length
    return result


def _ensure_count_node(graph: nx.DiGraph, label: str) -> str:
    node_id = f"count_{label}".replace("<", "lt").replace(">", "gt").replace("=", "eq")
    if node_id not in graph:
        graph.add_node(node_id, label=label, type="count")
    return node_id


def _memory_token(node: dict[str, Any]) -> str:
    return f"{node['type']}:{node['label']}"


def _count_limit(label: Any) -> int | None:
    label = str(label)
    if label == "inf":
        return 10**12
    if label.startswith("<"):
        return int(label[1:])
    if label.isdigit():
        return int(label)
    return None


def _edge_count_limit(graph: nx.DiGraph, edge_node: Any) -> int | None:
    limits = [
        _count_limit(graph.nodes[count_node].get("label", ""))
        for _, count_node, data in graph.out_edges(edge_node, data=True)
        if data.get("type") == "N" and graph.nodes[count_node].get("type") == "count"
    ]
    limits = [limit for limit in limits if limit is not None]
    if not limits:
        return None
    return min(limits)


def _live_outgoing(
    graph: nx.DiGraph,
    current: Any,
    edge_visits: dict[Any, int],
    live_nodes: set[Any],
) -> list[tuple[Any, Any, float]]:
    outgoing = []
    for _, edge_node, data in graph.out_edges(current, data=True):
        if data.get("type") != "N" or graph.nodes[edge_node].get("type") != "En":
            continue
        count_limit = _edge_count_limit(graph, edge_node)
        if count_limit is None:
            continue
        if edge_visits.get(edge_node, 0) >= count_limit:
            continue
        weight = float(data.get("weight", graph.nodes[edge_node].get("weight", 1.0)))
        next_nodes = [
            target
            for _, target, next_data in graph.out_edges(edge_node, data=True)
            if next_data.get("type") == "N"
            and graph.nodes[target].get("type") not in {"count", "src", "trg", "$Ea", "En"}
            and target in live_nodes
        ]
        if next_nodes and weight > 0:
            outgoing.append((edge_node, next_nodes[0], weight))
    return outgoing


def _reverse_reachable_semantic_nodes(graph: nx.DiGraph, targets: set[Any]) -> set[Any]:
    live = set(targets)
    changed = True
    while changed:
        changed = False
        for source, edge_node, data in graph.edges(data=True):
            if data.get("type") != "N" or graph.nodes[source].get("type") in {"count", "src", "trg", "$Ea", "En"}:
                continue
            if graph.nodes[edge_node].get("type") != "En":
                continue
            next_nodes = [
                target
                for _, target, next_data in graph.out_edges(edge_node, data=True)
                if next_data.get("type") == "N"
                and graph.nodes[target].get("type") not in {"count", "src", "trg", "$Ea", "En"}
            ]
            if any(target in live for target in next_nodes) and source not in live:
                live.add(source)
                changed = True
    return live
