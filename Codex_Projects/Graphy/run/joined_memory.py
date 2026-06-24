from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx


MEMORY_TYPES = {"act", "obs", "rew", "done"}
DEFAULT_STATS_PATH = ("Ep<-Ea", "Ea<-entity", "entity<-action", "action<-AG")


@dataclass(frozen=True)
class JoinStats:
    runs: int
    memory_nodes: int
    memory_edges: int
    ag_nodes: int
    ag_action_edges: int
    inter_run_edges: int


@dataclass(frozen=True)
class GlueStats:
    ep_nodes: int
    pattern_nodes: int
    ea_nodes: int
    ep_to_pattern_edges: int
    node_to_ea_edges: int
    ea_to_ep_edges: int
    match_edges: int


@dataclass(frozen=True)
class PairGlueStats:
    pair_ep_nodes: int
    pattern_nodes: int
    pattern_edges: int
    ea_nodes: int
    ep_to_pattern_edges: int
    node_to_ea_edges: int
    ea_to_ep_edges: int
    match_edges: int
    matched_memory_edges: int


@dataclass(frozen=True)
class EdgeTransferStats:
    memory_edges: int
    pattern_edges: int
    created_edges: int
    updated_edges: int


@dataclass(frozen=True)
class HierarchyObjectStats:
    ep_node: str
    ea_node: str
    selected_nodes: int
    selected_edges: int
    node_to_ea_edges: int
    ea_to_ep_edges: int
    ep_to_pattern_edges: int
    created_edges: int
    updated_edges: int


@dataclass(frozen=True)
class EntropyStats:
    total_entropy: float
    mean_entropy: float
    weighted_entropy: float
    source_nodes: int
    decision_nodes: int
    total_weight: float
    by_node: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class StatePath:
    ag_id: str
    source: str
    target: str
    memory_path: tuple[str, ...]
    obs_path: tuple[str, ...]
    action_path: tuple[str, ...]
    memory_edges: int
    action_graph_nodes: int
    action_graph_edges: int
    pattern_size: int


def load_batch_runs(batch_dir: str | Path) -> list[dict[str, Any]]:
    """Load generated `run_*.json` fixture files."""
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(batch_dir).glob("run_*.json"))
    ]


def join_batch_runs(batch_dir: str | Path, *, connect_runs: bool = True) -> tuple[nx.MultiDiGraph, JoinStats]:
    """Load batch memories into one graph so all occurrences can be analyzed."""
    runs = load_batch_runs(batch_dir)
    graph = nx.MultiDiGraph()
    memory_nodes = 0
    memory_edges = 0
    ag_action_edges = 0
    inter_run_edges = 0
    previous_last_obs: str | None = None

    for run_index, run_data in enumerate(runs, start=1):
        ag_id = f"AG{run_index}"
        run_id = f"run_{run_index - 1:02d}"
        action_graph = run_data["action_graph"]
        action_graph_nodes = len(action_graph["nodes"])
        action_graph_edges = len(action_graph["edges"])
        graph.add_node(
            ag_id,
            label=ag_id,
            type="AG",
            run_id=run_id,
            action_graph_nodes=action_graph_nodes,
            action_graph_edges=action_graph_edges,
            pattern_size=action_graph_nodes + action_graph_edges,
        )

        id_map: dict[str, str] = {}
        for node in run_data["memory_graph"]["nodes"]:
            joined_id = _joined_node_id(run_index, node["id"])
            id_map[node["id"]] = joined_id
            attrs = {key: value for key, value in node.items() if key != "id"}
            graph.add_node(joined_id, **attrs, original_id=node["id"], run_id=run_id, ag_id=ag_id)
            memory_nodes += 1

        for edge in run_data["memory_graph"]["edges"]:
            graph.add_edge(
                id_map[edge["from"]],
                id_map[edge["to"]],
                **{key: value for key, value in edge.items() if key not in {"from", "to"}},
            )
            memory_edges += 1

        action_nodes = [
            id_map[node["id"]]
            for node in run_data["memory_graph"]["nodes"]
            if node["type"] == "act"
        ]
        for action_node in action_nodes:
            graph.add_edge(ag_id, action_node, type="T", role="AG_action", run_id=run_id)
            ag_action_edges += 1

        first_action = _first_node_of_type(graph, action_nodes, "act")
        if connect_runs and previous_last_obs is not None and first_action is not None:
            graph.add_edge(
                previous_last_obs,
                first_action,
                type="N",
                role="next_action",
                inter_run=True,
                reset_obs="0",
            )
            inter_run_edges += 1
        previous_last_obs = _last_obs_node(graph, id_map.values())

    return graph, JoinStats(
        runs=len(runs),
        memory_nodes=memory_nodes,
        memory_edges=memory_edges,
        ag_nodes=len(runs),
        ag_action_edges=ag_action_edges,
        inter_run_edges=inter_run_edges,
    )


def create_one_node_pattern(node_type: str, label: Any) -> dict[str, str]:
    """Attributes for the `$Ep` container of a one-node pattern."""
    return {"label": "$Ep", "type": "$Ep", "pattern_type": node_type, "pattern_label": str(label)}


def create_one_node_pattern_node(node_type: str, label: Any) -> dict[str, str | bool]:
    """Attributes for the copied concrete node inside a one-node pattern."""
    return {
        "label": str(label),
        "type": node_type,
        "is_pattern": True,
        "pattern_type": node_type,
        "pattern_label": str(label),
    }


def glue_one_node_patterns(graph: nx.MultiDiGraph, *, memory_types: set[str] | None = None) -> GlueStats:
    """Create one-node `$Ep/$Ea` objects for each unique memory label/type."""
    memory_types = MEMORY_TYPES if memory_types is None else memory_types
    groups: dict[tuple[str, str], list[str]] = {}
    for node, data in graph.nodes(data=True):
        if not _is_memory_entity(data, memory_types):
            continue
        node_type = data.get("type")
        groups.setdefault((str(node_type), str(data.get("label"))), []).append(node)

    ep_nodes = 0
    pattern_nodes = 0
    ea_nodes = 0
    ep_to_pattern_edges = 0
    node_to_ea_edges = 0
    ea_to_ep_edges = 0
    match_edges = 0

    for node_type, label in sorted(groups):
        ep_id = _ep_id(node_type, label)
        if ep_id not in graph:
            graph.add_node(ep_id, **create_one_node_pattern(node_type, label))
            ep_nodes += 1
        pattern_node = _pattern_node_id(node_type, label)
        if pattern_node not in graph:
            graph.add_node(pattern_node, **create_one_node_pattern_node(node_type, label))
            pattern_nodes += 1
        if not _has_t_edge(graph, ep_id, pattern_node, "pattern"):
            graph.add_edge(ep_id, pattern_node, type="T", role="pattern")
            ep_to_pattern_edges += 1

        for memory_node in sorted(groups[(node_type, label)]):
            ea_id = _ea_id(memory_node)
            if ea_id not in graph:
                graph.add_node(
                    ea_id,
                    label="$Ea",
                    type="$Ea",
                    pattern_type=node_type,
                    pattern_label=label,
                    memory_node=memory_node,
                )
                ea_nodes += 1
            if not _has_t_edge(graph, memory_node, ea_id, "Ea"):
                graph.add_edge(memory_node, ea_id, type="T", role="Ea")
                node_to_ea_edges += 1
            if not _has_t_edge(graph, ea_id, ep_id, "Ep"):
                graph.add_edge(ea_id, ep_id, type="T", role="Ep")
                ea_to_ep_edges += 1
            if not _has_match_edge(graph, memory_node, pattern_node):
                graph.add_edge(memory_node, pattern_node, type="M", role="match")
                match_edges += 1

    return GlueStats(
        ep_nodes,
        pattern_nodes,
        ea_nodes,
        ep_to_pattern_edges,
        node_to_ea_edges,
        ea_to_ep_edges,
        match_edges,
    )


def node_stats(
    graph: nx.MultiDiGraph,
    node_type: str,
    label: Any,
    *,
    path: tuple[str, ...] | list[str] = DEFAULT_STATS_PATH,
) -> dict[str, Any]:
    """Count concrete occurrences of one pattern and recover AG ownership."""
    ep_id = _ep_id(node_type, str(label))
    if ep_id not in graph:
        return {"type": node_type, "label": str(label), "total": 0, "by_ag": {}}

    by_ag: dict[str, int] = {}
    matches = follow_stats_path(graph, ep_id, tuple(path))
    for match in matches:
        ag_id = match.get("ag")
        if ag_id is not None:
            by_ag[ag_id] = by_ag.get(ag_id, 0) + 1
    return {"type": node_type, "label": str(label), "total": len(matches), "by_ag": dict(sorted(by_ag.items()))}


def agents_for_observation(
    graph: nx.MultiDiGraph,
    observation: Any,
    *,
    path: tuple[str, ...] | list[str] = DEFAULT_STATS_PATH,
) -> dict[str, int]:
    """Return which action graphs produced an observation and how often."""
    return node_stats(graph, "obs", observation, path=path)["by_ag"]


def transfer_memory_edges_to_patterns(
    graph: nx.MultiDiGraph,
    *,
    memory_types: set[str] | None = None,
    semantic_edge_types: set[str] | None = None,
) -> EdgeTransferStats:
    """Lift repeated concrete memory edges into weighted one-node pattern edges."""
    memory_types = MEMORY_TYPES if memory_types is None else memory_types
    semantic_edge_types = {"N"} if semantic_edge_types is None else semantic_edge_types
    counts: dict[tuple[str, str, str, Any], int] = {}

    for source, target, data in graph.edges(data=True):
        source_data = graph.nodes[source]
        target_data = graph.nodes[target]
        if data.get("type") not in semantic_edge_types:
            continue
        if not _is_memory_entity(source_data, memory_types) or not _is_memory_entity(target_data, memory_types):
            continue
        source_pattern = _matched_pattern_node(graph, source)
        target_pattern = _matched_pattern_node(graph, target)
        if source_pattern is None or target_pattern is None:
            continue
        key = (source_pattern, target_pattern, str(data.get("type")), data.get("role"))
        counts[key] = counts.get(key, 0) + 1

    created_edges = 0
    updated_edges = 0
    for (source_pattern, target_pattern, edge_type, role), count in sorted(counts.items(), key=lambda item: tuple(str(part) for part in item[0])):
        edge_key = _pattern_edge_key(graph, source_pattern, target_pattern, edge_type, role)
        if edge_key is None:
            graph.add_edge(
                source_pattern,
                target_pattern,
                type=edge_type,
                role=role,
                weight=count,
                count=count,
                is_pattern_edge=True,
                aggregated_from="memory_edges",
            )
            created_edges += 1
        else:
            edge_data = graph[source_pattern][target_pattern][edge_key]
            if edge_data.get("weight") != count or edge_data.get("count") != count:
                updated_edges += 1
            edge_data["weight"] = count
            edge_data["count"] = count

    return EdgeTransferStats(
        memory_edges=sum(counts.values()),
        pattern_edges=len(counts),
        created_edges=created_edges,
        updated_edges=updated_edges,
    )


def glue_obs_act_pair_patterns(graph: nx.MultiDiGraph) -> PairGlueStats:
    """Create `(current obs, action)` pattern objects from `next_action` edges."""
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for source, target, data in _memory_edges_by_role(graph, "next_action"):
        source_data = graph.nodes[source]
        target_data = graph.nodes[target]
        if source_data.get("type") != "obs" or target_data.get("type") != "act":
            continue
        key = (str(source_data.get("label")), str(target_data.get("label")))
        groups.setdefault(key, []).append((source, target))

    pair_ep_nodes = 0
    pattern_nodes = 0
    pattern_edges = 0
    ea_nodes = 0
    ep_to_pattern_edges = 0
    node_to_ea_edges = 0
    ea_to_ep_edges = 0
    match_edges = 0

    for obs_label, act_label in sorted(groups):
        ep_id = _pair_ep_id(obs_label, act_label)
        pattern_obs = _pair_pattern_node_id(obs_label, act_label, "obs")
        pattern_act = _pair_pattern_node_id(obs_label, act_label, "act")
        if ep_id not in graph:
            graph.add_node(
                ep_id,
                label="$Ep",
                type="$Ep",
                pattern_type="obs_act_pair",
                pattern_label=_pair_pattern_label(obs_label, act_label),
                pair_obs_label=obs_label,
                pair_act_label=act_label,
            )
            pair_ep_nodes += 1
        if pattern_obs not in graph:
            graph.add_node(
                pattern_obs,
                label=obs_label,
                type="obs",
                is_pattern=True,
                pattern_type="obs_act_pair",
                pattern_label=_pair_pattern_label(obs_label, act_label),
                pair_role="obs",
            )
            pattern_nodes += 1
        if pattern_act not in graph:
            graph.add_node(
                pattern_act,
                label=act_label,
                type="act",
                is_pattern=True,
                pattern_type="obs_act_pair",
                pattern_label=_pair_pattern_label(obs_label, act_label),
                pair_role="act",
            )
            pattern_nodes += 1
        if not _has_t_edge(graph, ep_id, pattern_obs, "pattern"):
            graph.add_edge(ep_id, pattern_obs, type="T", role="pattern", pair_role="obs")
            ep_to_pattern_edges += 1
        if not _has_t_edge(graph, ep_id, pattern_act, "pattern"):
            graph.add_edge(ep_id, pattern_act, type="T", role="pattern", pair_role="act")
            ep_to_pattern_edges += 1
        if _pair_definition_edge_key(graph, pattern_obs, pattern_act) is None:
            graph.add_edge(
                pattern_obs,
                pattern_act,
                type="N",
                role="next_action",
                is_pattern_edge=True,
                aggregated_from="pair_pattern_definition",
            )
            pattern_edges += 1

        for obs_node, act_node in sorted(groups[(obs_label, act_label)]):
            ea_id = _pair_ea_id(obs_node, act_node)
            if ea_id not in graph:
                graph.add_node(
                    ea_id,
                    label="$Ea",
                    type="$Ea",
                    pattern_type="obs_act_pair",
                    pattern_label=_pair_pattern_label(obs_label, act_label),
                    pair_obs_label=obs_label,
                    pair_act_label=act_label,
                    memory_source=obs_node,
                    memory_target=act_node,
                )
                ea_nodes += 1
            if not _has_t_edge(graph, obs_node, ea_id, "Ea"):
                graph.add_edge(obs_node, ea_id, type="T", role="Ea", pair_role="obs")
                node_to_ea_edges += 1
            if not _has_t_edge(graph, act_node, ea_id, "Ea"):
                graph.add_edge(act_node, ea_id, type="T", role="Ea", pair_role="act")
                node_to_ea_edges += 1
            if not _has_t_edge(graph, ea_id, ep_id, "Ep"):
                graph.add_edge(ea_id, ep_id, type="T", role="Ep")
                ea_to_ep_edges += 1
            if not _has_match_edge(graph, obs_node, pattern_obs):
                graph.add_edge(obs_node, pattern_obs, type="M", role="match", pair_role="obs")
                match_edges += 1
            if not _has_match_edge(graph, act_node, pattern_act):
                graph.add_edge(act_node, pattern_act, type="M", role="match", pair_role="act")
                match_edges += 1

    return PairGlueStats(
        pair_ep_nodes=pair_ep_nodes,
        pattern_nodes=pattern_nodes,
        pattern_edges=pattern_edges,
        ea_nodes=ea_nodes,
        ep_to_pattern_edges=ep_to_pattern_edges,
        node_to_ea_edges=node_to_ea_edges,
        ea_to_ep_edges=ea_to_ep_edges,
        match_edges=match_edges,
        matched_memory_edges=sum(len(matches) for matches in groups.values()),
    )


def transfer_obs_act_pair_edges(
    graph: nx.MultiDiGraph,
    *,
    object_id: str = "ObsActPairGraph",
) -> EdgeTransferStats:
    """Link pair objects by observed `(obs, act) -> (next_obs, next_act)` flow."""
    pair_ep_by_memory_edge = _pair_ep_by_memory_edge(graph)
    counts: dict[tuple[str, str], int] = {}

    for (obs_node, act_node), source_ep in sorted(pair_ep_by_memory_edge.items()):
        for next_obs in _memory_successors_by_role(graph, act_node, "act_obs"):
            for next_act in _memory_successors_by_role(graph, next_obs, "next_action"):
                target_ep = pair_ep_by_memory_edge.get((next_obs, next_act))
                if target_ep is None:
                    continue
                key = (source_ep, target_ep)
                counts[key] = counts.get(key, 0) + 1

    created_edges = 0
    updated_edges = 0
    for (source_ep, target_ep), count in sorted(counts.items()):
        edge_key = _pair_hierarchy_edge_key(graph, source_ep, target_ep, object_id)
        edge_attrs = {
            "type": "N",
            "role": "pair_next",
            "weight": count,
            "count": count,
            "is_hierarchy_edge": True,
            "hierarchy_level": 3,
            "aggregated_from": "pair_memory_edges",
            "object_id": object_id,
        }
        if edge_key is None:
            graph.add_edge(source_ep, target_ep, **edge_attrs)
            created_edges += 1
        else:
            edge_data = graph[source_ep][target_ep][edge_key]
            if any(edge_data.get(key) != value for key, value in edge_attrs.items()):
                updated_edges += 1
            edge_data.update(edge_attrs)

    return EdgeTransferStats(
        memory_edges=sum(counts.values()),
        pattern_edges=len(counts),
        created_edges=created_edges,
        updated_edges=updated_edges,
    )


def build_obs_act_pair_hierarchy_object(
    graph: nx.MultiDiGraph,
    *,
    object_id: str = "ObsActPairGraph",
) -> HierarchyObjectStats:
    """Select all obs-action pair `$Ep` nodes into one upper object."""
    selected_pair_ep_nodes = sorted(
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "$Ep" and data.get("pattern_type") == "obs_act_pair"
    )
    ea_id = _hierarchy_ea_id(object_id)
    ep_id = _hierarchy_ep_id(object_id)
    if ea_id not in graph:
        graph.add_node(
            ea_id,
            label="$Ea",
            type="$Ea",
            object_id=object_id,
            hierarchy_level=3,
            selected_nodes=len(selected_pair_ep_nodes),
        )
    if ep_id not in graph:
        graph.add_node(
            ep_id,
            label="$Ep",
            type="$Ep",
            object_id=object_id,
            object_type="ObsActPairGraph",
            hierarchy_level=3,
            selected_nodes=len(selected_pair_ep_nodes),
        )

    node_to_ea_edges = 0
    ep_to_pattern_edges = 0
    for pair_ep_node in selected_pair_ep_nodes:
        if not _has_t_edge(graph, pair_ep_node, ea_id, "Ea"):
            graph.add_edge(pair_ep_node, ea_id, type="T", role="Ea", hierarchy_level=3, object_id=object_id)
            node_to_ea_edges += 1
        if not _has_t_edge(graph, ep_id, pair_ep_node, "pattern"):
            graph.add_edge(ep_id, pair_ep_node, type="T", role="pattern", hierarchy_level=3, object_id=object_id)
            ep_to_pattern_edges += 1

    ea_to_ep_edges = 0
    if not _has_t_edge(graph, ea_id, ep_id, "Ep"):
        graph.add_edge(ea_id, ep_id, type="T", role="Ep", hierarchy_level=3, object_id=object_id)
        ea_to_ep_edges += 1

    return HierarchyObjectStats(
        ep_node=ep_id,
        ea_node=ea_id,
        selected_nodes=len(selected_pair_ep_nodes),
        selected_edges=_count_hierarchy_edges(graph, selected_pair_ep_nodes, object_id),
        node_to_ea_edges=node_to_ea_edges,
        ea_to_ep_edges=ea_to_ep_edges,
        ep_to_pattern_edges=ep_to_pattern_edges,
        created_edges=0,
        updated_edges=0,
    )


def build_ep_hierarchy_object(
    graph: nx.MultiDiGraph,
    *,
    object_id: str = "EpGraph",
) -> HierarchyObjectStats:
    """Select all one-node `$Ep` nodes into an upper weighted object graph."""
    selected_ep_nodes = sorted(
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "$Ep" and data.get("pattern_type") in MEMORY_TYPES
    )
    created_edges = 0
    updated_edges = 0

    for source_pattern, target_pattern, data in list(graph.edges(data=True)):
        if not data.get("is_pattern_edge") or data.get("aggregated_from") != "memory_edges":
            continue
        source_ep = _owner_ep_for_pattern_node(graph, source_pattern)
        target_ep = _owner_ep_for_pattern_node(graph, target_pattern)
        if source_ep is None or target_ep is None:
            continue
        edge_key = _hierarchy_edge_key(graph, source_ep, target_ep, data.get("type"), data.get("role"))
        edge_attrs = {
            "type": data.get("type"),
            "role": data.get("role"),
            "weight": data.get("weight", data.get("count", 1)),
            "count": data.get("count", data.get("weight", 1)),
            "is_hierarchy_edge": True,
            "hierarchy_level": 2,
            "aggregated_from": "pattern_edges",
            "source_pattern": source_pattern,
            "target_pattern": target_pattern,
            "object_id": object_id,
        }
        if edge_key is None:
            graph.add_edge(source_ep, target_ep, **edge_attrs)
            created_edges += 1
        else:
            edge_data = graph[source_ep][target_ep][edge_key]
            if any(edge_data.get(key) != value for key, value in edge_attrs.items()):
                updated_edges += 1
            edge_data.update(edge_attrs)

    ea_id = _hierarchy_ea_id(object_id)
    ep_id = _hierarchy_ep_id(object_id)
    if ea_id not in graph:
        graph.add_node(
            ea_id,
            label="$Ea",
            type="$Ea",
            object_id=object_id,
            hierarchy_level=2,
            selected_nodes=len(selected_ep_nodes),
        )
    if ep_id not in graph:
        graph.add_node(
            ep_id,
            label="$Ep",
            type="$Ep",
            object_id=object_id,
            object_type="EpGraph",
            hierarchy_level=2,
            selected_nodes=len(selected_ep_nodes),
        )

    node_to_ea_edges = 0
    ep_to_pattern_edges = 0
    for ep_node in selected_ep_nodes:
        if not _has_t_edge(graph, ep_node, ea_id, "Ea"):
            graph.add_edge(ep_node, ea_id, type="T", role="Ea", hierarchy_level=2, object_id=object_id)
            node_to_ea_edges += 1
        if not _has_t_edge(graph, ep_id, ep_node, "pattern"):
            graph.add_edge(ep_id, ep_node, type="T", role="pattern", hierarchy_level=2, object_id=object_id)
            ep_to_pattern_edges += 1

    ea_to_ep_edges = 0
    if not _has_t_edge(graph, ea_id, ep_id, "Ep"):
        graph.add_edge(ea_id, ep_id, type="T", role="Ep", hierarchy_level=2, object_id=object_id)
        ea_to_ep_edges += 1

    return HierarchyObjectStats(
        ep_node=ep_id,
        ea_node=ea_id,
        selected_nodes=len(selected_ep_nodes),
        selected_edges=_count_hierarchy_edges(graph, selected_ep_nodes, object_id),
        node_to_ea_edges=node_to_ea_edges,
        ea_to_ep_edges=ea_to_ep_edges,
        ep_to_pattern_edges=ep_to_pattern_edges,
        created_edges=created_edges,
        updated_edges=updated_edges,
    )


def concrete_abstraction_level_subgraph(graph: nx.MultiDiGraph, ep_id: str) -> nx.MultiDiGraph:
    """Return nodes selected by `node -T-> Ea -T-> ep_id`."""
    ea_nodes = _incoming_t_role(graph, ep_id, "Ep")
    selected_nodes = sorted(
        {
            source
            for ea_node in ea_nodes
            for source in _incoming_t_role(graph, ea_node, "Ea")
        }
    )
    return graph.subgraph(selected_nodes).copy()


def abstraction_level_edge_lines(
    graph: nx.MultiDiGraph,
    ep_id: str,
    *,
    limit: int = 20,
) -> list[str]:
    """Format selected abstraction-level edges with readable node labels."""
    subgraph = concrete_abstraction_level_subgraph(graph, ep_id)
    edge_rows = []
    for source, target, data in subgraph.edges(data=True):
        if data.get("type") in {"T", "M"}:
            continue
        edge_rows.append(
            (
                _node_display_label(subgraph, source),
                _node_display_label(subgraph, target),
                str(data.get("type")),
                str(data.get("role")),
                data,
            )
        )
    return [
        _format_edge_line(source_label, target_label, edge_type, role, data)
        for source_label, target_label, edge_type, role, data in sorted(edge_rows)[:limit]
    ]


def pattern_entropy(
    graph: nx.MultiDiGraph,
    ep_id: str | None = None,
    *,
    edge_types: set[str] | None = None,
    roles: set[Any] | None = None,
    group_by_role: bool = False,
    base: float = 2.0,
) -> EntropyStats:
    """Measure structural branching entropy over weighted outgoing edges."""
    subgraph = concrete_abstraction_level_subgraph(graph, ep_id) if ep_id is not None else graph
    edge_types = {"N"} if edge_types is None else edge_types
    choices: dict[str, dict[Any, float]] = {}

    for source, target, data in subgraph.edges(data=True):
        if data.get("type") not in edge_types:
            continue
        if roles is not None and data.get("role") not in roles:
            continue
        weight = float(data.get("weight", data.get("count", 1.0)))
        if weight <= 0:
            continue
        choice_key = (target, data.get("role")) if group_by_role else target
        source_choices = choices.setdefault(source, {})
        source_choices[choice_key] = source_choices.get(choice_key, 0.0) + weight

    by_node: dict[str, dict[str, Any]] = {}
    total_entropy = 0.0
    weighted_entropy_total = 0.0
    total_weight = 0.0
    decision_nodes = 0

    for source in sorted(choices, key=lambda node: _node_display_label(subgraph, node)):
        source_choices = choices[source]
        weight_sum = sum(source_choices.values())
        if weight_sum <= 0:
            continue
        entropy = -sum(
            (weight / weight_sum) * math.log(weight / weight_sum, base)
            for weight in source_choices.values()
            if weight > 0
        )
        choice_count = len(source_choices)
        if choice_count > 1:
            decision_nodes += 1
        total_entropy += entropy
        weighted_entropy_total += entropy * weight_sum
        total_weight += weight_sum
        by_node[_node_display_label(subgraph, source)] = {
            "entropy": entropy,
            "choices": choice_count,
            "weight": weight_sum,
        }

    source_nodes = len(by_node)
    return EntropyStats(
        total_entropy=total_entropy,
        mean_entropy=total_entropy / source_nodes if source_nodes else 0.0,
        weighted_entropy=weighted_entropy_total / total_weight if total_weight else 0.0,
        source_nodes=source_nodes,
        decision_nodes=decision_nodes,
        total_weight=total_weight,
        by_node=by_node,
    )


def env_output_entropy_unique_nodes(graph: nx.MultiDiGraph, *, base: float = 2.0) -> EntropyStats:
    """Measure `H(next_obs, rew, done | action)`."""
    return _env_output_entropy(graph, context="action", base=base)


def env_output_entropy_obs_act_pairs(graph: nx.MultiDiGraph, *, base: float = 2.0) -> EntropyStats:
    """Measure `H(next_obs, rew, done | current_obs, action)`."""
    return _env_output_entropy(graph, context="obs_act", base=base)


def follow_stats_path(
    graph: nx.MultiDiGraph,
    ep_id: str,
    path: tuple[str, ...] = DEFAULT_STATS_PATH,
) -> list[dict[str, str | None]]:
    """Follow the supported Ep/Ea/entity/action/AG ownership path."""
    if path != DEFAULT_STATS_PATH:
        raise NotImplementedError(f"unsupported stats path: {path}")

    matches: list[dict[str, str | None]] = []
    for ea_node in _incoming_t_role(graph, ep_id, "Ep"):
        for memory_node in _incoming_t_role(graph, ea_node, "Ea"):
            action_node = _action_for_memory_node(graph, memory_node)
            ag_id = _ag_for_action(graph, action_node)
            matches.append(
                {
                    "ep": ep_id,
                    "ea": ea_node,
                    "entity": memory_node,
                    "action": action_node,
                    "ag": ag_id,
                }
            )
    return matches


def obs_stats_table(graph: nx.MultiDiGraph) -> list[dict[str, Any]]:
    """Return `node_stats` for every glued observation pattern."""
    obs_labels = sorted(
        {
            data.get("pattern_label")
            for _, data in graph.nodes(data=True)
            if data.get("type") == "$Ep" and data.get("pattern_type") == "obs"
        },
        key=lambda value: int(value),
    )
    return [node_stats(graph, "obs", label) for label in obs_labels]


def ranked_state_paths(
    graph: nx.MultiDiGraph,
    *,
    start_obs: Any = "0",
    target_obs: Any = "8",
    same_ag: bool = True,
    max_edges: int = 80,
) -> list[StatePath]:
    """Rank concrete main-path routes between two observation labels."""
    paths: list[StatePath] = []
    start_label = str(start_obs)
    target_label = str(target_obs)
    starts = [
        node
        for node, data in graph.nodes(data=True)
        if not data.get("is_pattern") and data.get("type") == "obs" and str(data.get("label")) == start_label
    ]
    for start in sorted(starts):
        start_ag = graph.nodes[start].get("ag_id")
        stack = [(start, (start,))]
        while stack:
            current, path = stack.pop()
            if len(path) - 1 > max_edges:
                continue
            data = graph.nodes[current]
            if current != start and not data.get("is_pattern") and data.get("type") == "obs" and str(data.get("label")) == target_label:
                paths.append(_state_path(graph, start, current, path))
                continue
            for target in _main_memory_successors(graph, current):
                if same_ag and graph.nodes[target].get("ag_id") != start_ag:
                    continue
                if target in path:
                    continue
                stack.append((target, (*path, target)))

    return sorted(
        paths,
        key=lambda item: (
            item.memory_edges,
            item.pattern_size,
            item.action_graph_edges,
            item.ag_id,
            item.source,
            item.target,
        ),
    )


def state_path_table(paths: list[StatePath]) -> list[dict[str, Any]]:
    """Convert ranked `StatePath` objects into printable rows."""
    return [
        {
            "rank": index,
            "ag": path.ag_id,
            "memory_edges": path.memory_edges,
            "pattern_size": path.pattern_size,
            "action_graph_nodes": path.action_graph_nodes,
            "action_graph_edges": path.action_graph_edges,
            "obs_path": list(path.obs_path),
            "actions": list(path.action_path),
            "source": path.source,
            "target": path.target,
        }
        for index, path in enumerate(paths, start=1)
    ]


def graph_to_data(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Serialize a NetworkX multigraph without losing parallel edge keys."""
    return {
        "directed": True,
        "multigraph": True,
        "nodes": [(node, dict(data)) for node, data in graph.nodes(data=True)],
        "edges": [
            (source, target, key, dict(data))
            for source, target, key, data in graph.edges(keys=True, data=True)
        ],
    }


def save_graph_json(path: str | Path, graph: nx.MultiDiGraph, *, stats: dict[str, Any] | None = None) -> Path:
    """Write graph plus stats as deterministic JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"graph": graph_to_data(graph), "stats": stats or {}}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return output_path


def build_joined_glued_json(
    batch_dir: str | Path,
    output_path: str | Path | None = None,
) -> tuple[
    nx.MultiDiGraph,
    JoinStats,
    GlueStats,
    EdgeTransferStats,
    HierarchyObjectStats,
    PairGlueStats,
    EdgeTransferStats,
    HierarchyObjectStats,
    Path,
]:
    """Run the full analysis pipeline and save `joined_glued.json`."""
    graph, join_stats = join_batch_runs(batch_dir)
    glue_stats = glue_one_node_patterns(graph)
    edge_transfer_stats = transfer_memory_edges_to_patterns(graph)
    hierarchy_stats = build_ep_hierarchy_object(graph)
    hierarchy_entropy_stats = pattern_entropy(graph, hierarchy_stats.ep_node)
    hierarchy_movement_entropy_stats = pattern_entropy(graph, hierarchy_stats.ep_node, roles={"act_obs", "next_action"})
    pair_glue_stats = glue_obs_act_pair_patterns(graph)
    pair_edge_transfer_stats = transfer_obs_act_pair_edges(graph)
    pair_hierarchy_stats = build_obs_act_pair_hierarchy_object(graph)
    pair_hierarchy_entropy_stats = pattern_entropy(graph, pair_hierarchy_stats.ep_node)
    env_entropy_unique_nodes_stats = env_output_entropy_unique_nodes(graph)
    env_entropy_obs_act_pairs_stats = env_output_entropy_obs_act_pairs(graph)
    output = Path(batch_dir) / "joined_glued.json" if output_path is None else Path(output_path)
    save_graph_json(
        output,
        graph,
        stats={
            "join": join_stats.__dict__,
            "glue": glue_stats.__dict__,
            "edge_transfer": edge_transfer_stats.__dict__,
            "hierarchy": hierarchy_stats.__dict__,
            "hierarchy_entropy": hierarchy_entropy_stats.__dict__,
            "hierarchy_movement_entropy": hierarchy_movement_entropy_stats.__dict__,
            "pair_glue": pair_glue_stats.__dict__,
            "pair_edge_transfer": pair_edge_transfer_stats.__dict__,
            "pair_hierarchy": pair_hierarchy_stats.__dict__,
            "pair_hierarchy_entropy": pair_hierarchy_entropy_stats.__dict__,
            "env_entropy_unique_nodes": env_entropy_unique_nodes_stats.__dict__,
            "env_entropy_obs_act_pairs": env_entropy_obs_act_pairs_stats.__dict__,
        },
    )
    return (
        graph,
        join_stats,
        glue_stats,
        edge_transfer_stats,
        hierarchy_stats,
        pair_glue_stats,
        pair_edge_transfer_stats,
        pair_hierarchy_stats,
        output,
    )


def _joined_node_id(run_index: int, original_id: str) -> str:
    return f"r{run_index:02d}:{original_id}"


def _ep_id(node_type: str, label: str) -> str:
    return f"Ep:{node_type}:{label}"


def _hierarchy_ep_id(object_id: str) -> str:
    return f"Ep:object:{object_id}"


def _hierarchy_ea_id(object_id: str) -> str:
    return f"Ea:object:{object_id}"


def _pattern_node_id(node_type: str, label: str) -> str:
    return f"Pattern:{node_type}:{label}"


def _ea_id(memory_node: str) -> str:
    return f"Ea:{memory_node}"


def _pair_pattern_label(obs_label: str, act_label: str) -> str:
    return f"obs:{obs_label}|act:{act_label}"


def _pair_ep_id(obs_label: str, act_label: str) -> str:
    return f"Ep:pair:obs:{obs_label}:act:{act_label}"


def _pair_pattern_node_id(obs_label: str, act_label: str, pair_role: str) -> str:
    return f"PatternPair:obs:{obs_label}:act:{act_label}:{pair_role}"


def _pair_ea_id(obs_node: str, act_node: str) -> str:
    return f"Ea:pair:{obs_node}->{act_node}"


def _is_memory_entity(data: dict[str, Any], memory_types: set[str]) -> bool:
    return data.get("type") in memory_types and not data.get("is_pattern")


def _has_t_edge(graph: nx.MultiDiGraph, source: str, target: str, role: str) -> bool:
    return any(
        data.get("type") == "T" and data.get("role") == role
        for data in graph.get_edge_data(source, target, default={}).values()
    )


def _has_match_edge(graph: nx.MultiDiGraph, source: str, target: str) -> bool:
    return any(
        data.get("type") == "M"
        for data in graph.get_edge_data(source, target, default={}).values()
    )


def _matched_pattern_node(graph: nx.MultiDiGraph, memory_node: str) -> str | None:
    for _, target, data in graph.out_edges(memory_node, data=True):
        if data.get("type") == "M" and graph.nodes[target].get("is_pattern"):
            return target
    return None


def _owner_ep_for_pattern_node(graph: nx.MultiDiGraph, pattern_node: str) -> str | None:
    for source, _, data in graph.in_edges(pattern_node, data=True):
        if graph.nodes[source].get("type") == "$Ep" and data.get("type") == "T" and data.get("role") == "pattern":
            return source
    return None


def _pattern_edge_key(
    graph: nx.MultiDiGraph,
    source: str,
    target: str,
    edge_type: str,
    role: Any,
) -> Any | None:
    for key, data in graph.get_edge_data(source, target, default={}).items():
        if (
            data.get("is_pattern_edge")
            and data.get("aggregated_from") == "memory_edges"
            and data.get("type") == edge_type
            and data.get("role") == role
        ):
            return key
    return None


def _hierarchy_edge_key(
    graph: nx.MultiDiGraph,
    source: str,
    target: str,
    edge_type: Any,
    role: Any,
) -> Any | None:
    for key, data in graph.get_edge_data(source, target, default={}).items():
        if (
            data.get("is_hierarchy_edge")
            and data.get("aggregated_from") == "pattern_edges"
            and data.get("type") == edge_type
            and data.get("role") == role
        ):
            return key
    return None


def _pair_definition_edge_key(graph: nx.MultiDiGraph, source: str, target: str) -> Any | None:
    for key, data in graph.get_edge_data(source, target, default={}).items():
        if (
            data.get("is_pattern_edge")
            and data.get("aggregated_from") == "pair_pattern_definition"
            and data.get("type") == "N"
            and data.get("role") == "next_action"
        ):
            return key
    return None


def _pair_hierarchy_edge_key(
    graph: nx.MultiDiGraph,
    source: str,
    target: str,
    object_id: str,
) -> Any | None:
    for key, data in graph.get_edge_data(source, target, default={}).items():
        if (
            data.get("is_hierarchy_edge")
            and data.get("aggregated_from") == "pair_memory_edges"
            and data.get("object_id") == object_id
            and data.get("type") == "N"
            and data.get("role") == "pair_next"
        ):
            return key
    return None


def _pair_ep_by_memory_edge(graph: nx.MultiDiGraph) -> dict[tuple[str, str], str]:
    pairs: dict[tuple[str, str], str] = {}
    for ea_node, data in graph.nodes(data=True):
        if data.get("type") != "$Ea" or data.get("pattern_type") != "obs_act_pair":
            continue
        obs_node = data.get("memory_source")
        act_node = data.get("memory_target")
        if not isinstance(obs_node, str) or not isinstance(act_node, str):
            continue
        ep_nodes = [
            target
            for _, target, edge_data in graph.out_edges(ea_node, data=True)
            if edge_data.get("type") == "T" and edge_data.get("role") == "Ep"
        ]
        if ep_nodes:
            pairs[(obs_node, act_node)] = ep_nodes[0]
    return pairs


def _env_output_entropy(graph: nx.MultiDiGraph, *, context: str, base: float) -> EntropyStats:
    counts: dict[str, dict[str, int]] = {}
    for action_node, data in sorted(graph.nodes(data=True)):
        if not _is_memory_entity(data, MEMORY_TYPES) or data.get("type") != "act":
            continue
        action_label = str(data.get("label"))
        env_outputs = _env_outputs_for_action(graph, action_node)
        if context == "action":
            context_labels = [_ep_id("act", action_label)]
        elif context == "obs_act":
            context_labels = [
                _pair_ep_id(obs_label, action_label)
                for obs_label in _previous_obs_labels_for_action(graph, action_node)
            ]
        else:
            raise ValueError(f"unsupported env entropy context: {context}")

        for context_label in context_labels:
            output_counts = counts.setdefault(context_label, {})
            for output in env_outputs:
                output_counts[output] = output_counts.get(output, 0) + 1

    return _entropy_from_counts(counts, base=base)


def _entropy_from_counts(counts: dict[str, dict[str, int]], *, base: float) -> EntropyStats:
    by_node: dict[str, dict[str, Any]] = {}
    total_entropy = 0.0
    weighted_entropy_total = 0.0
    total_weight = 0.0
    decision_nodes = 0

    for source in sorted(counts):
        source_counts = counts[source]
        weight_sum = float(sum(source_counts.values()))
        if weight_sum <= 0:
            continue
        entropy = -sum(
            (count / weight_sum) * math.log(count / weight_sum, base)
            for count in source_counts.values()
            if count > 0
        )
        if len(source_counts) > 1:
            decision_nodes += 1
        total_entropy += entropy
        weighted_entropy_total += entropy * weight_sum
        total_weight += weight_sum
        by_node[source] = {
            "entropy": entropy,
            "choices": len(source_counts),
            "weight": weight_sum,
            "outcomes": dict(sorted(source_counts.items())),
        }

    source_nodes = len(by_node)
    return EntropyStats(
        total_entropy=total_entropy,
        mean_entropy=total_entropy / source_nodes if source_nodes else 0.0,
        weighted_entropy=weighted_entropy_total / total_weight if total_weight else 0.0,
        source_nodes=source_nodes,
        decision_nodes=decision_nodes,
        total_weight=total_weight,
        by_node=by_node,
    )


def _env_outputs_for_action(graph: nx.MultiDiGraph, action_node: str) -> list[str]:
    outputs = []
    for obs_node in _memory_successors_by_role(graph, action_node, "act_obs"):
        for rew_node in _memory_successors_by_role(graph, obs_node, "obs_rew"):
            for done_node in _memory_successors_by_role(graph, rew_node, "rew_done"):
                outputs.append(
                    _env_output_label(
                        str(graph.nodes[obs_node].get("label")),
                        str(graph.nodes[rew_node].get("label")),
                        str(graph.nodes[done_node].get("label")),
                    )
                )
    return outputs


def _env_output_label(obs_label: str, rew_label: str, done_label: str) -> str:
    return f"EnvOut:obs:{obs_label}|rew:{rew_label}|done:{done_label}"


def _previous_obs_labels_for_action(graph: nx.MultiDiGraph, action_node: str) -> list[str]:
    labels = []
    for source, _, data in graph.in_edges(action_node, data=True):
        if (
            data.get("type") == "N"
            and data.get("role") == "next_action"
            and _is_memory_entity(graph.nodes[source], MEMORY_TYPES)
            and graph.nodes[source].get("type") == "obs"
        ):
            labels.append(str(data.get("reset_obs", graph.nodes[source].get("label"))))
    return sorted(set(labels))


def _count_hierarchy_edges(graph: nx.MultiDiGraph, selected_nodes: list[str], object_id: str) -> int:
    selected = set(selected_nodes)
    return sum(
        1
        for source, target, data in graph.edges(data=True)
        if source in selected
        and target in selected
        and data.get("is_hierarchy_edge")
        and data.get("object_id") == object_id
    )


def _node_display_label(graph: nx.MultiDiGraph, node: str) -> str:
    data = graph.nodes[node]
    if data.get("type") == "$Ep" and data.get("pattern_type") == "obs_act_pair":
        return f"Ep:pair:obs:{data.get('pair_obs_label')}:act:{data.get('pair_act_label')}"
    if data.get("type") == "$Ep" and data.get("pattern_type") is not None:
        return f"Ep:{data.get('pattern_type')}:{data.get('pattern_label')}"
    if data.get("type") == "$Ep" and data.get("object_id") is not None:
        return f"EpObject:{data.get('object_id')}"
    if data.get("type") == "$Ea" and data.get("object_id") is not None:
        return f"EaObject:{data.get('object_id')}"
    return f"{data.get('type')}:{data.get('label')}"


def _format_edge_line(source_label: str, target_label: str, edge_type: str, role: str, data: dict[str, Any]) -> str:
    attrs = []
    if role != "None":
        attrs.append(f"role={role}")
    if "weight" in data:
        attrs.append(f"weight={data['weight']}")
    if "count" in data:
        attrs.append(f"count={data['count']}")
    attr_text = f"({', '.join(attrs)})" if attrs else ""
    return f"{source_label} -{edge_type}{attr_text}-> {target_label}"


def _first_node_of_type(graph: nx.MultiDiGraph, nodes: list[str], node_type: str) -> str | None:
    typed = [node for node in nodes if graph.nodes[node].get("type") == node_type]
    return min(typed, key=_node_step) if typed else None


def _last_obs_node(graph: nx.MultiDiGraph, nodes: Any) -> str | None:
    obs_nodes = [node for node in nodes if graph.nodes[node].get("type") == "obs"]
    return max(obs_nodes, key=_node_step) if obs_nodes else None


def _node_step(node_id: str) -> int:
    return int(node_id.rsplit(":", 1)[-1])


def _ag_for_memory_node(graph: nx.MultiDiGraph, memory_node: str) -> str | None:
    return _ag_for_action(graph, _action_for_memory_node(graph, memory_node))


def _action_for_memory_node(graph: nx.MultiDiGraph, memory_node: str) -> str | None:
    node_type = graph.nodes[memory_node].get("type")
    if node_type == "act":
        return memory_node
    if node_type == "obs":
        return _incoming_by_role(graph, memory_node, "act_obs")
    if node_type == "rew":
        obs = _incoming_by_role(graph, memory_node, "obs_rew")
        return _incoming_by_role(graph, obs, "act_obs") if obs is not None else None
    if node_type == "done":
        rew = _incoming_by_role(graph, memory_node, "rew_done")
        obs = _incoming_by_role(graph, rew, "obs_rew") if rew is not None else None
        return _incoming_by_role(graph, obs, "act_obs") if obs is not None else None
    return None


def _ag_for_action(graph: nx.MultiDiGraph, action_node: str | None) -> str | None:
    if action_node is None:
        return None
    for source, _, data in graph.in_edges(action_node, data=True):
        if graph.nodes[source].get("type") == "AG" and data.get("type") == "T" and data.get("role") == "AG_action":
            return source
    return None


def _incoming_by_role(graph: nx.MultiDiGraph, node: str | None, role: str) -> str | None:
    if node is None:
        return None
    for source, _, data in graph.in_edges(node, data=True):
        if data.get("role") == role:
            return source
    return None


def _incoming_t_role(graph: nx.MultiDiGraph, node: str, role: str) -> list[str]:
    return [
        source
        for source, _, data in graph.in_edges(node, data=True)
        if data.get("type") == "T" and data.get("role") == role
    ]


def _memory_edges_by_role(graph: nx.MultiDiGraph, role: str) -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (source, target, data)
        for source, target, data in graph.edges(data=True)
        if data.get("type") == "N"
        and data.get("role") == role
        and _is_memory_entity(graph.nodes[source], MEMORY_TYPES)
        and _is_memory_entity(graph.nodes[target], MEMORY_TYPES)
    ]


def _memory_successors_by_role(graph: nx.MultiDiGraph, node: str, role: str) -> list[str]:
    return [
        target
        for _, target, data in graph.out_edges(node, data=True)
        if data.get("type") == "N"
        and data.get("role") == role
        and _is_memory_entity(graph.nodes[target], MEMORY_TYPES)
    ]


def _main_memory_successors(graph: nx.MultiDiGraph, node: str) -> list[str]:
    node_type = graph.nodes[node].get("type")
    allowed_roles = {"next_action"} if node_type == "obs" else {"act_obs"} if node_type == "act" else set()
    if not allowed_roles:
        return []
    return [
        target
        for _, target, data in graph.out_edges(node, data=True)
        if data.get("type") == "N" and data.get("role") in allowed_roles
    ]


def _state_path(graph: nx.MultiDiGraph, source: str, target: str, path: tuple[str, ...]) -> StatePath:
    ag_id = str(graph.nodes[source].get("ag_id"))
    ag_data = graph.nodes[ag_id]
    return StatePath(
        ag_id=ag_id,
        source=source,
        target=target,
        memory_path=path,
        obs_path=tuple(
            str(graph.nodes[node].get("label"))
            for node in path
            if graph.nodes[node].get("type") == "obs"
        ),
        action_path=tuple(
            str(graph.nodes[node].get("label"))
            for node in path
            if graph.nodes[node].get("type") == "act"
        ),
        memory_edges=len(path) - 1,
        action_graph_nodes=int(ag_data.get("action_graph_nodes", 0)),
        action_graph_edges=int(ag_data.get("action_graph_edges", 0)),
        pattern_size=int(ag_data.get("pattern_size", 0)),
    )


def main() -> None:
    batch_dir = Path(__file__).resolve().parent / "last_batch"
    (
        graph,
        join_stats,
        glue_stats,
        edge_transfer_stats,
        hierarchy_stats,
        pair_glue_stats,
        pair_edge_transfer_stats,
        pair_hierarchy_stats,
        output,
    ) = build_joined_glued_json(batch_dir)
    paths_to_8 = state_path_table(ranked_state_paths(graph, target_obs="8"))
    entropy_stats = pattern_entropy(graph, hierarchy_stats.ep_node)
    movement_entropy_stats = pattern_entropy(graph, hierarchy_stats.ep_node, roles={"act_obs", "next_action"})
    pair_entropy_stats = pattern_entropy(graph, pair_hierarchy_stats.ep_node)
    env_entropy_unique_nodes_stats = env_output_entropy_unique_nodes(graph)
    env_entropy_obs_act_pairs_stats = env_output_entropy_obs_act_pairs(graph)
    print(
        json.dumps(
            {
                "path": str(output),
                "join": join_stats.__dict__,
                "glue": glue_stats.__dict__,
                "edge_transfer": edge_transfer_stats.__dict__,
                "hierarchy": hierarchy_stats.__dict__,
                "hierarchy_entropy": entropy_stats.__dict__,
                "hierarchy_movement_entropy": movement_entropy_stats.__dict__,
                "hierarchy_edges_first_20": abstraction_level_edge_lines(graph, hierarchy_stats.ep_node, limit=20),
                "pair_glue": pair_glue_stats.__dict__,
                "pair_edge_transfer": pair_edge_transfer_stats.__dict__,
                "pair_hierarchy": pair_hierarchy_stats.__dict__,
                "pair_hierarchy_entropy": pair_entropy_stats.__dict__,
                "pair_hierarchy_edges_first_20": abstraction_level_edge_lines(graph, pair_hierarchy_stats.ep_node, limit=20),
                "env_entropy_unique_nodes": env_entropy_unique_nodes_stats.__dict__,
                "env_entropy_obs_act_pairs": env_entropy_obs_act_pairs_stats.__dict__,
                "obs3": node_stats(graph, "obs", "3"),
                "paths_0_to_8": paths_to_8,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
