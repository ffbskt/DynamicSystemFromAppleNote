"""
compression.py

Ea aggregation operations on memory graphs.

An Ea node marks a set of concrete nodes as a family via T-edges.
These operations never alter the concrete nodes — they only add
Ea containers and T-edges above them.

Compression ratio = |compressed_graph.nodes| / |memory_graph.nodes|
Lower ratio = better compression (same information in fewer nodes).
"""
from __future__ import annotations

from typing import Any

import networkx as nx

from .graph_types import (
    EA, T, N, OBS, ACT,
    ea_node, t_edge, n_edge,
    ACT_OBS, OBS_REW, NEXT_ACTION,
)


# ── Ea creation ───────────────────────────────────────────────────────────────

def add_ea_node(
    graph: nx.MultiDiGraph,
    member_ids: list[str],
    ea_label: str,
    **attrs: Any,
) -> str:
    """
    Add Ea node with T-edges to all members. Return the Ea node id.
    Idempotent: if Ea with same label exists, just add missing T-edges.
    """
    ea_id = f"Ea:{ea_label}"
    if ea_id not in graph:
        graph.add_node(ea_id, **ea_node(ea_label, **attrs))
    for member in member_ids:
        if member in graph:
            if not any(
                d.get("type") == T
                for d in graph.get_edge_data(ea_id, member, default={}).values()
            ):
                graph.add_edge(ea_id, member, **t_edge())
    return ea_id


def ea_members(graph: nx.MultiDiGraph, ea_id: str) -> list[str]:
    """Return all nodes that are members of this Ea (via outgoing T-edges)."""
    return [t for _, t, d in graph.out_edges(ea_id, data=True) if d.get("type") == T]


# ── path compression ──────────────────────────────────────────────────────────

def compress_obs_set(
    memory_graph: nx.MultiDiGraph,
    obs_label: str,
) -> str:
    """
    Find all concrete obs nodes with a given label and wrap them in an Ea.
    Returns the Ea node id.
    """
    members = [
        n for n, d in memory_graph.nodes(data=True)
        if d.get("type") == OBS and str(d.get("label")) == obs_label
        and not d.get("is_pattern")
    ]
    return add_ea_node(memory_graph, members, f"obs:{obs_label}", obs_label=obs_label)


def compress_act_set(
    memory_graph: nx.MultiDiGraph,
    act_label: str,
) -> str:
    """Wrap all concrete act nodes with the given label in an Ea."""
    members = [
        n for n, d in memory_graph.nodes(data=True)
        if d.get("type") == ACT and str(d.get("label")) == act_label
    ]
    return add_ea_node(memory_graph, members, f"act:{act_label}", act_label=act_label)


def compress_all_obs(memory_graph: nx.MultiDiGraph) -> list[str]:
    """Compress every unique obs label into an Ea. Returns list of Ea ids."""
    labels = {
        str(d.get("label"))
        for _, d in memory_graph.nodes(data=True)
        if d.get("type") == OBS and not d.get("is_pattern")
    }
    return [compress_obs_set(memory_graph, lbl) for lbl in sorted(labels)]


def lift_edges_to_ea(
    memory_graph: nx.MultiDiGraph,
    ea_ids: list[str],
) -> list[tuple[str, str, dict]]:
    """
    For each pair of Ea nodes, count how many concrete member-to-member
    N-edges exist. Return (ea_from, ea_to, {role, count}) triples.
    This is the same idea as transfer_memory_edges_to_patterns.
    """
    ea_member_sets = {ea: set(ea_members(memory_graph, ea)) for ea in ea_ids}
    counts: dict[tuple[str, str, str], int] = {}

    for src, tgt, data in memory_graph.edges(data=True):
        if data.get("type") != N:
            continue
        role = str(data.get("role", ""))
        src_ea = next((ea for ea, ms in ea_member_sets.items() if src in ms), None)
        tgt_ea = next((ea for ea, ms in ea_member_sets.items() if tgt in ms), None)
        if src_ea and tgt_ea:
            key = (src_ea, tgt_ea, role)
            counts[key] = counts.get(key, 0) + 1

    result = []
    for (src_ea, tgt_ea, role), count in sorted(counts.items()):
        result.append((src_ea, tgt_ea, {"role": role, "count": count}))
    return result


# ── compressed action graph ───────────────────────────────────────────────────

def build_compressed_action_graph(
    memory_graph: nx.MultiDiGraph,
) -> nx.MultiDiGraph:
    """
    Build a minimal action graph by:
    1. Create one Ea per unique obs label (grouping all occurrences).
    2. Create one Ea per unique act label.
    3. Lift memory edges between Ea nodes (weighted by count).
    4. Return a new graph containing only the Ea nodes + lifted edges.

    The result is a small graph that summarises transition statistics.
    It can be used as an action graph: the executor follows N-edges
    from Ea act nodes to select the next Ea act node.
    """
    g = nx.MultiDiGraph()

    # Collect unique act labels from memory
    act_labels = sorted({
        str(d.get("label"))
        for _, d in memory_graph.nodes(data=True)
        if d.get("type") == ACT and not d.get("is_pattern")
    })
    obs_labels = sorted({
        str(d.get("label"))
        for _, d in memory_graph.nodes(data=True)
        if d.get("type") == OBS and not d.get("is_pattern")
    })

    # Add Ea-act nodes (one per action)
    ea_act: dict[str, str] = {}  # label → ea node id
    for label in act_labels:
        members = [
            n for n, d in memory_graph.nodes(data=True)
            if d.get("type") == ACT and str(d.get("label")) == label
        ]
        ea_id = f"Ea:act:{label}"
        g.add_node(ea_id, **ea_node(f"act:{label}", act_label=label,
                                     member_type=ACT, member_count=len(members),
                                     is_pointer=(label == "0")))
        # The Ea node "acts as" an act node for the executor
        g.nodes[ea_id]["type"] = ACT
        g.nodes[ea_id]["label"] = label
        ea_act[label] = ea_id

    # Count transitions act_label → act_label in memory
    # (via obs: act → obs → act pattern)
    trans: dict[tuple[str, str], int] = {}
    for node, data in memory_graph.nodes(data=True):
        if data.get("type") != ACT:
            continue
        src_label = str(data.get("label", ""))
        for _, obs_node_id, edata in memory_graph.out_edges(node, data=True):
            if edata.get("role") != ACT_OBS:
                continue
            for _, next_act_id, edata2 in memory_graph.out_edges(obs_node_id, data=True):
                if edata2.get("role") != NEXT_ACTION:
                    continue
                tgt_label = str(memory_graph.nodes[next_act_id].get("label", ""))
                key = (src_label, tgt_label)
                trans[key] = trans.get(key, 0) + 1

    # Add weighted N-edges between Ea-act nodes
    for (src_lbl, tgt_lbl), count in trans.items():
        if src_lbl in ea_act and tgt_lbl in ea_act:
            g.add_edge(ea_act[src_lbl], ea_act[tgt_lbl],
                       type=N, role=NEXT_ACTION, weight=float(count))

    # Ensure all act nodes are connected (add weak edge if none)
    for ea_id in ea_act.values():
        out = list(g.out_edges(ea_id, data=True))
        if not any(d.get("type") == N for _, _, d in out):
            for other in ea_act.values():
                if other != ea_id:
                    g.add_edge(ea_id, other, type=N, role=NEXT_ACTION, weight=0.1)

    return g


# ── compression metrics ───────────────────────────────────────────────────────

def compression_ratio(compressed: nx.MultiDiGraph, original: nx.MultiDiGraph) -> float:
    """
    |compressed.nodes| / |original.nodes|.
    Lower = better compression. 0 = empty (bad). 1 = no compression.
    """
    orig = len(original.nodes)
    if orig == 0:
        return 1.0
    return len(compressed.nodes) / orig


def edge_compression_ratio(compressed: nx.MultiDiGraph, original: nx.MultiDiGraph) -> float:
    orig = len(original.edges)
    if orig == 0:
        return 1.0
    return len(compressed.edges) / orig
