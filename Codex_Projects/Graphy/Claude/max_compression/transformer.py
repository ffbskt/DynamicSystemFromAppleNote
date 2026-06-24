"""
transformer.py

Graph transformations following the instruction.md directive.

A Transformation is a pair (pattern_graph, transform_graph).
Both may contain wildcard nodes ($X, $X1, $X2).

The key operation:
  fill_wildcard(transform_graph, binding, policy)
  → substitutes $X with a set of concrete nodes
  → connects them according to policy
  → wraps result in Ea

The "random transformation" idea (from instruction.md):
  start with a pattern like $X<loop> (self-loop template)
  pick a binding set from memory (e.g. {act:0, act:1, act:2, act:3})
  fill → concrete loop graph → Ea container
  score as action graph → reward

This function has the same signature style as executor:
  input_graph --[transformation]--> output_graph
"""
from __future__ import annotations

import copy
import itertools
import random
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from .graph_types import (
    ACT, OBS, EN, EA, COUNT, N, T,
    act_node, en_node, ea_node, count_node, wildcard_node,
    NEXT_ACTION, GENERATED,
)


# ── pattern library ───────────────────────────────────────────────────────────

def pattern_self_loop() -> nx.MultiDiGraph:
    """
    $X -N-> En -N-> $X   (self-loop)
    En -N-> count(loop)
    """
    g = nx.MultiDiGraph()
    g.add_node("$X",  **wildcard_node("$X", ACT))
    g.add_node("En0", **en_node())
    g.add_node("cnt", **count_node("loop"))
    g.add_edge("$X",  "En0", type=N, role=NEXT_ACTION)
    g.add_edge("En0", "$X",  type=N, role=GENERATED)
    g.add_edge("En0", "cnt", type=N)
    return g


def pattern_two_cycle() -> nx.MultiDiGraph:
    """
    $X1 -N-> En -N-> $X2
    $X2 -N-> En -N-> $X1
    En  -N-> count(2)
    """
    g = nx.MultiDiGraph()
    g.add_node("$X1", **wildcard_node("$X1", ACT))
    g.add_node("$X2", **wildcard_node("$X2", ACT))
    g.add_node("En0", **en_node())
    g.add_node("cnt", **count_node("2"))
    g.add_edge("$X1", "En0", type=N, role=NEXT_ACTION)
    g.add_edge("En0", "$X2", type=N, role=GENERATED)
    g.add_edge("$X2", "En0", type=N, role=NEXT_ACTION)
    g.add_edge("En0", "$X1", type=N, role=GENERATED)
    g.add_edge("En0", "cnt", type=N)
    return g


def pattern_chain() -> nx.MultiDiGraph:
    """
    $X1 -N-> $X2 -N-> $X3 -N-> $X4   (linear chain)
    """
    g = nx.MultiDiGraph()
    prev = None
    for i in range(1, 5):
        nid = f"$X{i}"
        g.add_node(nid, **wildcard_node(nid, ACT))
        if prev:
            g.add_edge(prev, nid, type=N, role=NEXT_ACTION, weight=1.0)
        prev = nid
    return g


def pattern_full_mesh() -> nx.MultiDiGraph:
    """
    All pairs of $X1..$X4 are connected by N-edges.
    """
    g = nx.MultiDiGraph()
    names = ["$X1", "$X2", "$X3", "$X4"]
    for n in names:
        g.add_node(n, **wildcard_node(n, ACT))
    for a, b in itertools.product(names, names):
        g.add_edge(a, b, type=N, role=NEXT_ACTION, weight=1.0)
    return g


ALL_PATTERNS = {
    "self_loop":  pattern_self_loop,
    "two_cycle":  pattern_two_cycle,
    "chain":      pattern_chain,
    "full_mesh":  pattern_full_mesh,
}


# ── fill wildcard ─────────────────────────────────────────────────────────────

def fill_wildcard(
    pattern: nx.MultiDiGraph,
    binding: list[dict[str, Any]],   # each dict: {id, label, type, ...}
    policy: str = "all_pairs",
    ea_label: str = "filled",
) -> nx.MultiDiGraph:
    """
    Substitute wildcard nodes in pattern with concrete nodes from binding.

    Policies:
      all_pairs   for each wildcard pair, create one instance per (a,b) pair
      self_only   for each wildcard, create one instance binding to itself
      no_self     like all_pairs but skip (a,a) pairs

    Returns a new concrete graph wrapped in an Ea container.
    The Ea contains the filled concrete nodes via T-edges.
    No wildcard nodes remain in the result.
    """
    wildcard_nodes = [n for n, d in pattern.nodes(data=True) if d.get("is_wildcard")]
    if not wildcard_nodes:
        return copy.deepcopy(pattern)

    g = nx.MultiDiGraph()
    ea_id = f"Ea:{ea_label}"
    g.add_node(ea_id, **ea_node(ea_label))

    if policy == "self_only":
        # One instance per binding item: all $X nodes map to the same concrete node
        for item in binding:
            node_map = {wc: item["id"] for wc in wildcard_nodes}
            _materialise(g, pattern, node_map, item)
            g.add_edge(ea_id, item["id"], type=T)

    elif policy in ("all_pairs", "no_self"):
        # One instance per ordered pair (or unordered for no_self)
        pairs = list(itertools.product(binding, repeat=len(wildcard_nodes)))
        if policy == "no_self":
            pairs = [p for p in pairs if len({x["id"] for x in p}) == len(p)]
        for combo in pairs:
            node_map = {wc: item["id"] for wc, item in zip(wildcard_nodes, combo)}
            for item in combo:
                _materialise(g, pattern, node_map, item)
                g.add_edge(ea_id, item["id"], type=T)

    return g


def _materialise(
    target: nx.MultiDiGraph,
    pattern: nx.MultiDiGraph,
    node_map: dict[str, str],   # wildcard_id → concrete_node_id
    concrete_data: dict[str, Any],
) -> None:
    """
    Add concrete nodes and edges to target based on pattern + node_map.
    Non-wildcard pattern nodes (En, count) are replicated as-is.
    """
    # add concrete nodes for wildcards
    for wc_id, concrete_id in node_map.items():
        if concrete_id not in target:
            target.add_node(concrete_id, **{
                k: v for k, v in concrete_data.items() if k != "is_wildcard"
            })

    # replicate En/count nodes with unique ids
    local_map: dict[str, str] = dict(node_map)
    for node, data in pattern.nodes(data=True):
        if data.get("is_wildcard"):
            continue
        # give En/count nodes unique ids to avoid collisions across combos
        suffix = "_".join(node_map.values())
        new_id = f"{node}:{suffix}"
        if new_id not in target:
            target.add_node(new_id, **dict(data))
        local_map[node] = new_id

    # add edges
    for src, tgt, data in pattern.edges(data=True):
        real_src = local_map.get(src, src)
        real_tgt = local_map.get(tgt, tgt)
        if real_src in target and real_tgt in target:
            target.add_edge(real_src, real_tgt, **dict(data))


# ── random transformation ─────────────────────────────────────────────────────

def random_transformation(
    memory_graph: nx.MultiDiGraph,
    rng: random.Random,
    n_binding: int = 4,
    policy: str | None = None,
    pattern_name: str | None = None,
) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    """
    Generate one candidate compressed action graph via random transformation.

    1. Pick a random pattern template.
    2. Pick n_binding action nodes from memory as the binding set.
    3. Fill wildcards → concrete graph.
    4. Return (candidate_graph, metadata).

    The candidate is self-contained and can be scored immediately.
    """
    # Pick pattern
    if pattern_name is None:
        pattern_name = rng.choice(list(ALL_PATTERNS.keys()))
    pattern = ALL_PATTERNS[pattern_name]()

    # Pick policy
    if policy is None:
        policy = rng.choice(["self_only", "all_pairs", "no_self"])

    # Collect unique act nodes from memory
    act_items = list({
        str(d.get("label")): {"id": f"a:{d.get('label')}", **act_node(str(d.get("label")))}
        for _, d in memory_graph.nodes(data=True)
        if d.get("type") == ACT and not d.get("is_pattern")
    }.values())

    if not act_items:
        act_items = [
            {"id": f"a:{l}", **act_node(l)} for l in ("0", "1", "2", "3")
        ]

    # Subsample if requested
    if n_binding < len(act_items):
        act_items = rng.sample(act_items, n_binding)

    ea_label = f"{pattern_name}_{policy}"
    candidate = fill_wildcard(pattern, act_items, policy=policy, ea_label=ea_label)

    meta = {
        "pattern_name": pattern_name,
        "policy": policy,
        "binding": [x["id"] for x in act_items],
        "nodes": len(candidate.nodes),
        "edges": len(candidate.edges),
    }
    return candidate, meta


def generate_candidates(
    memory_graph: nx.MultiDiGraph,
    rng: random.Random,
    n_candidates: int = 16,
) -> list[tuple[nx.MultiDiGraph, dict[str, Any]]]:
    """
    Generate a diverse set of candidate compressed action graphs.
    Covers all (pattern, policy) combinations plus random variants.
    """
    candidates = []

    # Systematic: all pattern × policy combos
    for pat in ALL_PATTERNS:
        for pol in ("self_only", "all_pairs", "no_self"):
            g, meta = random_transformation(memory_graph, rng, pattern_name=pat, policy=pol)
            candidates.append((g, meta))

    # Random extras
    while len(candidates) < n_candidates:
        g, meta = random_transformation(memory_graph, rng)
        candidates.append((g, meta))

    return candidates[:n_candidates]
