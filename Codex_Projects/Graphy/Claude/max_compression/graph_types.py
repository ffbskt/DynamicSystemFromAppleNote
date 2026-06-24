"""
graph_types.py

Shared vocabulary for every graph in the system.
All node builders and edge-type constants live here so that
agent, memory, env, and compressed graphs speak the same language.
"""
from __future__ import annotations

from typing import Any

import networkx as nx

# ── node types ────────────────────────────────────────────────────────────────

ACT   = "act"
OBS   = "obs"
REW   = "rew"
DONE  = "done"
EN    = "En"
EA    = "$Ea"
EP    = "$Ep"
COUNT = "count"
WC    = "$X"   # wildcard base
AG    = "AG"

MEMORY_TYPES = {ACT, OBS, REW, DONE}
ALL_TYPES    = MEMORY_TYPES | {EN, EA, EP, COUNT, WC, AG}

# ── edge types ────────────────────────────────────────────────────────────────

N  = "N"    # normal transition
T  = "T"    # type / containment
M  = "M"    # match
TR = "Tr"   # transformation link

# ── edge roles ────────────────────────────────────────────────────────────────

NEXT_ACTION = "next_action"
ACT_OBS     = "act_obs"
OBS_REW     = "obs_rew"
REW_DONE    = "rew_done"
TRANSITION  = "transition"   # in env graph
GENERATED   = "generated"    # En-generated edge

# ── node builders ─────────────────────────────────────────────────────────────

def obs_node(label: str, **attrs: Any) -> dict[str, Any]:
    return {"label": str(label), "type": OBS, **attrs}

def act_node(label: str, **attrs: Any) -> dict[str, Any]:
    return {"label": str(label), "type": ACT, **attrs}

def rew_node(value: float, **attrs: Any) -> dict[str, Any]:
    return {"label": str(value), "type": REW, **attrs}

def done_node(flag: bool, **attrs: Any) -> dict[str, Any]:
    return {"label": str(flag), "type": DONE, **attrs}

def en_node(action: str | None = None, **attrs: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"label": "En", "type": EN}
    if action is not None:
        d["action"] = action
    d.update(attrs)
    return d

def ea_node(ea_label: str, **attrs: Any) -> dict[str, Any]:
    return {"label": "$Ea", "type": EA, "ea_label": ea_label, **attrs}

def count_node(value: str, **attrs: Any) -> dict[str, Any]:
    return {"label": str(value), "type": COUNT, **attrs}

def wildcard_node(name: str = "$X", node_type: str = WC, **attrs: Any) -> dict[str, Any]:
    return {"label": name, "type": node_type, "binding": name, "is_wildcard": True, **attrs}

# ── edge builders ─────────────────────────────────────────────────────────────

def n_edge(role: str, weight: float = 1.0, **attrs: Any) -> dict[str, Any]:
    return {"type": N, "role": role, "weight": weight, **attrs}

def t_edge(**attrs: Any) -> dict[str, Any]:
    return {"type": T, **attrs}

def transition_edge(action: str, **attrs: Any) -> dict[str, Any]:
    return {"type": N, "role": TRANSITION, "action": str(action), **attrs}

# ── semantic checks ───────────────────────────────────────────────────────────

def verify_graph(g: nx.MultiDiGraph, name: str = "graph") -> list[str]:
    """
    Return list of semantic violations.
    Empty list = graph passes all consistency checks.
    """
    violations: list[str] = []

    # 1. Type closure
    for node, data in g.nodes(data=True):
        t = data.get("type")
        if t not in ALL_TYPES:
            violations.append(f"{name}: node {node!r} has unknown type {t!r}")

    # 2. Ea integrity: every $Ea node has at least one T-edge out
    for node, data in g.nodes(data=True):
        if data.get("type") == EA:
            t_outs = [e for e in g.out_edges(node, data=True) if e[2].get("type") == T]
            if not t_outs:
                violations.append(f"{name}: Ea node {node!r} has no T-edges to members")

    # 3. En integrity: every En node has a count successor
    for node, data in g.nodes(data=True):
        if data.get("type") == EN:
            count_succs = [
                t for _, t, d in g.out_edges(node, data=True)
                if g.nodes[t].get("type") == COUNT
            ]
            if not count_succs:
                violations.append(f"{name}: En node {node!r} has no count successor")

    # 4. Wildcard binding: no unbound $X in graphs that should be concrete
    wildcards = [n for n, d in g.nodes(data=True) if d.get("is_wildcard")]
    if wildcards:
        violations.append(f"{name}: has {len(wildcards)} unbound wildcard nodes: {wildcards[:3]}")

    return violations


def verify_env_graph(env: nx.MultiDiGraph) -> list[str]:
    """Check that every (obs, action) pair has exactly one transition edge."""
    violations: list[str] = []
    for node, data in env.nodes(data=True):
        if data.get("type") != OBS:
            continue
        if data.get("terminal"):
            continue
        by_action: dict[str, int] = {}
        for _, _, edata in env.out_edges(node, data=True):
            if edata.get("role") == TRANSITION:
                a = str(edata.get("action", "?"))
                by_action[a] = by_action.get(a, 0) + 1
        for action in ("0", "1", "2", "3"):
            n = by_action.get(action, 0)
            if n != 1:
                violations.append(f"env: obs {data.get('label')} action={action} has {n} transitions (expected 1)")
    return violations
