from __future__ import annotations

from typing import Any

import networkx as nx

from project_ds import (
    Model,
    add_transform,
    apply_transformation,
    find_pattern,
    glue_patterns,
    multi_wildcard_matcher,
)


def ordinary_node_example() -> dict[str, Any]:
    """Create one ordinary concrete data node."""
    model = Model()
    node_id = model.add_node("obs0", "node", role="observation")
    return {"model": model, "node_id": node_id, "data": dict(model.G_base.nodes[node_id])}


def aggregation_pattern_example() -> dict[str, Any]:
    """Create `$Ep` pattern storage plus `$Ea` match instances for repeated nodes."""
    model = Model()
    obs_a = model.add_node("obs0", "obs")
    obs_b = model.add_node("obs0", "obs")
    model.add_node("obs1", "obs")

    pattern = nx.DiGraph()
    pattern.add_node("p_obs", label="obs0", type="obs")

    matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
    pattern_id = model.add_pattern(pattern)
    glue_patterns(model, matches, pattern_id)

    ep_nodes = [node for node, data in model.G_base.nodes(data=True) if data.get("type") == "$Ep"]
    ea_nodes = [node for node, data in model.G_base.nodes(data=True) if data.get("type") == "$Ea"]
    match_edges = [
        (source, target)
        for source, target, data in model.G_base.edges(data=True)
        if data.get("type") == "M"
    ]

    return {
        "model": model,
        "concrete_nodes": [obs_a, obs_b],
        "pattern_id": pattern_id,
        "ep_nodes": ep_nodes,
        "ea_nodes": ea_nodes,
        "match_edges": match_edges,
    }


def transform_template_example() -> dict[str, Any]:
    """Create `$Etr` and materialize a new node from a matched pattern."""
    model = Model()
    current_a = model.add_node("a", "node")
    model.add_node("b", "node")

    pattern = nx.DiGraph()
    pattern.add_node("a", label="a", type="node")

    transform = nx.DiGraph()
    transform.add_node("c", label="c", type="node")

    matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
    pattern_id = model.add_pattern(pattern)
    glue_patterns(model, matches, pattern_id)
    etr_id = add_transform(model, transform, pattern_id, pattern_to_transform=[(0, "c")])
    apply_transformation(model, etr_id, pattern_id)

    pattern_node = model.NC.pattern2nodes[pattern_id][0]
    transform_nodes = [
        node
        for node in model.G_base.predecessors(etr_id)
        if model.G_base.edges[node, etr_id].get("type") == "T"
    ]
    output_nodes = [
        target
        for source in transform_nodes
        for _, target, data in model.G_base.out_edges(source, data=True)
        if data.get("type") == "M"
    ]

    return {
        "model": model,
        "current_node": current_a,
        "pattern_id": pattern_id,
        "pattern_node": pattern_node,
        "etr_id": etr_id,
        "transform_nodes": transform_nodes,
        "output_nodes": output_nodes,
        "output_labels": [model.G_base.nodes[node]["label"] for node in output_nodes],
    }
