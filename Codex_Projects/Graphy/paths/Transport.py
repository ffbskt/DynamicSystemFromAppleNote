from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx

from paths.logic import ALL
from paths.policys import BindingPolicy, GenerationPolicy, bind_variables, generate_pairs


@dataclass(frozen=True)
class TransportRun:
    init_graph: nx.DiGraph
    transfer_graph: nx.DiGraph
    binding_graph: nx.DiGraph
    result_graph: nx.DiGraph
    bindings: dict[str, list[Any]]
    trace: list[str]


def build_action_pattern_graph(action_count: int = 4) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Ep_action", label="Ep($X, action)", type="$Ep")
    graph.add_node("pat_X", label="$X", type="$X", stype="action")
    graph.add_node("Ea_all_actions", label="ALL action matches", type="$Ea", stype="$Ea_all")
    graph.add_edge("Ep_action", "pat_X", type="T")
    graph.add_edge("Ea_all_actions", "Ep_action", type="T")
    for index in range(1, action_count + 1):
        action = f"a{index}"
        graph.add_node(action, label=action, type="act", order=index)
        graph.add_edge(action, "pat_X", type="M")
        graph.add_edge(action, "Ea_all_actions", type="T")
    return graph


def all_matches(init_graph: nx.DiGraph, variable: str = "$X") -> list[Any]:
    variable_nodes = [
        node
        for node, data in init_graph.nodes(data=True)
        if data.get("label") == variable and str(data.get("type")).startswith("$")
    ]
    matches = []
    for variable_node in variable_nodes:
        matches.extend(
            source
            for source, _, data in init_graph.in_edges(variable_node, data=True)
            if data.get("type") == "M"
        )
    return ALL(sorted(matches, key=str))


def build_loop_transfer_structure(variable: str = "$X", count_label: str = "<3") -> nx.DiGraph:
    graph = nx.DiGraph()
    var_node = _var_node(variable)
    graph.add_node("Ea_transfer_loop", label=f"transfer {variable}->{variable}", type="$Ea", stype="$Ea_transfer")
    graph.add_node(var_node, label=variable, type="$Var")
    graph.add_node("En_loop", label="En", type="En")
    graph.add_node("count", label=count_label, type="count")
    for node in [var_node, "En_loop", "count"]:
        graph.add_edge("Ea_transfer_loop", node, type="T")
    graph.add_edge(var_node, "En_loop", type="N")
    graph.add_edge("En_loop", var_node, type="N")
    graph.add_edge("En_loop", "count", type="N")
    return graph


def build_two_node_cycle_transfer_structure(count_label: str = "<3") -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Ea_transfer_cycle", label="$X1->$X2->$X1", type="$Ea", stype="$Ea_transfer")
    for variable in ["$X1", "$X2"]:
        graph.add_node(_var_node(variable), label=variable, type="$Var")
        graph.add_edge("Ea_transfer_cycle", _var_node(variable), type="T")
    graph.add_node("En_X1_X2", label="En12", type="En")
    graph.add_node("En_X2_X1", label="En21", type="En")
    graph.add_node("count", label=count_label, type="count")
    for node in ["En_X1_X2", "En_X2_X1", "count"]:
        graph.add_edge("Ea_transfer_cycle", node, type="T")
    graph.add_edge(_var_node("$X1"), "En_X1_X2", type="N")
    graph.add_edge("En_X1_X2", _var_node("$X2"), type="N")
    graph.add_edge("En_X1_X2", "count", type="N")
    graph.add_edge(_var_node("$X2"), "En_X2_X1", type="N")
    graph.add_edge("En_X2_X1", _var_node("$X1"), type="N")
    graph.add_edge("En_X2_X1", "count", type="N")
    return graph


def apply_transport(
    init_graph: nx.DiGraph,
    transfer_graph: nx.DiGraph,
    binding_policy: BindingPolicy,
    generation_policy: GenerationPolicy,
) -> TransportRun:
    matches = all_matches(init_graph)
    variables = _transfer_variables(transfer_graph)
    bindings = bind_variables(variables, matches, binding_policy)
    binding_graph = build_binding_graph(init_graph, transfer_graph, bindings, binding_policy)
    result_graph, trace = materialize_transport(init_graph, transfer_graph, bindings, generation_policy)
    return TransportRun(
        init_graph=init_graph,
        transfer_graph=transfer_graph,
        binding_graph=binding_graph,
        result_graph=result_graph,
        bindings=bindings,
        trace=trace,
    )


def build_binding_graph(
    init_graph: nx.DiGraph,
    transfer_graph: nx.DiGraph,
    bindings: dict[str, list[Any]],
    policy: BindingPolicy,
) -> nx.DiGraph:
    graph = nx.compose(init_graph.copy(), nx.relabel_nodes(transfer_graph, lambda node: f"tr:{node}"))
    graph.add_node("Ea_binding", label=f"binding {policy.name}", type="$Ea", stype="$Ea_binding")
    graph.add_node(f"policy:{policy.name}", label=policy.name, type="policy", mode=policy.mode)
    graph.add_edge("Ea_binding", f"policy:{policy.name}", type="T")
    for variable, nodes in bindings.items():
        transfer_var = f"tr:{_var_node(variable)}"
        graph.add_edge("Ea_binding", transfer_var, type="T")
        for node in nodes:
            graph.add_edge(transfer_var, node, type="Bind", variable=variable)
            graph.add_edge(node, "Ea_binding", type="T")
    return graph


def materialize_transport(
    init_graph: nx.DiGraph,
    transfer_graph: nx.DiGraph,
    bindings: dict[str, list[Any]],
    generation_policy: GenerationPolicy,
) -> tuple[nx.DiGraph, list[str]]:
    result = nx.DiGraph()
    trace = []
    result.add_node("Ea_transport_result", label=f"transport {generation_policy.name}", type="$Ea", stype="$Ea_transport")
    for variable, nodes in bindings.items():
        trace.append(f"{variable} bound to {', '.join(map(str, nodes))}")
        for node in nodes:
            result.add_node(node, **dict(init_graph.nodes[node]))
            result.add_edge(node, "Ea_transport_result", type="T")

    for source_var, edge_node, target_var in _transfer_edges(transfer_graph):
        source_variable = transfer_graph.nodes[source_var]["label"]
        target_variable = transfer_graph.nodes[target_var]["label"]
        pairs = generate_pairs(bindings[source_variable], bindings[target_variable], generation_policy)
        count_label = _edge_count_label(transfer_graph, edge_node)
        count_node = f"count:{count_label}"
        result.add_node(count_node, label=count_label, type="count")
        result.add_edge(count_node, "Ea_transport_result", type="T")
        for index, (source, target) in enumerate(pairs):
            concrete_edge = f"{edge_node}:{source}->{target}:{index}"
            result.add_node(
                concrete_edge,
                label=transfer_graph.nodes[edge_node].get("label", "En"),
                type="En",
                generated_from=edge_node,
                generation_policy=generation_policy.name,
            )
            result.add_edge(source, concrete_edge, type="N")
            result.add_edge(concrete_edge, target, type="N")
            result.add_edge(concrete_edge, count_node, type="N")
            result.add_edge(concrete_edge, "Ea_transport_result", type="T")
            trace.append(f"created {source} -> {target} from {edge_node}")
    return result, trace


def _transfer_variables(transfer_graph: nx.DiGraph) -> list[str]:
    return [
        data["label"]
        for _, data in sorted(transfer_graph.nodes(data=True), key=lambda item: str(item[0]))
        if data.get("type") == "$Var"
    ]


def _transfer_edges(transfer_graph: nx.DiGraph) -> list[tuple[Any, Any, Any]]:
    result = []
    for source, edge_node, data in transfer_graph.edges(data=True):
        if data.get("type") != "N" or transfer_graph.nodes[source].get("type") != "$Var":
            continue
        if transfer_graph.nodes[edge_node].get("type") != "En":
            continue
        targets = [
            target
            for _, target, target_data in transfer_graph.out_edges(edge_node, data=True)
            if target_data.get("type") == "N" and transfer_graph.nodes[target].get("type") == "$Var"
        ]
        for target in targets:
            result.append((source, edge_node, target))
    return result


def _edge_count_label(transfer_graph: nx.DiGraph, edge_node: Any) -> str:
    counts = [
        transfer_graph.nodes[target].get("label", "inf")
        for _, target, data in transfer_graph.out_edges(edge_node, data=True)
        if data.get("type") == "N" and transfer_graph.nodes[target].get("type") == "count"
    ]
    return str(counts[0] if counts else "inf")


def _var_node(variable: str) -> str:
    return "var_" + variable.replace("$", "")
