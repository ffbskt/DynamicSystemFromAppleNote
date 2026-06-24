from __future__ import annotations

import networkx as nx

from aggregation import (
    get_all_parents_by_edge,
    get_subgraph_from_aggregation_id,
    select_subgraph,
)
from model import Model


def apply_function(
    g_space: Model,
    function_name: str | None = None,
    function_id: int | None = None,
    input_pattern_ids: list[int] | None = None,
    input_subgraph_aggregation_ids: list[int] | None = None,
) -> list[nx.DiGraph]:
    if function_name is None and function_id is None:
        raise ValueError("function_name or function_id is required")

    graph = g_space.G_base
    if function_id is None:
        function_id = g_space.NC.function2node.get(function_name)
        if function_id is None:
            raise KeyError(f"Function not found: {function_name}")
    else:
        function_name = g_space.NC.node2function.get(function_id, graph.nodes[function_id].get("label"))

    execution_str = g_space.NC.function_name2execution[function_name]

    if input_subgraph_aggregation_ids is not None:
        input_subgraph_aggregation_ids = list(input_subgraph_aggregation_ids)
    elif input_pattern_ids is not None:
        input_subgraph_aggregation_ids = []
        for pattern_id in input_pattern_ids:
            input_subgraph_aggregation_ids.extend(get_all_parents_by_edge(graph, pattern_id, edge_type="T"))
    else:
        input_pattern_ids = get_all_parents_by_edge(graph, function_id, edge_type="F")
        input_subgraph_aggregation_ids = get_all_parents_by_edge(graph, input_pattern_ids, edge_type="T")

    outputs = []
    for aggregation_id in input_subgraph_aggregation_ids:
        input_subgraph = get_subgraph_from_aggregation_id(graph, aggregation_id)
        try:
            output_subgraph = _run_function_text(execution_str, function_name, input_subgraph)
        except Exception:
            output_subgraph = _error_output_graph()
        if _is_valid_output_subgraph(output_subgraph):
            outputs.append(output_subgraph)
            output_aggregation_id = select_subgraph(g_space, output_subgraph)
            graph.add_edge(function_id, output_aggregation_id, type="O")
            graph.add_edge(aggregation_id, output_aggregation_id, type="F")

    g_space.G_current = graph.copy()
    return outputs


def _run_function_text(
    execution_str: str,
    function_name: str,
    input_subgraph: nx.DiGraph,
) -> object:
    namespace = {"nx": nx}
    exec(execution_str, namespace)
    execution = namespace[function_name]
    return execution(input_subgraph)


def _is_valid_output_subgraph(output_subgraph: object) -> bool:
    if not isinstance(output_subgraph, nx.Graph):
        return False
    if output_subgraph.number_of_nodes() == 0:
        return False
    return all(
        "label" in data and "type" in data
        for _, data in output_subgraph.nodes(data=True)
    )


def _error_output_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("error", label="$Er", type="error_output")
    return graph
