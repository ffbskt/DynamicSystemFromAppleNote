from __future__ import annotations

import json
from pathlib import Path
import sys

import networkx as nx
from networkx.readwrite import json_graph

PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.Transformation.matcher import wildcard_matcher
from Agents.A2.Transformation.utils import Matcher, PatternMatch, WILDCARD
from utils import load_graph


def find_pattern(graph: nx.Graph, subgraph: nx.Graph, matcher: Matcher) -> list[PatternMatch]:
    
    graph_matcher = nx.algorithms.isomorphism.DiGraphMatcher(
        graph,
        subgraph,
        node_match=lambda _graph_data, _pattern_data: True,
        edge_match=lambda _graph_data, _pattern_data: True,
    )
    

    matches = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for graph_to_pattern in graph_matcher.subgraph_isomorphisms_iter():
        mapping = {pattern_node: graph_node for graph_node, pattern_node in graph_to_pattern.items()}
        if not matcher(graph, subgraph, mapping):
            continue
        key = tuple(sorted((str(pattern_node), str(graph_node)) for pattern_node, graph_node in mapping.items()))
        if key in seen:
            continue
        seen.add(key)
        matches.append(PatternMatch(mapping))
    return matches


if __name__ == "__main__":
    g_space_path = PROJECT_DIR / "Agents" / "A2" / "Test" / "g_space"
    try:
        graph = load_graph(g_space_path)
    except TypeError:
        graph = json_graph.node_link_graph(json.loads(g_space_path.read_text(encoding="utf-8")))

    pattern = nx.DiGraph()
    pattern.add_node("obs", type="obs", label=WILDCARD)
    pattern.add_node("act", type="act", label=WILDCARD)
    pattern.add_node("rew", type="rew", label=WILDCARD)
    pattern.add_edge("obs", "act")
    pattern.add_edge("act", "rew")

    matches = find_pattern(graph, pattern, wildcard_matcher)

    print(f"matches: {len(matches)}")
    for match in matches[:10]:
        print(
            " -> ".join(
                f"{pattern_node}={graph_node}"
                f"({graph.nodes[graph_node].get('type')}:{graph.nodes[graph_node].get('label')})"
                for pattern_node, graph_node in match.mapping.items()
            )
        )
