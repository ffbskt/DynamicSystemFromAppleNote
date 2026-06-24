from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict

import networkx as nx


class NodeCollection:
    """Copied from Collections.py and kept local for the Steppy toy module."""

    def __init__(self):
        self.nodes_collection = {}
        self.type2nodes = defaultdict(list)
        self.label2nodes = defaultdict(list)
        self.pattern2nodes = defaultdict(list)  
        self.function2node = {}
        self.node2function = {}
        self.transformation2nodes = {}
        self.function_name2execution = {}
        self.error_node = {"label": "$Er", "type": "error_output"}
        self.empty_pattern_node = {"label": None, "type": "$None"}

    def __getitem__(self, key):
        return self.nodes_collection[key]

    def __contains__(self, key):
        return key in self.nodes_collection

    def __setitem__(self, key, value):
        self.nodes_collection[key] = value
        self.type2nodes[value["type"]].append(key)
        self.label2nodes[value["label"]].append(key)

    def __len__(self):
        return len(self.nodes_collection)

    def add_new_node(self, node_data):
        node_id = len(self.nodes_collection)
        self.nodes_collection[node_id] = node_data
        for data_name in ["type", "label"]:
            if data_name in node_data:
                getattr(self, data_name + "2nodes")[node_data[data_name]].append(node_id)
        return node_id
    
    def add_pattern_nodes(self, pattern_nodes: list[int]) -> int:
        pattern_id = self.add_new_node({"label": "$Ep", "type": "$Ep"})
        self.pattern2nodes[pattern_id].extend(pattern_nodes)
        return pattern_id
    
    def add_function_node(
            self, 
            function_name: str,
            execution_str: str,
            ) -> int:
        function_id = self.add_new_node({"label": function_name, "type": "func"})
        self.function2node[function_name] = function_id
        self.node2function[function_id] = function_name
        self.function_name2execution[function_name] = execution_str
        return function_id

    

class Model:
    def __init__(self):
        self.NC = NodeCollection()
        self.G_base = nx.DiGraph()
        self.G_current = self.G_base.copy()

    def _add_node(self, G: nx.DiGraph, node_data: Dict[str, Any]) -> int:
        node_id = self.NC.add_new_node(dict(node_data))
        G.add_node(node_id, **dict(node_data))
        return node_id

    def add_node(self, label: Any, type: Any = "node", **attrs: Any) -> int:
        node_data = {"label": str(label), "type": str(type), **attrs}
        node_id = self._add_node(self.G_base, node_data)
        self.G_current = self.G_base.copy()
        return node_id

    def add_edge(self, source: Any, target: Any, type: Any = "F", **attrs: Any) -> None:
        self.G_base.add_edge(source, target, type=str(type), **attrs)
        self.G_current = self.G_base.copy()

    def add_graph(self, graph: nx.DiGraph | None) -> list[int]:
        if graph is None:
            return []
        node_map = {
            old_id: self.NC.add_new_node(dict(data))
            for old_id, data in graph.nodes(data=True)
        }
        reindexed_graph = nx.relabel_nodes(graph, node_map, copy=True)
        pattern_nodes = list(node_map.values())

        self.G_base.add_nodes_from(reindexed_graph.nodes(data=True))
        self.G_base.add_edges_from(reindexed_graph.edges(data=True))
        return pattern_nodes

    def input(
        self,
        obs: Any = None,
        act: Any = None,
        reward: Any = None,
        done: Any = None,
        obs_data: Dict[str, Any] | None = None,
    ) -> nx.DiGraph:
        """
        Add one toy transition line to G_base:
            obs -> act -> rew -> done
        """
        if obs_data is not None:
            obs = obs_data.get("obs")
            act = obs_data.get("act")
            reward = obs_data.get("reward")
            done = obs_data.get("done")

        data_map = {"obs": obs, "act": act, "reward": reward, "done": done}
        missing = [k for k, v in data_map.items() if v is None]
        if missing:
            raise ValueError(f"Missing input fields: {', '.join(missing)}")

        obs_node = self._add_node(self.G_base, {"type": "obs", "label": str(obs)})
        act_node = self._add_node(self.G_base, {"type": "act", "label": str(act)})
        rew_node = self._add_node(self.G_base, {"type": "rew", "label": str(reward)})
        done_node = self._add_node(self.G_base, {"type": "done", "label": str(done)})

        self.G_base.add_edge(obs_node, act_node, type="F")
        self.G_base.add_edge(act_node, rew_node, type="F")
        self.G_base.add_edge(rew_node, done_node, type="F")

        self.G_current = self.G_base.copy()
        return self.G_base
    
    def add_pattern(self, pattern: nx.DiGraph) -> int:
        pattern_nodes = self.add_graph(pattern)
        pattern_id = self.NC.add_pattern_nodes(pattern_nodes)
        self.G_base.add_node(pattern_id, **self.NC.nodes_collection[pattern_id])
        self.G_base.add_edges_from(
            (pattern_id, node_id, {"type": "T"}) for node_id in pattern_nodes
        )
        self.G_current = self.G_base.copy()
        return pattern_id
    
    def add_function(
        self,
        function_name: str,
        execution_str: str,
        input_pattern_id: int,
    ) -> int:
        function_id = self.NC.add_function_node(function_name, execution_str)
        self.G_base.add_node(function_id, **self.NC[function_id])
        self.G_base.add_edge(input_pattern_id, function_id, type="F")
        self.G_current = self.G_base.copy()
        return function_id

    # def add_count_nodes_function(self, input_pattern_id: int) -> int:
    #     function_id = self.NC.add_count_nodes_function()
    #     self.G_base.add_node(function_id, **self.NC[function_id])
    #     self.G_base.add_edge(input_pattern_id, function_id, type="F")
    #     self.G_current = self.G_base.copy()
    #     return function_id
        
