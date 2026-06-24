from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import networkx as nx


class NodeCollection:
    """Copied from Collections.py and kept local for the Steppy toy module."""

    def __init__(self):
        self.nodes_collection = {}
        self.type2nodes = defaultdict(list)
        self.label2nodes = defaultdict(list)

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


class Model:
    def __init__(self):
        self.NC = NodeCollection()
        self.G_base = nx.DiGraph()
        self.G_current = self.G_base.copy()

    def load_graph(self, G: nx.DiGraph) -> None:
        self.NC = NodeCollection()
        self.G_base = G.copy()
        self.G_current = self.G_base.copy()
        for node_id, data in self.G_base.nodes(data=True):
            self.NC[node_id] = dict(data)

    def _add_node(self, G: nx.DiGraph, node_data: Dict[str, Any]) -> int:
        node_id = self.NC.add_new_node(dict(node_data))
        G.add_node(node_id, **dict(node_data))
        return node_id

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

