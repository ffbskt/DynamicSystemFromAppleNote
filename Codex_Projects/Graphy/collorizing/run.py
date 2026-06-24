from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ActionGraph:
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    pointer: str | None = None
    rng: random.Random = field(default_factory=random.Random)

    @classmethod
    def random(cls, actions: list[int] | None = None, seed: int = 0) -> "ActionGraph":
        actions = [0, 1, 2, 3] if actions is None else list(actions)
        rng = random.Random(seed)
        nodes = [{"id": f"a:{action}", "label": str(action), "type": "act_option"} for action in actions]
        edges = []
        for source in nodes:
            for target in nodes:
                edges.append(
                    {
                        "from": source["id"],
                        "to": target["id"],
                        "type": "N",
                        "weight": rng.random(),
                    }
                )
        return cls(nodes=nodes, edges=edges, rng=random.Random(seed))

    @classmethod
    def deterministic_cycle(cls, actions: list[int] | None = None) -> "ActionGraph":
        actions = [0, 1, 2, 3] if actions is None else list(actions)
        nodes = [{"id": f"a:{action}", "label": str(action), "type": "act_option"} for action in actions]
        edges = []
        for index, source in enumerate(nodes):
            target = nodes[(index + 1) % len(nodes)]
            edges.append({"from": source["id"], "to": target["id"], "type": "N", "weight": 1.0})
        return cls(nodes=nodes, edges=edges, pointer=None, rng=random.Random(0))

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges, "pointer": self.pointer}


@dataclass
class MemoryGraph:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    last_action_id: str | None = None
    last_event_end_id: str | None = None
    current_obs: int = 0
    previous_done: bool = False
    step: int = 0
    game: int = 1

    def add_node(self, label: Any, type: str, **attrs: Any) -> dict[str, Any]:
        node = {
            "id": f"m:{len(self.nodes)}",
            "label": str(label),
            "type": type,
            **attrs,
        }
        self.nodes.append(node)
        return node

    def add_edge(self, source: str, target: str, type: str = "N", **attrs: Any) -> None:
        self.edges.append({"from": source, "to": target, "type": type, **attrs})

    def summary(self) -> dict[str, Any]:
        obs_values = [int(node["label"]) for node in self.nodes if node["type"] == "obs"]
        reward_values = [float(node["label"]) for node in self.nodes if node["type"] == "rew"]
        done_values = [node["label"] == "True" for node in self.nodes if node["type"] == "done"]
        action_values = [int(node["label"]) for node in self.nodes if node["type"] == "act"]
        return {
            "actions": len(action_values),
            "events": len(obs_values),
            "games": self.game,
            "open_states": sorted(set(obs_values)),
            "open_state_count": len(set(obs_values)),
            "terminal_count": sum(done_values),
            "total_reward": sum(reward_values),
            "action_counts": {str(action): action_values.count(action) for action in sorted(set(action_values))},
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "state": {
                "last_action_id": self.last_action_id,
                "last_event_end_id": self.last_event_end_id,
                "current_obs": self.current_obs,
                "previous_done": self.previous_done,
                "step": self.step,
                "game": self.game,
            },
        }


def get_next_action(action_graph: ActionGraph, pointer: str | None = None) -> dict[str, Any]:
    source = action_graph.pointer if pointer is None else pointer
    if source is None:
        selected = action_graph.nodes[0]
    else:
        outgoing = [edge for edge in action_graph.edges if edge["from"] == source and edge.get("weight", 0.0) > 0]
        if not outgoing:
            selected = action_graph.nodes[0]
        else:
            total = sum(float(edge["weight"]) for edge in outgoing)
            point = action_graph.rng.random() * total
            upto = 0.0
            chosen = outgoing[-1]
            for edge in outgoing:
                upto += float(edge["weight"])
                if point <= upto:
                    chosen = edge
                    break
            selected = next(node for node in action_graph.nodes if node["id"] == chosen["to"])
    action_graph.pointer = selected["id"]
    return {
        "label": selected["label"],
        "type": "act",
        "source_option_id": selected["id"],
    }


def add_next_action(memory_graph: MemoryGraph, action_node: dict[str, Any]) -> dict[str, Any]:
    memory_action = memory_graph.add_node(
        action_node["label"],
        "act",
        game=memory_graph.game,
        step=memory_graph.step,
        source_option_id=action_node.get("source_option_id"),
    )
    if memory_graph.last_event_end_id is not None:
        memory_graph.add_edge(memory_graph.last_event_end_id, memory_action["id"], "N", role="next_action")
    memory_graph.last_action_id = memory_action["id"]
    return memory_action


def env_step(memory_graph: MemoryGraph) -> dict[str, Any]:
    if memory_graph.last_action_id is None:
        raise ValueError("env_step requires an action already added to memory")

    # Reset belongs here because the env owns transition state. If the previous
    # event was terminal, this next action starts a new game from observation 0.
    if memory_graph.previous_done:
        memory_graph.current_obs = 0
        memory_graph.previous_done = False
        memory_graph.game += 1

    action_node = next(node for node in memory_graph.nodes if node["id"] == memory_graph.last_action_id)
    action = int(action_node["label"])
    row, col = divmod(memory_graph.current_obs, 4)
    if action == 0:
        col = max(0, col - 1)
    elif action == 1:
        row = min(3, row + 1)
    elif action == 2:
        col = min(3, col + 1)
    elif action == 3:
        row = max(0, row - 1)
    else:
        raise ValueError(f"illegal action: {action}")

    obs = row * 4 + col
    done = obs in {5, 7, 11, 12, 15}
    reward = 1.0 if obs == 15 else 0.0
    return {
        "nodes": [
            {"label": str(obs), "type": "obs", "game": memory_graph.game, "step": memory_graph.step},
            {"label": str(reward), "type": "rew", "game": memory_graph.game, "step": memory_graph.step},
            {"label": str(done), "type": "done", "game": memory_graph.game, "step": memory_graph.step},
        ],
        "edges": [
            {"from": "obs", "to": "rew", "type": "N"},
            {"from": "obs", "to": "done", "type": "N"},
        ],
    }


def add_next_event(memory_graph: MemoryGraph, env_output: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if memory_graph.last_action_id is None:
        raise ValueError("add_next_event requires an action already added to memory")

    obs_data, rew_data, done_data = env_output["nodes"]
    obs_node = memory_graph.add_node(obs_data["label"], obs_data["type"], game=obs_data["game"], step=obs_data["step"])
    rew_node = memory_graph.add_node(rew_data["label"], rew_data["type"], game=rew_data["game"], step=rew_data["step"])
    done_node = memory_graph.add_node(done_data["label"], done_data["type"], game=done_data["game"], step=done_data["step"])

    memory_graph.add_edge(memory_graph.last_action_id, obs_node["id"], "N", role="act_obs")
    memory_graph.add_edge(obs_node["id"], rew_node["id"], "N", role="obs_rew")
    memory_graph.add_edge(obs_node["id"], done_node["id"], "N", role="obs_done")

    memory_graph.current_obs = int(obs_node["label"])
    memory_graph.previous_done = done_node["label"] == "True"
    memory_graph.last_event_end_id = done_node["id"]
    memory_graph.step += 1
    return {"obs": obs_node, "rew": rew_node, "done": done_node}


def run_steps(steps: int = 1000, seed: int = 3, deterministic: bool = False) -> tuple[ActionGraph, MemoryGraph, float]:
    action_graph = ActionGraph.deterministic_cycle() if deterministic else ActionGraph.random(seed=seed)
    memory_graph = MemoryGraph()
    start = time.perf_counter()
    for _ in range(steps):
        action = get_next_action(action_graph)
        add_next_action(memory_graph, action)
        output = env_step(memory_graph)
        add_next_event(memory_graph, output)
    elapsed = time.perf_counter() - start
    return action_graph, memory_graph, elapsed


def save_json(path: Path, action_graph: ActionGraph, memory_graph: MemoryGraph, elapsed: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "action_graph": action_graph.to_dict(),
        "memory_graph": memory_graph.to_dict(),
        "summary": {**memory_graph.summary(), "elapsed_seconds": elapsed, "steps_per_second": memory_graph.step / elapsed},
    }
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    action_graph, memory_graph, elapsed = run_steps(steps=1000, seed=3)
    output_path = Path(__file__).resolve().parent / "last_run.json"
    save_json(output_path, action_graph, memory_graph, elapsed)
    print(json.dumps({**memory_graph.summary(), "elapsed_seconds": elapsed, "steps_per_second": memory_graph.step / elapsed, "path": str(output_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

