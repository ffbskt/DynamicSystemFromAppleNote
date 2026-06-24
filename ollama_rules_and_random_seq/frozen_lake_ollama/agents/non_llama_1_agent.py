from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents.base import AgentDecision, StepContext
from frozen_lake_ollama.memory import readable_now


NON_LLAMA_1_GRAPH: dict[str, Any] = {
    "name": "non_llama_2_memory_weighted_obs_action_graph",
    "objects": [
        {"id": "OBS_0", "kind": "observation"},
        {"id": "OBS_1", "kind": "observation"},
        {"id": "OBS_2", "kind": "observation"},
        {"id": "OBS_3", "kind": "observation"},
        {"id": "OBS_4", "kind": "observation"},
        {"id": "OBS_6", "kind": "observation"},
        {"id": "OBS_8", "kind": "observation"},
        {"id": "UNKNOWN_OBS", "kind": "fallback"},
        {"id": "ACT_0", "kind": "action"},
        {"id": "ACT_1", "kind": "action"},
        {"id": "ACT_2", "kind": "action"},
        {"id": "ACT_3", "kind": "action"},
    ],
    "edges": [
        {"from": "OBS_0", "to": "ACT_2", "weight": 6.0, "why": "0 act2 -> 1 many times safe"},
        {"from": "OBS_0", "to": "ACT_1", "weight": 2.0, "why": "0 act1 -> 4 safe but less explored"},
        {"from": "OBS_0", "to": "ACT_3", "weight": 0.2, "why": "0 act3 -> 0 self-loop"},
        {"from": "OBS_0", "to": "ACT_0", "weight": 0.1, "why": "0 act0 -> 0 self-loop"},
        {"from": "OBS_1", "to": "ACT_2", "weight": 6.0, "why": "1 act2 -> 2 many times safe/new"},
        {"from": "OBS_1", "to": "ACT_3", "weight": 1.5, "why": "1 act3 -> 1 self-loop but safe"},
        {"from": "OBS_1", "to": "ACT_0", "weight": 0.5, "why": "1 act0 -> 0 backward"},
        {"from": "OBS_1", "to": "ACT_1", "weight": 0.01, "why": "1 act1 -> 5 terminal_zero"},
        {"from": "OBS_2", "to": "ACT_2", "weight": 5.0, "why": "2 act2 -> 3 safe/new"},
        {"from": "OBS_2", "to": "ACT_1", "weight": 3.5, "why": "2 act1 -> 6 safe/new"},
        {"from": "OBS_2", "to": "ACT_3", "weight": 0.7, "why": "2 act3 -> 2 self-loop"},
        {"from": "OBS_2", "to": "ACT_0", "weight": 0.5, "why": "2 act0 -> 1 backward"},
        {"from": "OBS_3", "to": "ACT_0", "weight": 2.0, "why": "3 act0 -> 2 backward but safe"},
        {"from": "OBS_3", "to": "ACT_2", "weight": 0.5, "why": "3 act2 -> 3 self-loop"},
        {"from": "OBS_3", "to": "ACT_3", "weight": 0.5, "why": "3 act3 -> 3 self-loop"},
        {"from": "OBS_3", "to": "ACT_1", "weight": 0.01, "why": "3 act1 -> 7 terminal_zero"},
        {"from": "OBS_4", "to": "ACT_1", "weight": 5.0, "why": "4 act1 -> 8 safe/new in previous graph"},
        {"from": "OBS_4", "to": "ACT_3", "weight": 1.5, "why": "likely backward safe from edge position"},
        {"from": "OBS_4", "to": "ACT_0", "weight": 0.1, "why": "4 act0 -> 4 self-loop"},
        {"from": "OBS_4", "to": "ACT_2", "weight": 0.01, "why": "4 act2 -> 5 terminal_zero"},
        {"from": "OBS_6", "to": "ACT_1", "weight": 4.0, "why": "untried from obs6, prefer forward exploration"},
        {"from": "OBS_6", "to": "ACT_3", "weight": 2.0, "why": "untried/backward-safe candidate"},
        {"from": "OBS_6", "to": "ACT_2", "weight": 0.5, "why": "untried but right-side hole risk from similar states"},
        {"from": "OBS_6", "to": "ACT_0", "weight": 0.01, "why": "6 act0 -> 5 terminal_zero"},
        {"from": "OBS_8", "to": "ACT_2", "weight": 4.0, "why": "untried from obs8, likely progress"},
        {"from": "OBS_8", "to": "ACT_1", "weight": 3.0, "why": "untried from obs8, exploration"},
        {"from": "OBS_8", "to": "ACT_3", "weight": 1.0, "why": "likely backward safe"},
        {"from": "OBS_8", "to": "ACT_0", "weight": 0.1, "why": "8 act0 -> 8 self-loop"},
        {"from": "UNKNOWN_OBS", "to": "ACT_2", "weight": 4.0, "why": "global prior: most often opens safe/new observations"},
        {"from": "UNKNOWN_OBS", "to": "ACT_1", "weight": 2.5, "why": "global prior: sometimes progress, sometimes hole"},
        {"from": "UNKNOWN_OBS", "to": "ACT_3", "weight": 1.2, "why": "global prior: often safe/back/self"},
        {"from": "UNKNOWN_OBS", "to": "ACT_0", "weight": 0.5, "why": "global prior: often backward/self/hole"},
    ],
}


@dataclass
class NonLlama1Agent:
    actions_log: list[dict[str, Any]]
    graph_dir: Path
    seed: int
    graph_saved: bool = False
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def get_action(self, context: StepContext) -> AgentDecision:
        if not self.graph_saved:
            self._save_graph(context)
            self.graph_saved = True

        event_id = readable_now()
        source = f"OBS_{context.observation}"
        edges = _edges_from(source)
        if not edges:
            source = "UNKNOWN_OBS"
            edges = _edges_from(source)
        action = _sample_action(edges, self.rng)
        self.actions_log.append(
            {
                "id": event_id,
                "agent": "non_llama_1",
                "context": {
                    "obs": context.observation,
                    "source_object": source,
                    "note": "No Ollama call; action sampled from manual weighted object graph.",
                },
                "ollama_answer": json.dumps(
                    {
                        "reasons_of_action": [f"NON_LLAMA_1 {source} -> ACT_{action}"],
                        "action": action,
                    },
                    separators=(",", ":"),
                ),
            }
        )
        return AgentDecision(
            ok=True,
            event_id=event_id,
            action=action,
            reasons_of_action_len=1,
            validation_error_count=context.validation_error_count,
        )

    def _save_graph(self, context: StepContext) -> None:
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        event_id = readable_now()
        graph_path = self.graph_dir / f"{event_id.replace(':', '-').replace('.', '-')}_non_llama_1_graph.json"
        graph_path.write_text(json.dumps(NON_LLAMA_1_GRAPH, indent=2, sort_keys=True), encoding="utf-8")
        self.actions_log.append(
            {
                "id": event_id,
                "kind": "internal",
                "agent": "non_llama_1_graph",
                "graph_path": str(graph_path),
                "graph": NON_LLAMA_1_GRAPH,
                "context": {"game": context.game, "step": context.step},
            }
        )


def _edges_from(source: str) -> list[dict[str, Any]]:
    return [edge for edge in NON_LLAMA_1_GRAPH["edges"] if edge["from"] == source]


def _sample_action(edges: list[dict[str, Any]], rng: random.Random) -> int:
    total = sum(float(edge["weight"]) for edge in edges)
    point = rng.random() * total
    upto = 0.0
    selected = edges[-1]
    for edge in edges:
        upto += float(edge["weight"])
        if point <= upto:
            selected = edge
            break
    return int(str(selected["to"]).split("_")[-1])
