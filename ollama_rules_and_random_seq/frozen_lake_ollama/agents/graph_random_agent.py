from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents.base import AgentDecision, StepContext
from frozen_lake_ollama.json_utils import extract_json_object
from frozen_lake_ollama.memory import LEGAL_ACTIONS, readable_now
from frozen_lake_ollama.ollama_client import OllamaClient


GRAPH_SYSTEM_PROMPT = (
    "Build one weighted action graph for FrozenLake exploration. "
    "There are only action nodes 0,1,2,3. "
    "Return JSON only: "
    "{\"nodes\":[{\"id\":0,\"children\":[{\"id\":0,\"weight\":1.0}]}]}. "
    "Include exactly nodes 0,1,2,3. Each node must have children with positive weights."
)


@dataclass
class GraphRandomAgent:
    client: OllamaClient
    actions_log: list[dict[str, Any]]
    graph_dir: Path
    timeout: int
    seed: int
    sequence_length: int = 10
    num_predict: int = 240
    max_graph_attempts: int = 10
    queue: list[int] = field(default_factory=list)
    graph: dict[str, Any] | None = None
    graph_context_signature: tuple[Any, ...] | None = None
    generation_count: int = 0

    def get_action(self, context: StepContext) -> AgentDecision:
        context_signature = _context_signature(context)
        if self.graph is None or self.graph_context_signature != context_signature:
            graph, error = self._ask_graph(context)
            if graph is None:
                return AgentDecision(
                    ok=False,
                    event_id=readable_now(),
                    error=error or "GraphRandomAgent failed to build graph.",
                    validation_error_count=context.validation_error_count,
                )
            self.graph = graph
            self.graph_context_signature = context_signature
            self.queue = self._generate_sequence()
        elif not self.queue:
            self.queue = self._generate_sequence()

        event_id = readable_now()
        action = self.queue.pop(0)
        self.actions_log.append(
            {
                "id": event_id,
                "agent": "graph_random",
                "context": {
                    "obs": context.observation,
                    "step": context.step,
                    "queue_remaining": len(self.queue),
                    "graph_context_signature": self.graph_context_signature,
                    "note": "No Ollama call here; action is from queued Python weighted graph walk.",
                },
                "ollama_answer": json.dumps(
                    {
                        "reasons_of_action": [f"GRAPH_RANDOM action={action} queue_remaining={len(self.queue)}"],
                        "action": action,
                    },
                    separators=(",", ":"),
                ),
                "graph_random_queue_remaining": len(self.queue),
            }
        )
        return AgentDecision(
            ok=True,
            event_id=event_id,
            action=action,
            reasons_of_action_len=1,
            validation_error_count=context.validation_error_count,
        )

    def _ask_graph(self, context: StepContext) -> tuple[dict[str, Any] | None, str | None]:
        messages = [
            {"role": "system", "content": GRAPH_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "task": "Create a small weighted transition graph over action nodes.",
                        "allowed_node_ids": LEGAL_ACTIONS,
                        "sequence_length": self.sequence_length,
                        "last_events": context.memory.last_events(8),
                        "known_note": "At this stage nodes are actions only; later nodes may be richer objects.",
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            },
        ]
        last_error = None
        seen_raw: set[str] = set()
        for attempt in range(1, self.max_graph_attempts + 1):
            result = self.client.chat(
                messages if last_error is None else messages + [{"role": "user", "content": f"Fix graph JSON. Error: {last_error}"}],
                timeout=self.timeout,
                temperature=0.2,
                seed=self.seed + context.game * 1000 + context.step * 100 + self.generation_count * 10 + attempt,
                num_predict=self.num_predict,
            )
            raw = result.content
            if raw in seen_raw:
                error = f"duplicate exact graph attempt at attempt {attempt}"
                self._save_graph_attempt(context, attempt, messages, raw, graph=None, error=error, duplicate=True)
                return None, error
            seen_raw.add(raw)
            try:
                parsed = extract_json_object(raw)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error = f"invalid JSON: {exc}"
                self._save_graph_attempt(context, attempt, messages, raw, graph=None, error=last_error, duplicate=False)
                continue
            graph, last_error = self._validate_graph(parsed)
            if graph is not None:
                self.generation_count += 1
                self._save_graph_attempt(context, attempt, messages, raw, graph=graph, error=None, duplicate=False)
                return graph, None
            self._save_graph_attempt(context, attempt, messages, raw, graph=None, error=last_error, duplicate=False)

        return None, last_error or f"failed to build graph after {self.max_graph_attempts} attempts"

    def _validate_graph(self, parsed: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        nodes = parsed.get("nodes")
        if not isinstance(nodes, list):
            return None, "nodes must be a list"
        seen = set()
        clean_nodes = []
        for node in nodes:
            if not isinstance(node, dict):
                return None, "each node must be an object"
            try:
                node_id = int(node.get("id"))
            except (TypeError, ValueError):
                return None, "node id must be integer"
            if node_id not in LEGAL_ACTIONS:
                return None, f"illegal node id {node_id}"
            if node_id in seen:
                return None, f"duplicate node id {node_id}"
            seen.add(node_id)
            children = node.get("children")
            if not isinstance(children, list) or not children:
                return None, f"node {node_id} must have children"
            clean_children = []
            for child in children:
                if not isinstance(child, dict):
                    return None, f"node {node_id} child must be object"
                try:
                    child_id = int(child.get("id"))
                    weight = float(child.get("weight"))
                except (TypeError, ValueError):
                    return None, f"node {node_id} child id/weight invalid"
                if child_id not in LEGAL_ACTIONS:
                    return None, f"node {node_id} child id {child_id} illegal"
                if weight <= 0:
                    return None, f"node {node_id} child weight must be positive"
                clean_children.append({"id": child_id, "weight": weight})
            clean_nodes.append({"id": node_id, "children": clean_children})
        if seen != set(LEGAL_ACTIONS):
            return None, "graph must contain exactly nodes 0,1,2,3"
        return {"nodes": sorted(clean_nodes, key=lambda item: item["id"])}, None

    def _save_graph_attempt(
        self,
        context: StepContext,
        attempt: int,
        messages: list[dict[str, Any]],
        raw: str,
        *,
        graph: dict[str, Any] | None,
        error: str | None,
        duplicate: bool,
    ) -> None:
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        event_id = readable_now()
        safe_id = event_id.replace(":", "-").replace(".", "-")
        attempt_path = self.graph_dir / f"{safe_id}_g{context.game}_s{context.step}_attempt{attempt}.json"
        payload = {
            "attempt": attempt,
            "context_signature": _context_signature(context),
            "raw": raw,
            "graph": graph,
            "valid": graph is not None,
            "error": error,
            "duplicate": duplicate,
        }
        attempt_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        self.actions_log.append(
            {
                "id": event_id,
                "kind": "internal",
                "agent": "graph_random_generator",
                "attempt": attempt,
                "context_signature": _context_signature(context),
                "attempt_path": str(attempt_path),
                "prompt": messages,
                "ollama_answer": raw,
                "graph": graph,
                "valid": graph is not None,
                "duplicate": duplicate,
                "error": error,
            }
        )

    def _generate_sequence(self) -> list[int]:
        assert self.graph is not None
        by_node = {int(node["id"]): node["children"] for node in self.graph["nodes"]}
        rng = random.Random(self.seed + self.generation_count)
        current = rng.choice(LEGAL_ACTIONS)
        sequence = []
        for _ in range(self.sequence_length):
            children = by_node[current]
            total = sum(float(child["weight"]) for child in children)
            point = rng.random() * total
            upto = 0.0
            chosen = int(children[-1]["id"])
            for child in children:
                upto += float(child["weight"])
                if point <= upto:
                    chosen = int(child["id"])
                    break
            sequence.append(chosen)
            current = chosen
        return sequence


def _context_signature(context: StepContext) -> tuple[Any, ...]:
    return (
        tuple(sorted(map(str, context.memory.seen_observations))),
        tuple(sorted(map(str, context.memory.open_states))),
        int(context.memory.novelty_rew),
    )
