from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents.base import AgentDecision, StepContext
from frozen_lake_ollama.memory import readable_now
from frozen_lake_ollama.ollama_client import OllamaClient
from frozen_lake_ollama.prompts import build_action_messages
from frozen_lake_ollama.resources import RagResource
from frozen_lake_ollama.validator import validate_action_response


@dataclass
class SimpleOllamaAgent:
    client: OllamaClient
    rag: RagResource
    graph_images_dir: Path
    actions_log: list[dict[str, Any]]
    timeout: int
    seed: int
    num_predict: int

    def get_action(self, context: StepContext) -> AgentDecision:
        error_message: str | None = None
        attempt = 0
        validation_error_count = context.validation_error_count

        while context.energy.total > 0:
            event_id = readable_now()
            graph_image_path = self.graph_images_dir / f"{event_id.replace(':', '-').replace('.', '-')}_g{context.game}_s{context.step}.png"
            rag_context = self.rag.prompt_context(
                current_memory=context.memory,
                energy=context.energy,
                current_obs=context.observation,
                game=context.game,
                graph_image_path=graph_image_path,
            )
            messages = build_action_messages(
                energy=context.energy,
                game=context.game,
                step=context.step,
                observation=context.observation,
                rag_context=rag_context,
                graph_image_path=graph_image_path,
                error_message=error_message,
            )
            result = self.client.chat(
                messages,
                timeout=self.timeout,
                temperature=0.0,
                seed=self.seed + context.game * 1000 + context.step * 10 + attempt,
                num_predict=self.num_predict,
            )
            self.actions_log.append(
                {
                    "id": event_id,
                    "graph_image_path": str(graph_image_path),
                    "prompt": messages_for_log(messages, graph_image_path),
                    "ollama_answer": result.content,
                    "ollama_done_reason": result.raw.get("done_reason"),
                    "ollama_eval_count": result.raw.get("eval_count"),
                }
            )
            parsed, error = validate_action_response(result.content)
            if parsed is not None:
                return AgentDecision(
                    ok=True,
                    event_id=event_id,
                    action=int(parsed["action"]),
                    reasons_of_action_len=len(parsed["reasons_of_action"]),
                    validation_error_count=0,
                )

            validation_error_count += 1
            fine = context.energy.invalid_json_cost * (2 ** (validation_error_count - 1))
            context.energy.spend_invalid_json(fine)
            error_message = (
                f"Validation mistake #{validation_error_count}. Fine: {fine} energy. "
                f"{error or 'Validator error: unknown invalid format.'} "
                "Return JSON only. Copy this shape and insert correct values: "
                '{"reasons_of_action":["short reason"],"action":2}'
            )
            context.memory.add_validation_error(
                event_id=event_id,
                game=context.game,
                step=context.step,
                error=error_message,
                validation_error_number=validation_error_count,
                fine=fine,
                energy_after=context.energy.total,
            )
            self.rag.update_graph(
                current_memory=context.memory,
                energy=context.energy,
                current_obs=context.observation,
            )
            attempt += 1

        return AgentDecision(
            ok=False,
            error=error_message or "Energy finished before Ollama returned valid action JSON.",
            validation_error_count=validation_error_count,
        )


def messages_for_log(messages: list[dict[str, Any]], graph_image_path: Path) -> list[dict[str, Any]]:
    logged = []
    for message in messages:
        item = dict(message)
        if "images" in item:
            item["images"] = [str(graph_image_path)]
        logged.append(item)
    return logged
