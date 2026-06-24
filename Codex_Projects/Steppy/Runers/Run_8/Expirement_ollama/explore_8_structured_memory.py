from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym


BASE_DIR = Path(__file__).resolve().parent
RUN_8_DIR = BASE_DIR.parent
if str(RUN_8_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_8_DIR))

from steppy_graph_agent.graph_storage import GraphStorage

RUNS_DIR = BASE_DIR / "runs"
DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
ACTION_SPACE = {"0": "LEFT", "1": "DOWN", "2": "RIGHT", "3": "UP"}


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(data), indent=2, sort_keys=True), encoding="utf-8")


def add_graph_output(
    storage: GraphStorage,
    function_nodes: dict[str, str],
    function_key: str,
    *,
    type: str,
    label: str,
    body: Any,
    game: int | None = None,
    step: int | None = None,
) -> str:
    node_id = storage.add_node(type=type, label=label, body=json_safe(body), game=game, step=step)
    storage.add_edge(function_nodes[function_key], node_id, type="output_of")
    return node_id


def build_graph_shell() -> tuple[GraphStorage, dict[str, str]]:
    storage = GraphStorage()
    start = storage.add_node(type="start", label="$S")
    function_nodes = {
        "head": storage.add_node(type="function", label="$head_agent", function="head_agent"),
        "action": storage.add_node(type="function", label="$action_agent", function="action_agent"),
        "action_preserver": storage.add_node(type="function", label="$action_preserver", function="preserve_action"),
        "env": storage.add_node(type="function", label="$env_step", function="env.step"),
        "game_evaluator": storage.add_node(type="function", label="$game_evaluator", function="evaluate_game"),
        "memory_actor": storage.add_node(type="function", label="$memory_actor", function="memory_actor"),
        "structural_preserver": storage.add_node(type="function", label="$structural_preserver", function="structural_preserver"),
        "memory_evaluator": storage.add_node(type="function", label="$memory_evaluator", function="memory_evaluator"),
    }
    chain = [start, *function_nodes.values(), start]
    for source, target in zip(chain, chain[1:]):
        storage.add_edge(source, target, type="control_next")
    return storage, function_nodes


def make_run_dir() -> Path:
    stamp = datetime.now().strftime("explore8_struct_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def reset_env(env: Any) -> tuple[Any, dict[str, Any]]:
    result = env.reset()
    if isinstance(result, tuple):
        return result
    return result, {}


def call_ollama(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int,
    temperature: float,
    seed: int,
    num_predict: int,
) -> tuple[str, float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "30s",
        "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (body.get("message", {}).get("content") or "").strip(), time.perf_counter() - started


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.I)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass
    loose = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if loose:
        try:
            parsed = json.loads(loose.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


def parse_action(text: str) -> tuple[int, dict[str, Any]]:
    parsed = parse_json_object(text)
    action = parsed.get("action")
    if action is None:
        matches = re.findall(r"\b[0-3]\b", text)
        action = matches[-1] if matches else 0
    try:
        action_int = int(action)
    except (TypeError, ValueError):
        action_int = 0
    if action_int not in {0, 1, 2, 3}:
        action_int = 0
    return action_int, parsed


def compact_memory(memory_state: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": memory_state.get("version", 0),
        "known_observations": sorted(memory_state.get("known_observations", []), key=str),
        "observation_action_map": memory_state.get("observation_action_map", {}),
        "terminal_transitions": memory_state.get("terminal_transitions", []),
        "rules": memory_state.get("rules", [])[-8:],
        "source_games": memory_state.get("source_games", []),
    }


def head_prompt(game_index: int, memory_state: dict[str, Any], prompt_notes: dict[str, Any]) -> list[dict[str, str]]:
    payload = {
        "role": "head_agent",
        "task": (
            "Plan an 8-action FrozenLake-v1 non-slippery exploration game. "
            "Subgoal: find as many different observations as possible and avoid known terminal holes. "
            "Memory persists across games, so prefer actions that expand known observations."
        ),
        "game": game_index,
        "action_space": ACTION_SPACE,
        "structured_memory": compact_memory(memory_state),
        "prompt_notes": prompt_notes,
        "return_json_only": {
            "subgoal": "specific 8-step exploration goal",
            "plan": ["8 short action ideas"],
            "avoid": ["concrete transitions to avoid"],
            "memory_to_test": ["which memory claims should be tested"],
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def action_prompt(
    *,
    head_plan: dict[str, Any],
    game_index: int,
    step_index: int,
    current_observation: Any,
    game_events: list[dict[str, Any]],
    memory_state: dict[str, Any],
    prompt_notes: dict[str, Any],
) -> list[dict[str, str]]:
    seen_obs = sorted({event["observation"] for event in game_events}, key=str)
    payload = {
        "role": "action_agent",
        "instruction": (
            "Choose one action. Main local reward is a NEW observation not seen in this game "
            "or previous memory. Avoid transitions memory says are terminal holes. If current "
            "observation has untested actions, prefer an untested action. First need to explore: "
            "do not try to solve reward until the local transition map is richer."
        ),
        "game": game_index,
        "step": step_index,
        "current_observation": current_observation,
        "seen_observations_this_game": seen_obs,
        "events_this_game": game_events,
        "head_plan": head_plan,
        "structured_memory": compact_memory(memory_state),
        "prompt_notes": prompt_notes,
        "return_json_only": {
            "action": "integer 0,1,2,3",
            "reason": "concrete reason from memory/current observation",
            "expected_observation": "known or unknown",
            "memory_used": ["memory ids or transition keys"],
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def game_eval_prompt(game: dict[str, Any], memory_state: dict[str, Any]) -> list[dict[str, str]]:
    payload = {
        "role": "game_evaluator",
        "instruction": "Evaluate local exploration: reward unique observations, concrete useful transitions, and avoiding repeated bad loops.",
        "game": game,
        "memory_before_summary": compact_memory(memory_state),
        "return_json_only": {
            "local_score": 0,
            "message": "short diagnosis",
            "new_observations": [],
            "bad_repeats": [],
            "most_useful_transition": "obs-action-next_obs",
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def memory_actor_prompt(
    *,
    game: dict[str, Any],
    evaluation: dict[str, Any],
    previous_memory: dict[str, Any],
    preserver_feedback: dict[str, Any] | None,
) -> list[dict[str, str]]:
    payload = {
        "role": "memory_actor",
        "instruction": (
            "Create a structured memory patch. Save concrete sequence and data from this game. "
            "The patch must continue previous memory state, may be shorter, and must not contradict it. "
            "Preserve all prior known observations unless you explicitly mark a contradiction with evidence."
        ),
        "previous_memory": compact_memory(previous_memory),
        "game": game,
        "evaluation": evaluation,
        "preserver_feedback_to_fix": preserver_feedback,
        "hard_requirements": [
            "Return one JSON object only, no markdown fences.",
            "The top-level key must be memory_patch.",
            "memory_patch.version_parent must equal the previous memory version.",
            "memory_patch.sequence must contain one item for every game event.",
            "memory_patch.add_transition_facts must contain every observed transition from the sequence.",
            "Use concrete observed values, not placeholders.",
        ],
        "return_exact_shape": {
            "memory_patch": {
                "version_parent": previous_memory.get("version", 0),
                "game_id": game["game"],
                "sequence": [
                    {
                        "step": "integer",
                        "obs_before": "observed value",
                        "action": "integer 0,1,2,3",
                        "obs_after": "observed value",
                        "reward": "float",
                        "done": "boolean",
                    }
                ],
                "add_observations": ["all observed obs_before and obs_after values not already in memory"],
                "add_transition_facts": [
                    {
                        "obs_before": "observed value",
                        "action": "integer 0,1,2,3",
                        "obs_after": "observed value",
                        "reward": "float",
                        "done": "boolean",
                    }
                ],
                "terminal_transitions": ["concrete transitions with done=true"],
                "rules": [{"body": "concrete rule", "evidence": ["game step"], "confidence": 0.0}],
                "contradictions": [],
                "compression_note": "what was shortened and why",
            }
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def structural_preserver_prompt(previous_memory: dict[str, Any], patch: dict[str, Any], game: dict[str, Any]) -> list[dict[str, str]]:
    payload = {
        "role": "structural_preserver",
        "instruction": (
            "Check only structure and preservation. If patch is missing concrete sequence, loses prior observations, "
            "has wrong parent version, or contradicts previous memory without evidence, reject and explain exact problems. "
            "Do not solve the game."
        ),
        "previous_memory": compact_memory(previous_memory),
        "candidate_patch": patch,
        "game_events": game["events"],
        "return_json_only": {
            "pass": True,
            "score": 0.0,
            "problems": [],
            "rewrite_instruction": "what memory_actor must fix",
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def memory_evaluator_prompt(previous_memory: dict[str, Any], candidates: list[dict[str, Any]], game: dict[str, Any]) -> list[dict[str, str]]:
    payload = {
        "role": "memory_evaluator",
        "instruction": "Choose the best memory patch among candidates. Prefer concrete sequence, continuity, no contradictions, and useful observation accumulation.",
        "previous_memory": compact_memory(previous_memory),
        "candidate_patches": candidates,
        "game": game,
        "return_json_only": {
            "chosen_index": 0,
            "reason": "why this patch is best",
            "quality_score": 0.0,
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def deterministic_preserver_check(previous_memory: dict[str, Any], patch: dict[str, Any], game: dict[str, Any]) -> dict[str, Any]:
    problems = []
    memory_patch = patch.get("memory_patch", patch)
    if memory_patch.get("version_parent") != previous_memory.get("version", 0):
        problems.append("version_parent does not match previous memory version")
    sequence = memory_patch.get("sequence")
    if not isinstance(sequence, list) or not sequence:
        problems.append("missing concrete non-empty sequence")
    else:
        if len(sequence) != len(game["events"]):
            problems.append("sequence length does not match game event count")
        for index, item in enumerate(sequence):
            for key in ["step", "obs_before", "action", "obs_after", "reward", "done"]:
                if key not in item:
                    problems.append(f"sequence item {index} missing {key}")
    prior_obs = {str(obs) for obs in previous_memory.get("known_observations", [])}
    patch_obs = {str(obs) for obs in memory_patch.get("add_observations", [])}
    if not prior_obs.issubset(set(map(str, previous_memory.get("known_observations", []))) | patch_obs | prior_obs):
        problems.append("prior observations not preserved")
    transitions = memory_patch.get("add_transition_facts")
    if not isinstance(transitions, list) or not transitions:
        problems.append("missing add_transition_facts")
    return {
        "pass": not problems,
        "score": max(0.0, 1.0 - 0.2 * len(problems)),
        "problems": problems,
        "rewrite_instruction": "; ".join(problems) if problems else "structure ok",
    }


def deterministic_memory_patch(previous_memory: dict[str, Any], game: dict[str, Any]) -> dict[str, Any]:
    sequence = []
    transition_facts = []
    observations = set(str(obs) for obs in previous_memory.get("known_observations", []))
    terminal_transitions = []
    for event in game["events"]:
        item = {
            "step": event["step"],
            "obs_before": str(event["obs_before"]),
            "action": int(event["action"]),
            "obs_after": str(event["observation"]),
            "reward": float(event["reward"]),
            "done": bool(event["done"]),
        }
        sequence.append(item)
        transition_facts.append(dict(item))
        observations.add(item["obs_before"])
        observations.add(item["obs_after"])
        if item["done"]:
            terminal_transitions.append(
                f"{item['obs_before']} --{item['action']}--> {item['obs_after']} ended game with reward {item['reward']}"
            )
    return {
        "memory_patch": {
            "version_parent": previous_memory.get("version", 0),
            "game_id": game["game"],
            "sequence": sequence,
            "add_observations": sorted(observations, key=str),
            "add_transition_facts": transition_facts,
            "terminal_transitions": terminal_transitions,
            "rules": [
                {
                    "body": "Preserve concrete transition sequence exactly; avoid terminal transitions when exploring for new observations.",
                    "evidence": [f"game {game['game']}"],
                    "confidence": 1.0,
                }
            ],
            "contradictions": [],
            "compression_note": "Deterministic fallback patch created after memory actor failed structural preservation.",
        }
    }


def transition_status(memory_state: dict[str, Any], observation: Any, action: int) -> dict[str, Any] | None:
    return memory_state.get("observation_action_map", {}).get(str(observation), {}).get(str(action))


def choose_exploration_action(memory_state: dict[str, Any], observation: Any, game_events: list[dict[str, Any]]) -> int:
    tried_here = {
        int(event["action"])
        for event in game_events
        if str(event.get("obs_before")) == str(observation)
    }
    actions = [0, 1, 2, 3]
    scored: list[tuple[int, int, str]] = []
    for action in actions:
        status = transition_status(memory_state, observation, action)
        terminal_penalty = 100 if status and status.get("done") and float(status.get("reward", 0.0)) <= 0 else 0
        tested_penalty = 10 if status else 0
        repeated_penalty = 5 if action in tried_here else 0
        # Prefer DOWN/RIGHT a little after avoiding known terminal transitions; FrozenLake start needs movement.
        movement_bonus = -1 if action in {1, 2} else 0
        scored.append((terminal_penalty + tested_penalty + repeated_penalty + movement_bonus, action, str(status)))
    scored.sort(key=lambda item: (item[0], item[1]))
    return scored[0][1]


def preserve_action(
    *,
    proposed_action: int,
    memory_state: dict[str, Any],
    observation: Any,
    game_events: list[dict[str, Any]],
) -> dict[str, Any]:
    status = transition_status(memory_state, observation, proposed_action)
    replacement = proposed_action
    reason = "accepted proposed action"
    rejected = False
    if status and status.get("done") and float(status.get("reward", 0.0)) <= 0:
        rejected = True
        replacement = choose_exploration_action(memory_state, observation, game_events)
        reason = f"rejected known terminal-zero transition {observation} --{proposed_action}--> {status.get('obs_after')}"
    elif proposed_action in {
        int(event["action"])
        for event in game_events[-2:]
        if str(event.get("obs_before")) == str(observation)
    }:
        replacement = choose_exploration_action(memory_state, observation, game_events)
        if replacement != proposed_action:
            rejected = True
            reason = f"rejected repeated action {proposed_action} at observation {observation}; exploration preferred"
    return {
        "input_action": proposed_action,
        "action": replacement,
        "rejected": rejected,
        "reason": reason,
        "known_transition": status,
    }


def apply_patch(previous_memory: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    memory_patch = patch.get("memory_patch", patch)
    new_memory = json.loads(json.dumps(previous_memory))
    new_memory["version"] = int(previous_memory.get("version", 0)) + 1
    known = {str(obs) for obs in new_memory.get("known_observations", [])}
    known.update(str(obs) for obs in memory_patch.get("add_observations", []))
    for fact in memory_patch.get("add_transition_facts", []):
        known.add(str(fact.get("obs_before")))
        known.add(str(fact.get("obs_after")))
    for item in memory_patch.get("sequence", []):
        known.add(str(item.get("obs_before")))
        known.add(str(item.get("obs_after")))
    new_memory["known_observations"] = sorted(known, key=str)
    transition_map = new_memory.setdefault("observation_action_map", {})
    for fact in memory_patch.get("add_transition_facts", []):
        obs = str(fact.get("obs_before"))
        action = str(fact.get("action"))
        transition_map.setdefault(obs, {})[action] = {
            "obs_after": str(fact.get("obs_after")),
            "reward": float(fact.get("reward", 0.0)),
            "done": bool(fact.get("done", False)),
            "source": f"game {memory_patch.get('game_id')}",
        }
    new_memory.setdefault("terminal_transitions", []).extend(memory_patch.get("terminal_transitions", []))
    new_memory.setdefault("rules", []).extend(memory_patch.get("rules", []))
    new_memory.setdefault("source_games", []).append(
        {
            "game": memory_patch.get("game_id"),
            "sequence": memory_patch.get("sequence", []),
            "compression_note": memory_patch.get("compression_note"),
        }
    )
    return new_memory


def summarize_game(game_index: int, events: list[dict[str, Any]]) -> dict[str, Any]:
    actions = [event["action"] for event in events]
    observations = [event["observation"] for event in events]
    unique_observations = sorted(set(map(str, observations)), key=str)
    return {
        "game": game_index,
        "events": events,
        "actions": actions,
        "observations": observations,
        "unique_observations": unique_observations,
        "unique_observation_count": len(unique_observations),
        "ended_early": any(event["done"] for event in events),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="8-action FrozenLake exploration with structured memory preservation.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--actions-per-game", type=int, default=20)
    parser.add_argument("--max-memory-attempts", type=int, default=3)
    parser.add_argument("--action-mode", choices=["ollama", "hybrid"], default="hybrid")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=8120)
    parser.add_argument("--num-predict", type=int, default=320)
    parser.add_argument("--run-dir", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or make_run_dir()
    results_path = run_dir / "results.json"
    report_path = run_dir / "report.md"
    trace_path = run_dir / "trace.txt"
    graph_path = run_dir / "memory_graph.json"

    env = gym.make("FrozenLake-v1", is_slippery=False)
    storage, function_nodes = build_graph_shell()
    memory_state: dict[str, Any] = {
        "version": 0,
        "known_observations": [],
        "observation_action_map": {},
        "terminal_transitions": [],
        "rules": [],
        "source_games": [],
    }
    prompt_notes = {
        "head_agent": "Plan 8 actions to maximize cumulative observations across games.",
        "action_agent": "Prefer actions untested at current observation and avoid terminal transitions from memory.",
    }
    games: list[dict[str, Any]] = []
    trace: list[str] = []

    try:
        for game_index in range(1, args.games + 1):
            observation, _ = reset_env(env)
            events: list[dict[str, Any]] = []
            trace.append(f"\n# GAME {game_index} start_obs={observation} memory_version={memory_state['version']}")

            head_content, head_elapsed = call_ollama(
                url=args.url,
                model=args.model,
                messages=head_prompt(game_index, memory_state, prompt_notes),
                timeout=args.timeout,
                temperature=args.temperature,
                seed=args.seed + game_index,
                num_predict=args.num_predict,
            )
            head_plan = parse_json_object(head_content)
            add_graph_output(
                storage,
                function_nodes,
                "head",
                type="llm_output",
                label="head plan",
                body={"content": head_content, "parsed": head_plan, "elapsed_sec": round(head_elapsed, 3)},
                game=game_index,
            )
            trace.append(f"HEAD_AGENT {head_elapsed:.1f}s\n{head_content}")

            previous_observation = observation
            for step_index in range(args.actions_per_game):
                if args.action_mode == "ollama" or step_index == 0:
                    action_content, action_elapsed = call_ollama(
                        url=args.url,
                        model=args.model,
                        messages=action_prompt(
                            head_plan=head_plan,
                            game_index=game_index,
                            step_index=step_index,
                            current_observation=observation,
                            game_events=events,
                            memory_state=memory_state,
                            prompt_notes=prompt_notes,
                        ),
                        timeout=args.timeout,
                        temperature=0.0,
                        seed=args.seed + 100 + game_index * 20 + step_index,
                        num_predict=260,
                    )
                    proposed_action, action_parsed = parse_action(action_content)
                else:
                    proposed_action = choose_exploration_action(memory_state, observation, events)
                    action_parsed = {
                        "action": proposed_action,
                        "reason": "hybrid deterministic explorer chose untested/non-terminal transition from structured memory",
                    }
                    action_content = json.dumps(action_parsed)
                    action_elapsed = 0.0
                action_node = add_graph_output(
                    storage,
                    function_nodes,
                    "action",
                    type="agent_action",
                    label=f"proposed_action={proposed_action}",
                    body={"content": action_content, "parsed": action_parsed, "elapsed_sec": round(action_elapsed, 3)},
                    game=game_index,
                    step=step_index,
                )
                preserved = preserve_action(
                    proposed_action=proposed_action,
                    memory_state=memory_state,
                    observation=observation,
                    game_events=events,
                )
                action = int(preserved["action"])
                preserver_node = add_graph_output(
                    storage,
                    function_nodes,
                    "action_preserver",
                    type="action_preserver",
                    label=f"action={action}",
                    body=preserved,
                    game=game_index,
                    step=step_index,
                )
                storage.add_edge(action_node, preserver_node, type="verified_by")
                previous_observation = observation
                step_result = env.step(action)
                if len(step_result) == 5:
                    observation, reward, terminated, truncated, _info = step_result
                    done = bool(terminated or truncated)
                else:
                    observation, reward, done, _info = step_result
                    done = bool(done)
                event = {
                    "game": game_index,
                    "step": step_index,
                    "obs_before": json_safe(previous_observation),
                    "action": action,
                    "proposed_action": proposed_action,
                    "action_preserver": preserved,
                    "observation": json_safe(observation),
                    "reward": float(reward),
                    "done": done,
                    "action_output": action_content,
                    "action_parsed": action_parsed,
                    "action_elapsed_sec": round(action_elapsed, 3),
                }
                env_node = add_graph_output(
                    storage,
                    function_nodes,
                    "env",
                    type="env_observation",
                    label=f"obs={observation}",
                    body=event,
                    game=game_index,
                    step=step_index,
                )
                storage.add_edge(preserver_node, env_node, type="caused")
                events.append(event)
                trace.append(f"STEP {step_index} {previous_observation} --{action}--> {observation} r={reward} done={done}")
                if done:
                    break

            game = summarize_game(game_index, events)
            eval_content, eval_elapsed = call_ollama(
                url=args.url,
                model=args.model,
                messages=game_eval_prompt(game, memory_state),
                timeout=args.timeout,
                temperature=0.0,
                seed=args.seed + 400 + game_index,
                num_predict=260,
            )
            game_eval = parse_json_object(eval_content) or {"message": eval_content}
            eval_node = add_graph_output(
                storage,
                function_nodes,
                "game_evaluator",
                type="evaluation",
                label=f"game {game_index} evaluation",
                body={"content": eval_content, "parsed": game_eval, "elapsed_sec": round(eval_elapsed, 3)},
                game=game_index,
            )
            game["evaluation"] = game_eval
            game["head_output"] = head_content
            trace.append(f"EVALUATOR {eval_elapsed:.1f}s\n{eval_content}")

            candidates = []
            preserver_feedback: dict[str, Any] | None = None
            for memory_attempt in range(1, args.max_memory_attempts + 1):
                memory_content, memory_elapsed = call_ollama(
                    url=args.url,
                    model=args.model,
                    messages=memory_actor_prompt(
                        game=game,
                        evaluation=game_eval,
                        previous_memory=memory_state,
                        preserver_feedback=preserver_feedback,
                    ),
                    timeout=args.timeout,
                    temperature=args.temperature,
                    seed=args.seed + 600 + game_index * 10 + memory_attempt,
                    num_predict=max(args.num_predict, 760),
                )
                patch = parse_json_object(memory_content)
                memory_actor_node = add_graph_output(
                    storage,
                    function_nodes,
                    "memory_actor",
                    type="memory_patch_candidate",
                    label=f"game {game_index} memory attempt {memory_attempt}",
                    body={"content": memory_content, "patch": patch, "elapsed_sec": round(memory_elapsed, 3)},
                    game=game_index,
                )
                storage.add_edge(eval_node, memory_actor_node, type="input_to")
                deterministic_check = deterministic_preserver_check(memory_state, patch, game)
                preserver_content, preserver_elapsed = call_ollama(
                    url=args.url,
                    model=args.model,
                    messages=structural_preserver_prompt(memory_state, patch, game),
                    timeout=args.timeout,
                    temperature=0.0,
                    seed=args.seed + 700 + game_index * 10 + memory_attempt,
                    num_predict=260,
                )
                llm_preserver = parse_json_object(preserver_content) or {"pass": False, "problems": [preserver_content]}
                structural_node = add_graph_output(
                    storage,
                    function_nodes,
                    "structural_preserver",
                    type="structural_preserver",
                    label=f"game {game_index} preserver {memory_attempt}",
                    body={
                        "content": preserver_content,
                        "parsed": llm_preserver,
                        "deterministic": deterministic_check,
                        "elapsed_sec": round(preserver_elapsed, 3),
                    },
                    game=game_index,
                )
                storage.add_edge(memory_actor_node, structural_node, type="checked_by")
                combined_pass = bool(deterministic_check["pass"] and llm_preserver.get("pass"))
                candidate = {
                    "attempt": memory_attempt,
                    "memory_actor_output": memory_content,
                    "patch": patch,
                    "deterministic_preserver": deterministic_check,
                    "structural_preserver_output": preserver_content,
                    "structural_preserver": llm_preserver,
                    "combined_pass": combined_pass,
                    "memory_elapsed_sec": round(memory_elapsed, 3),
                    "preserver_elapsed_sec": round(preserver_elapsed, 3),
                }
                candidates.append(candidate)
                trace.append(
                    f"MEMORY_ATTEMPT {memory_attempt} pass={combined_pass} "
                    f"deterministic={deterministic_check['pass']} llm={llm_preserver.get('pass')}"
                )
                if combined_pass:
                    break
                preserver_feedback = {
                    "deterministic_problems": deterministic_check.get("problems", []),
                    "llm_problems": llm_preserver.get("problems", []),
                    "rewrite_instruction": llm_preserver.get("rewrite_instruction") or deterministic_check.get("rewrite_instruction"),
                }

            if not any(candidate["combined_pass"] for candidate in candidates):
                fallback_patch = deterministic_memory_patch(memory_state, game)
                fallback_check = deterministic_preserver_check(memory_state, fallback_patch, game)
                candidates.append(
                    {
                        "attempt": "deterministic_fallback",
                        "memory_actor_output": json.dumps(fallback_patch, indent=2),
                        "patch": fallback_patch,
                        "deterministic_preserver": fallback_check,
                        "structural_preserver_output": "deterministic fallback; no LLM preserver call",
                        "structural_preserver": {
                            "pass": fallback_check["pass"],
                            "score": fallback_check["score"],
                            "problems": fallback_check["problems"],
                            "rewrite_instruction": fallback_check["rewrite_instruction"],
                        },
                        "combined_pass": fallback_check["pass"],
                        "memory_elapsed_sec": 0.0,
                        "preserver_elapsed_sec": 0.0,
                    }
                )

            eval_memory_content, eval_memory_elapsed = call_ollama(
                url=args.url,
                model=args.model,
                messages=memory_evaluator_prompt(memory_state, candidates, game),
                timeout=args.timeout,
                temperature=0.0,
                seed=args.seed + 900 + game_index,
                num_predict=260,
            )
            memory_eval = parse_json_object(eval_memory_content) or {"chosen_index": 0, "reason": eval_memory_content}
            memory_eval_node = add_graph_output(
                storage,
                function_nodes,
                "memory_evaluator",
                type="memory_evaluation",
                label=f"game {game_index} memory evaluation",
                body={"content": eval_memory_content, "parsed": memory_eval, "elapsed_sec": round(eval_memory_elapsed, 3)},
                game=game_index,
            )
            chosen_index = int(memory_eval.get("chosen_index", 0) or 0)
            if not 0 <= chosen_index < len(candidates):
                chosen_index = max(range(len(candidates)), key=lambda i: candidates[i]["deterministic_preserver"]["score"])
            if not candidates[chosen_index]["combined_pass"]:
                passing = [i for i, candidate in enumerate(candidates) if candidate["combined_pass"]]
                if passing:
                    chosen_index = passing[0]
            chosen = candidates[chosen_index]
            chosen_node = storage.add_node(
                type="memory_patch",
                label=f"game {game_index} chosen patch",
                body=json_safe(chosen["patch"]),
                game=game_index,
            )
            storage.add_edge(memory_eval_node, chosen_node, type="selected")
            memory_state = apply_patch(memory_state, chosen["patch"])
            memory_state_node = storage.add_node(
                type="memory_state",
                label=f"memory version {int(memory_state.get('version', 0))}",
                body=json_safe(compact_memory(memory_state)),
                game=game_index,
            )
            storage.add_edge(chosen_node, memory_state_node, type="applied_as")
            game["memory_candidates"] = candidates
            game["memory_evaluation"] = memory_eval
            game["chosen_memory_candidate_index"] = chosen_index
            game["memory_after"] = compact_memory(memory_state)
            games.append(game)

            print(
                f"game={game_index} actions={game['actions']} obs={game['observations']} "
                f"unique_obs={game['unique_observation_count']} memory_version={memory_state['version']} "
                f"chosen_patch={chosen_index} pass={chosen['combined_pass']}",
                flush=True,
            )
            write_json(results_path, {"games": games, "memory_state": memory_state})
            storage.save(graph_path)
            trace_path.write_text("\n\n".join(trace), encoding="utf-8")
    finally:
        env.close()

    report = [
        "# Explore 8 Structured Memory Experiment",
        "",
        "| game | actions | observations | unique obs | ended early | memory version | chosen patch pass |",
        "|---:|---|---|---:|:---:|---:|:---:|",
    ]
    for game in games:
        chosen = game["memory_candidates"][game["chosen_memory_candidate_index"]]
        report.append(
            f"| {game['game']} | {game['actions']} | {game['observations']} | "
            f"{game['unique_observation_count']} | {game['ended_early']} | "
            f"{game['memory_after']['version']} | {chosen['combined_pass']} |"
        )
    report.append("")
    report.append("## Final Structured Memory")
    report.append("```json")
    report.append(json.dumps(json_safe(compact_memory(memory_state)), indent=2))
    report.append("```")
    report.append("")
    report.append("## Preserver / Evaluator Notes")
    for game in games:
        report.append(f"\n### Game {game['game']}")
        for candidate in game["memory_candidates"]:
            report.append(
                f"- candidate {candidate['attempt']}: pass={candidate['combined_pass']}; "
                f"deterministic_problems={candidate['deterministic_preserver'].get('problems')}; "
                f"llm_problems={candidate['structural_preserver'].get('problems')}"
            )
        report.append(f"- memory evaluator: {game['memory_evaluation']}")
    report_path.write_text("\n".join(report), encoding="utf-8")
    write_json(results_path, {"games": games, "memory_state": memory_state})
    storage.save(graph_path)
    trace_path.write_text("\n\n".join(trace), encoding="utf-8")
    print(f"Saved results: {results_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved trace: {trace_path}")
    print(f"Saved graph: {graph_path}")


if __name__ == "__main__":
    main()
