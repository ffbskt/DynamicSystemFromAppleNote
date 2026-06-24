from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from steppy_graph_agent.energy_manager import EnergyManager, EnergyState
from steppy_graph_agent.graph_storage import GraphStorage
from steppy_graph_agent.memory_manager import MemoryManager


BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
STRING_SEQ_PROMPT_EVENTS = 120
DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_ENV_ID = "FrozenLake-v1"
ACTION_SPACE = {"0": "LEFT", "1": "DOWN", "2": "RIGHT", "3": "UP"}
ACTION_NAME_TO_INT = {"LEFT": 0, "DOWN": 1, "RIGHT": 2, "UP": 3}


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


def reset_env(env: Any) -> tuple[Any, dict[str, Any]]:
    result = env.reset()
    if isinstance(result, tuple):
        return result
    return result, {}


def now_sec(started_at: float) -> float:
    return round(time.perf_counter() - started_at, 6)


def env_event(*, started_at: float, action: int | None, observation: Any, reward: float | None, done: bool) -> dict[str, Any]:
    return {
        "time_sec": now_sec(started_at),
        "action": action,
        "obs": json_safe(observation),
        "reward": reward,
        "done": done,
    }


def default_instruction_prompt() -> dict[str, Any]:
    return {
        "schema_version": 7,
        "objective": "Control the environment and get reward as fast as possible.",
        "action_space": ACTION_SPACE,
        "analyst_instruction": (
            "You are the ANALYST for a reinforcement-learning environment. Do not choose "
            "the final action. Use only string_seq_window and current_env_return. Extract "
            "the action sequence, observation sequence, and action:observation sequence. "
            "Find repeated action cycles, observation cycles, combined cycles, same-obs "
            "zero-reward actions, terminal-zero actions, and repeated actions without "
            "reward. Criticize the previous sequence. Compare exploration vs exploitation. "
            "If no positive reward exists, exploitation is weak and exploration toward new "
            "observations is preferred. Suggest which observation/state is good to reach "
            "next, what to avoid, and what actions may improve exploration. Natural "
            "language is allowed. End with ANALYST_JSON containing bad_cycles, bad_actions, "
            "promising_goals, exploration_plan, and avoid_plan."
        ),
        "action_instruction": (
            "You are the ACTION MODEL. You receive current_env_return, string_seq_window, "
            "temporary_memory, and the ANALYST output. Check the analyst logic and missing "
            "points before choosing. Reject actions that recently kept the same observation "
            "with reward 0, caused done=true with reward 0 from similar context, or continue "
            "a visible cycle. If no positive reward was found, prefer exploration toward a "
            "new observation. Important: if the same action produced the same observation "
            "with reward 0 two times, risk is stuck, not unknown, and decision must be reject. "
            "Never choose a row marked reject. Build an action_table for actions 0,1,2,3 and choose exactly "
            "one action. Return JSON only with critic, action_table, action, why_action, "
            "and optional temporary_memory."
        ),
        "response_contract": {
            "analyst": "natural analysis plus ANALYST_JSON block",
            "action": "strict JSON with concrete action",
        },
        "Temporary_instructions": {
            "experiment_lesson": "Two-call decision: analyst critiques sequence, action model verifies and chooses.",
            "policy_rules": [
                "Analyst should criticize loops, terminal-zero actions, and exploration quality.",
                "Action model should verify analyst output instead of blindly trusting it.",
                "If no positive reward exists, prefer exploration over exploitation.",
                "Reject visible zero-reward loops and terminal-zero paths.",
                "If same action and same obs repeat with reward 0 twice, reject that action.",
                "Only the action model action is sent to env.step.",
            ],
        },
    }


def stable_json(data: Any) -> str:
    return json.dumps(json_safe(data), sort_keys=True, separators=(",", ":"))


def call_ollama(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    keep_alive: str,
    timeout: int,
    temperature: float,
    seed: int,
    num_predict: int,
) -> tuple[dict[str, Any], float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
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
    return body, time.perf_counter() - started


def strip_think_blocks(content: str) -> tuple[str | None, str]:
    matches = re.findall(r"<think>(.*?)</think>", content, flags=re.DOTALL | re.I)
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.I).strip()
    thoughts = "\n\n".join(match.strip() for match in matches if match.strip())
    return thoughts or None, cleaned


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


def normalize_action(action: Any) -> int | None:
    if isinstance(action, str):
        stripped = action.strip().upper()
        if stripped in ACTION_NAME_TO_INT:
            return ACTION_NAME_TO_INT[stripped]
        try:
            return int(stripped)
        except ValueError:
            return None
    try:
        return int(action)
    except (TypeError, ValueError):
        return None


def parse_action_response(content: str, action_count: int) -> dict[str, Any]:
    think_block, cleaned = strip_think_blocks(content)
    parsed = parse_json_object(cleaned)
    action = parsed.get("action")
    if action is None:
        choose_rows = re.findall(
            r'"action"\s*:\s*([0-3])\s*,(?:(?!\{).)*?"decision"\s*:\s*"choose"',
            cleaned,
            flags=re.I | re.S,
        )
        if choose_rows:
            action = choose_rows[-1]
    if action is None:
        final_action_match = re.search(r"FINAL_ACTION\s*:\s*([0-3]|LEFT|DOWN|RIGHT|UP)\b", cleaned, flags=re.I)
        if final_action_match:
            action = final_action_match.group(1)
    if action is None:
        choice_matches = re.findall(
            r"(?:choose|choosing|chosen|try|trying)\s+(?:action\s+)?([0-3]|LEFT|DOWN|RIGHT|UP)\b",
            cleaned,
            flags=re.I,
        )
        if choice_matches:
            action = choice_matches[-1]
    if action is None:
        numbers = re.findall(r"-?\d+", cleaned)
        action = numbers[-1] if numbers else 0
    action_int = normalize_action(action)
    if action_int is None or not 0 <= action_int < action_count:
        action_int = 0
    temporary_memory = parsed.get("temporary_memory")
    if temporary_memory is None:
        temporary_memory = parsed.get("Temporary_instructions") or parsed.get("temporary_instructions")
    return {
        "action": action_int,
        "critic": parsed.get("critic"),
        "action_table": parsed.get("action_table") or parsed.get("action_decision_table"),
        "why_action": parsed.get("why_action"),
        "temporary_memory": temporary_memory,
        "temporary_update_mode": str(parsed.get("temporary_update_mode", "append")).lower(),
        "parsed": parsed,
        "parse_ok": bool(parsed),
        "thinking": think_block,
        "content": content,
    }


def compact_events(events: list[dict[str, Any]], max_events: int) -> list[dict[str, Any]]:
    start_index = max(0, len(events) - max_events)
    return [
        {"i": index, "a": event.get("action"), "o": event.get("obs"), "r": event.get("reward"), "d": event.get("done")}
        for index, event in enumerate(events[start_index:], start=start_index)
    ]


def cycle_lesson() -> dict[str, Any]:
    return {
        "definition": "A cycle is a repeated action, observation, or combined action:observation pattern.",
        "synthetic_example_text": "If actions are '2 0 2 0' and observations are '1 0 1 0', then action cycle '2 0', observation cycle '1 0', and combined cycle '2:1 0:0' repeat. This is only an example, not the current log.",
        "runner_rule": "If no reward has been found, exploration is better than repeating zero-reward cycles.",
    }


def synthetic_decision_examples() -> list[dict[str, Any]]:
    return [
        {"name": "zero_reward_cycle_lesson", "lesson": "Synthetic example only: reject repeated zero-reward cycles."},
        {"name": "terminal_zero_lesson", "lesson": "Synthetic example only: terminal zero paths are risky."},
        {"name": "exploration_vs_exploitation", "lesson": "If reward is always 0, choose exploration over exploitation."},
    ]


def shared_payload(*, instruction_prompt: dict[str, Any], string_seq: list[dict[str, Any]], env_return: dict[str, Any], string_seq_prompt_lines: int) -> dict[str, Any]:
    return {
        "objective": instruction_prompt.get("objective"),
        "temporary_memory": instruction_prompt.get("Temporary_instructions", {}),
        "action_space": ACTION_SPACE,
        "cycle_lesson": cycle_lesson(),
        "synthetic_decision_examples": synthetic_decision_examples(),
        "string_seq_window": compact_events(string_seq, max_events=string_seq_prompt_lines),
        "string_seq_window_size": string_seq_prompt_lines,
        "current_env_return": env_return,
    }


def compose_analyst_messages(*, instruction_prompt: dict[str, Any], string_seq: list[dict[str, Any]], env_return: dict[str, Any], string_seq_prompt_lines: int) -> list[dict[str, str]]:
    payload = shared_payload(
        instruction_prompt=instruction_prompt,
        string_seq=string_seq,
        env_return=env_return,
        string_seq_prompt_lines=string_seq_prompt_lines,
    )
    payload["instruction"] = instruction_prompt.get("analyst_instruction")
    payload["answer_format"] = [
        "Natural analysis is allowed.",
        "Use only string_seq_window for sequences.",
        "Extract action_sequence, observation_sequence, and combined action:observation sequence.",
        "Criticize cycles, terminal-zero paths, and exploration quality.",
        "End with ANALYST_JSON: {bad_cycles,bad_actions,promising_goals,exploration_plan,avoid_plan}",
    ]
    return [{"role": "user", "content": json.dumps(json_safe(payload), indent=2)}]


def compose_action_messages(*, instruction_prompt: dict[str, Any], string_seq: list[dict[str, Any]], env_return: dict[str, Any], string_seq_prompt_lines: int, analyst_output: str) -> list[dict[str, str]]:
    payload = shared_payload(
        instruction_prompt=instruction_prompt,
        string_seq=string_seq,
        env_return=env_return,
        string_seq_prompt_lines=string_seq_prompt_lines,
    )
    payload["instruction"] = instruction_prompt.get("action_instruction")
    payload["analyst_output"] = analyst_output
    payload["return_json_only"] = {
        "critic": {"analyst_logic_ok": "true/false", "missing_points": [], "corrected_plan": "short plan"},
        "action_table": [
            {"action": 0, "evidence_from_string_seq": "short evidence", "risk": "cycle/terminal_zero/stuck/unknown/promising", "decision": "reject/candidate/choose"},
            {"action": 1, "evidence_from_string_seq": "short evidence", "risk": "cycle/terminal_zero/stuck/unknown/promising", "decision": "reject/candidate/choose"},
            {"action": 2, "evidence_from_string_seq": "short evidence", "risk": "cycle/terminal_zero/stuck/unknown/promising", "decision": "reject/candidate/choose"},
            {"action": 3, "evidence_from_string_seq": "short evidence", "risk": "cycle/terminal_zero/stuck/unknown/promising", "decision": "reject/candidate/choose"},
        ],
        "action": "integer 0,1,2,3",
        "why_action": "short reason",
        "temporary_memory": "optional compact object update",
    }
    return [{"role": "user", "content": json.dumps(json_safe(payload), indent=2)}]


def merge_temporary_instructions(current: Any, update: Any, *, mode: str) -> Any:
    if update is None:
        return current
    if mode == "rewrite":
        return update
    if current in (None, ""):
        return update
    if isinstance(current, dict) and isinstance(update, dict):
        merged = dict(current)
        for key, value in update.items():
            if key in merged and isinstance(merged[key], list):
                merged[key].extend(value if isinstance(value, list) else [value])
                deduped = []
                seen = set()
                for item in merged[key]:
                    marker = stable_json(item)
                    if marker not in seen:
                        seen.add(marker)
                        deduped.append(item)
                merged[key] = deduped
            elif key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            elif key in merged and merged[key] != value:
                merged[key] = [merged[key], value]
            else:
                merged[key] = value
        return merged
    if isinstance(current, list):
        return current + (update if isinstance(update, list) else [update])
    return [current, update]


def make_run_dir() -> Path:
    stamp = datetime.now().strftime("frozenlake_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / stamp
    suffix = 1
    while run_dir.exists():
        run_dir = RUNS_DIR / f"{stamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


def short_json(value: Any, limit: int = 1600) -> str:
    text = json.dumps(json_safe(value), indent=2, sort_keys=True)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... <truncated>"


def add_function_nodes(storage: GraphStorage) -> dict[str, str]:
    start = storage.add_node(type="start", label="$S")
    functions = {
        "observe": storage.add_node(type="function", label="$observe_context", function="observe_context"),
        "analyst_prompt": storage.add_node(type="function", label="$build_analyst_prompt", function="compose_analyst_messages"),
        "analyst": storage.add_node(type="function", label="$analyst_agent", function="call_ollama_analyst"),
        "action_prompt": storage.add_node(type="function", label="$build_action_prompt", function="compose_action_messages"),
        "action": storage.add_node(type="function", label="$action_agent", function="call_ollama_action"),
        "parse": storage.add_node(type="function", label="$parse_action", function="parse_action_response"),
        "env": storage.add_node(type="function", label="$env_step", function="env.step"),
        "store": storage.add_node(type="function", label="$store_transition", function="store_transition"),
        "energy": storage.add_node(type="function", label="$update_energy", function="update_energy"),
    }
    chain = [start, *functions.values(), start]
    for source, target in zip(chain, chain[1:]):
        storage.add_edge(source, target, type="control_next")
    functions["start"] = start
    return functions


def add_output(storage: GraphStorage, function_node_id: str, *, type: str, label: str, body: Any, step: int) -> str:
    node_id = storage.add_node(type=type, label=label, body=json_safe(body), step=step)
    storage.add_edge(function_node_id, node_id, type="output_of")
    return node_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Run_8 graph memory pipeline on FrozenLake with real Ollama, using Run_7 settings.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--keep-alive", default="30s")
    parser.add_argument("--max-env-steps", type=int, default=10)
    parser.add_argument("--target-wins", type=int, default=1)
    parser.add_argument("--slippery", action="store_true", help="Use slippery FrozenLake dynamics like Run_7.")
    parser.add_argument("--string-seq-prompt-lines", type=int, default=STRING_SEQ_PROMPT_EVENTS)
    parser.add_argument("--analyst-temperature", type=float, default=0.4)
    parser.add_argument("--action-temperature", type=float, default=0.0)
    parser.add_argument("--analyst-seed", type=int, default=7101)
    parser.add_argument("--action-seed", type=int, default=9107)
    parser.add_argument("--analyst-num-predict", type=int, default=700)
    parser.add_argument("--action-num-predict", type=int, default=420)
    parser.add_argument("--run-dir", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or make_run_dir()
    trace_path = run_dir / "trace.txt"
    graph_path = run_dir / "memory_graph.json"
    string_seq_path = run_dir / "string_seq.json"

    instruction_prompt = default_instruction_prompt()
    storage = GraphStorage()
    functions = add_function_nodes(storage)
    energy = EnergyState(energy=100)

    env_kwargs = {}
    if args.env_id == "FrozenLake-v1":
        env_kwargs["is_slippery"] = args.slippery
    env = gym.make(args.env_id, **env_kwargs)

    string_seq: list[dict[str, Any]] = []
    started_at = time.perf_counter()
    wins = 0
    observation, _reset_info = reset_env(env)
    current_return = env_event(started_at=started_at, action=None, observation=observation, reward=None, done=False)
    trace_lines: list[str] = []

    try:
        while wins < args.target_wins and len(string_seq) < args.max_env_steps and energy.energy > 0:
            step_index = len(string_seq)
            trace_lines.append("=" * 80)
            trace_lines.append(f"STEP {step_index} energy={energy.energy} memory_size={energy.memory_size} obs={current_return.get('obs')}")

            context_body = {
                "context_type": "upper_level",
                "env_id": args.env_id,
                "action_space": ACTION_SPACE,
                "energy": energy.energy,
                "memory_size": energy.memory_size,
                "current_env_return": current_return,
                "last_3_steps": string_seq[-3:],
                "active_memory": MemoryManager(storage).active_memory_text(),
            }
            add_output(storage, functions["observe"], type="context", label="$observe_context.result", body=context_body, step=step_index)
            trace_lines.append("\n$observe_context")
            trace_lines.append(short_json(context_body))

            analyst_messages = compose_analyst_messages(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
                env_return=current_return,
                string_seq_prompt_lines=args.string_seq_prompt_lines,
            )
            add_output(storage, functions["analyst_prompt"], type="prompt", label="$analyst_prompt", body=analyst_messages, step=step_index)
            trace_lines.append("\n$build_analyst_prompt")
            trace_lines.append(short_json(analyst_messages))

            try:
                analyst_body, analyst_elapsed = call_ollama(
                    url=args.url,
                    model=args.model,
                    messages=analyst_messages,
                    keep_alive=args.keep_alive,
                    timeout=args.timeout,
                    temperature=args.analyst_temperature,
                    seed=args.analyst_seed,
                    num_predict=args.analyst_num_predict,
                )
            except urllib.error.URLError as exc:
                raise SystemExit(f"Could not reach Ollama at {args.url} with model {args.model!r}.") from exc

            analyst_content = (analyst_body.get("message", {}).get("content") or "").strip()
            add_output(
                storage,
                functions["analyst"],
                type="llm_output",
                label="$analyst_agent.output",
                body={"content": analyst_content, "elapsed_sec": round(analyst_elapsed, 3), "raw": analyst_body},
                step=step_index,
            )
            trace_lines.append("\n$analyst_agent")
            trace_lines.append(analyst_content)

            action_messages = compose_action_messages(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
                env_return=current_return,
                string_seq_prompt_lines=args.string_seq_prompt_lines,
                analyst_output=analyst_content,
            )
            add_output(storage, functions["action_prompt"], type="prompt", label="$action_prompt", body=action_messages, step=step_index)
            trace_lines.append("\n$build_action_prompt")
            trace_lines.append(short_json(action_messages))

            action_body, action_elapsed = call_ollama(
                url=args.url,
                model=args.model,
                messages=action_messages,
                keep_alive=args.keep_alive,
                timeout=args.timeout,
                temperature=args.action_temperature,
                seed=args.action_seed,
                num_predict=args.action_num_predict,
            )
            action_content = (action_body.get("message", {}).get("content") or "").strip()
            add_output(
                storage,
                functions["action"],
                type="llm_output",
                label="$action_agent.output",
                body={"content": action_content, "elapsed_sec": round(action_elapsed, 3), "raw": action_body},
                step=step_index,
            )
            trace_lines.append("\n$action_agent")
            trace_lines.append(action_content)

            action_result = parse_action_response(action_content, env.action_space.n)
            action = action_result["action"]
            parse_id = add_output(storage, functions["parse"], type="agent_action", label=f"action={action}", body=action_result, step=step_index)
            trace_lines.append("\n$parse_action")
            trace_lines.append(short_json(action_result))

            if action_result["temporary_memory"] is not None:
                instruction_prompt["Temporary_instructions"] = merge_temporary_instructions(
                    instruction_prompt.get("Temporary_instructions", {}),
                    action_result["temporary_memory"],
                    mode=action_result["temporary_update_mode"],
                )

            step_result = env.step(action)
            if len(step_result) == 5:
                observation, reward, terminated, truncated, info = step_result
                done = bool(terminated or truncated)
            else:
                observation, reward, done, info = step_result
                done = bool(done)
            env_body = {
                "action": action,
                "observation": json_safe(observation),
                "reward": float(reward),
                "done": done,
                "info": json_safe(info),
            }
            env_id = add_output(storage, functions["env"], type="env_observation", label=f"obs={observation}", body=env_body, step=step_index)
            storage.add_edge(parse_id, env_id, type="caused")
            trace_lines.append("\n$env_step")
            trace_lines.append(short_json(env_body))

            current_return = env_event(
                started_at=started_at,
                action=action,
                observation=observation,
                reward=float(reward),
                done=done,
            )
            current_return["analyst_output"] = analyst_content
            current_return["analyst_elapsed_sec"] = round(analyst_elapsed, 3)
            current_return["action_model_output"] = action_content
            current_return["action_model_elapsed_sec"] = round(action_elapsed, 3)
            if action_result["critic"]:
                current_return["critic"] = action_result["critic"]
            if action_result["action_table"]:
                current_return["action_table"] = action_result["action_table"]
            if action_result["why_action"]:
                current_return["why_action"] = action_result["why_action"]
            if not action_result["parse_ok"]:
                current_return["parse_warning"] = "action_model_json_not_parseable"
            string_seq.append(current_return)

            step_node_id = storage.add_node(
                type="step",
                label=f"step {step_index}",
                index=step_index,
                action=action,
                observation=json_safe(observation),
                reward=float(reward),
                done=done,
            )
            storage.add_edge(functions["store"], step_node_id, type="output_of")
            memory_result = MemoryManager(storage).apply_patch(
                {
                    "create_nodes": [
                        {
                            "type": "memory_item",
                            "label": f"transition step {step_index}",
                            "body": f"a={action}, o={observation}, r={float(reward)}, d={done}",
                            "score": float(reward),
                            "active": True,
                        }
                    ],
                    "create_edges": [],
                    "deprecate_nodes": [],
                },
                source_action_node_id=step_node_id,
            )
            add_output(storage, functions["store"], type="stored_transition", label=f"stored step {step_index}", body=memory_result, step=step_index)
            trace_lines.append("\n$store_transition")
            trace_lines.append(short_json({"step_node_id": step_node_id, **memory_result}))

            if float(reward) > 0:
                wins += 1

            active_text = MemoryManager(storage).active_memory_text()
            energy = EnergyManager().update(
                energy,
                action_kind="env_action",
                env_reward=float(reward),
                active_memory_text=active_text,
            )
            add_output(
                storage,
                functions["energy"],
                type="energy",
                label=str(energy.energy),
                body={"energy": energy.energy, "memory_size": energy.memory_size, "step": energy.step},
                step=step_index,
            )
            trace_lines.append("\n$update_energy")
            trace_lines.append(short_json({"energy": energy.energy, "memory_size": energy.memory_size, "wins": wins}))
            trace_lines.append(f"\nSUMMARY action={action} reward={reward} done={done} wins={wins}/{args.target_wins}")

            if done and wins < args.target_wins:
                observation, _reset_info = reset_env(env)
                current_return = env_event(started_at=started_at, action=None, observation=observation, reward=None, done=False)

            storage.save(graph_path)
            write_json(string_seq_path, string_seq)
            trace_path.write_text("\n".join(trace_lines), encoding="utf-8")
            print(
                f"run_dir={run_dir} step={step_index} action={action} reward={reward} "
                f"done={done} energy={energy.energy} wins={wins}/{args.target_wins} "
                f"analyst_sec={analyst_elapsed:.1f} action_sec={action_elapsed:.1f}",
                flush=True,
            )
    finally:
        env.close()
        storage.save(graph_path)
        write_json(string_seq_path, string_seq)
        trace_path.write_text("\n".join(trace_lines), encoding="utf-8")

    print(f"Saved graph: {graph_path}")
    print(f"Saved trace: {trace_path}")
    print(f"Saved string sequence: {string_seq_path}")


if __name__ == "__main__":
    main()
