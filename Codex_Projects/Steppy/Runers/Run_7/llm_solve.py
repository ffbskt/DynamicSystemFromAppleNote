from __future__ import annotations

import argparse
import hashlib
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

from step import reset_env


BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
TEMPLATE_PROMPT_PATH = BASE_DIR / "instruct_prompt_1.json"
STRING_SEQ_PROMPT_LINES = 40
STRING_SEQ_PROMPT_EVENTS = 120

DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_ENV_ID = "FrozenLake-v1"

ACTION_SPACE = {
    "0": "LEFT",
    "1": "DOWN",
    "2": "RIGHT",
    "3": "UP",
}

ACTION_NAME_TO_INT = {
    "LEFT": 0,
    "DOWN": 1,
    "RIGHT": 2,
    "UP": 3,
}


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(data), indent=2), encoding="utf-8")


def stable_json(data: Any) -> str:
    return json.dumps(json_safe(data), sort_keys=True, separators=(",", ":"))


def now_sec(started_at: float) -> float:
    return round(time.perf_counter() - started_at, 6)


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
                "Only the action model action is sent to env.step."
            ],
        },
    }


def make_run_dir(base_dir: Path = RUNS_DIR) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / stamp
    suffix = 1
    while run_dir.exists():
        run_dir = base_dir / f"{stamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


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
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
        },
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


def parse_llm_response(content: str, action_count: int) -> dict[str, Any]:
    think_block, cleaned = strip_think_blocks(content)
    parsed = parse_json_object(cleaned)

    action = parsed.get("action")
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
    if action is None and isinstance(parsed.get("actions"), list) and parsed["actions"]:
        action = parsed["actions"][0]
    if action is None:
        numbers = re.findall(r"-?\d+", cleaned)
        action = numbers[0] if numbers else 0

    action_int = normalize_action(action)
    if action_int is None:
        action_int = 0
    if not 0 <= action_int < action_count:
        action_int = 0

    thoughts = parsed.get("thoughts")
    if think_block and thoughts:
        thoughts = f"{think_block}\n\n{thoughts}"
    elif think_block:
        thoughts = think_block

    instruction = parsed.get("instruction")
    if instruction is not None and not isinstance(instruction, str):
        instruction = json.dumps(json_safe(instruction))

    temporary_instructions = parsed.get("Temporary_instructions")
    if temporary_instructions is None:
        temporary_instructions = parsed.get("temporary_instructions")
    if temporary_instructions is None:
        temporary_instructions = parsed.get("temporary_memory")
    temporary_update_mode = str(parsed.get("temporary_update_mode", "append")).lower()
    if temporary_update_mode not in {"append", "rewrite"}:
        temporary_update_mode = "append"

    return {
        "action": action_int,
        "analysis": parsed.get("analysis"),
        "action_decision_table": parsed.get("action_decision_table") or parsed.get("action_table"),
        "cycle_warnings": parsed.get("cycle_warnings"),
        "justification": parsed.get("justification"),
        "thoughts": thoughts,
        "instruction": instruction.strip() if isinstance(instruction, str) and instruction.strip() else None,
        "Temporary_instructions": temporary_instructions,
        "temporary_update_mode": temporary_update_mode,
        "parsed": parsed,
        "parse_ok": bool(parsed),
        "analysis_text": None if parsed else cleaned[:4000],
        "content": content,
    }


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
        top_level_action = re.findall(r'^\s*"action"\s*:\s*([0-3])\s*,?\s*$', cleaned, flags=re.I | re.M)
        if top_level_action:
            action = top_level_action[-1]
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


def limited_json_lines(data: Any, max_lines: int = STRING_SEQ_PROMPT_LINES) -> dict[str, Any]:
    text = json.dumps(json_safe(data), indent=2)
    lines = text.splitlines()
    total_lines = len(lines)
    selected = lines[-max_lines:]
    first_line = max(1, total_lines - len(selected) + 1)
    return {
        "line_window": f"{first_line}-{total_lines}",
        "total_lines": total_lines,
        "truncated": total_lines > len(selected),
        "text": "\n".join(selected),
    }


def compact_events(events: list[dict[str, Any]], max_events: int) -> list[dict[str, Any]]:
    start_index = max(0, len(events) - max_events)
    compact = []
    for index, event in enumerate(events[start_index:], start=start_index):
        compact.append(
            {
                "i": index,
                "a": event.get("action"),
                "o": event.get("obs"),
                "r": event.get("reward"),
                "d": event.get("done"),
            }
        )
    return compact


def cycle_lesson() -> dict[str, Any]:
    return {
        "definition": "A cycle is a repeated action, observation, or combined action:observation pattern.",
        "synthetic_example_text": "If actions are '2 0 2 0' and observations are '1 0 1 0', then action cycle '2 0', observation cycle '1 0', and combined cycle '2:1 0:0' repeat. This is only an example, not the current log.",
        "runner_rule": "If no reward has been found, exploration is better than repeating zero-reward cycles.",
    }


def synthetic_decision_examples() -> list[dict[str, Any]]:
    return [
        {
            "name": "zero_reward_cycle_lesson",
            "lesson": "Synthetic example only: when actions '2 0 2 0' repeat with reward 0, reject actions that continue that pattern and try another action.",
        },
        {
            "name": "terminal_zero_lesson",
            "lesson": "Synthetic example only: when action 1 leads to done=true and reward 0, mark action 1 high risk in a similar context.",
        },
        {
            "name": "exploration_vs_exploitation",
            "lesson": "If reward is always 0, exploitation has no value yet. Choose the least tried safe action to seek a new observation.",
        },
    ]


def merge_temporary_instructions(
    current: Any,
    update: Any,
    *,
    mode: str,
) -> Any:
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
                if isinstance(value, list):
                    merged[key].extend(value)
                else:
                    merged[key].append(value)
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


def shared_payload(
    *,
    instruction_prompt: dict[str, Any],
    string_seq: list[dict[str, Any]],
    env_return: dict[str, Any],
    string_seq_prompt_lines: int,
) -> dict[str, Any]:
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


def compose_analyst_messages(
    *,
    instruction_prompt: dict[str, Any],
    string_seq: list[dict[str, Any]],
    env_return: dict[str, Any],
    string_seq_prompt_lines: int,
) -> list[dict[str, str]]:
    payload = shared_payload(
        instruction_prompt=instruction_prompt,
        string_seq=string_seq,
        env_return=env_return,
        string_seq_prompt_lines=string_seq_prompt_lines,
    )
    payload["instruction"] = instruction_prompt.get("analyst_instruction")
    payload["answer_format"] = [
        "Natural analysis is allowed.",
        "Use only string_seq_window for sequences. If string_seq_window is empty, write EMPTY.",
        "Extract action_sequence, observation_sequence, and combined action:observation sequence.",
        "Criticize previous behavior for cycles, terminal-zero paths, and exploration quality.",
        "Suggest good next observations/states and actions to avoid.",
        "End with ANALYST_JSON: {bad_cycles,bad_actions,promising_goals,exploration_plan,avoid_plan}",
    ]
    return [
        {"role": "user", "content": json.dumps(json_safe(payload), indent=2)},
    ]


def compose_action_messages(
    *,
    instruction_prompt: dict[str, Any],
    string_seq: list[dict[str, Any]],
    env_return: dict[str, Any],
    string_seq_prompt_lines: int,
    analyst_output: str,
) -> list[dict[str, str]]:
    payload = shared_payload(
        instruction_prompt=instruction_prompt,
        string_seq=string_seq,
        env_return=env_return,
        string_seq_prompt_lines=string_seq_prompt_lines,
    )
    payload["instruction"] = instruction_prompt.get("action_instruction")
    payload["analyst_output"] = analyst_output
    payload["return_json_only"] = {
        "critic": {
            "analyst_logic_ok": "true/false",
            "missing_points": [],
            "corrected_plan": "short plan",
        },
        "action_table": [
            {
                "action": 0,
                "evidence_from_string_seq": "short evidence",
                "analyst_opinion": "short analyst view",
                "risk": "cycle/terminal_zero/stuck/unknown/promising",
                "exploration_value": "low/medium/high",
                "decision": "reject/candidate/choose",
            },
            {
                "action": 1,
                "evidence_from_string_seq": "short evidence",
                "analyst_opinion": "short analyst view",
                "risk": "cycle/terminal_zero/stuck/unknown/promising",
                "exploration_value": "low/medium/high",
                "decision": "reject/candidate/choose",
            },
            {
                "action": 2,
                "evidence_from_string_seq": "short evidence",
                "analyst_opinion": "short analyst view",
                "risk": "cycle/terminal_zero/stuck/unknown/promising",
                "exploration_value": "low/medium/high",
                "decision": "reject/candidate/choose",
            },
            {
                "action": 3,
                "evidence_from_string_seq": "short evidence",
                "analyst_opinion": "short analyst view",
                "risk": "cycle/terminal_zero/stuck/unknown/promising",
                "exploration_value": "low/medium/high",
                "decision": "reject/candidate/choose",
            },
        ],
        "action": "integer 0,1,2,3",
        "why_action": "short reason",
        "temporary_memory": "optional compact object update",
    }
    return [
        {"role": "user", "content": json.dumps(json_safe(payload), indent=2)},
    ]


def env_event(
    *,
    started_at: float,
    action: int | None,
    observation: Any,
    reward: float | None,
    done: bool,
) -> dict[str, Any]:
    event = {
        "time_sec": now_sec(started_at),
        "action": action,
    }
    event["obs"] = json_safe(observation)
    event["reward"] = reward
    event["done"] = done
    return event


class RunStore:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.string_seq_path = run_dir / "string_seq.json"
        self.prompt_path = run_dir / "instruct_prompt_1.json"
        self.checkpoint_dir = run_dir / "checkpoints"
        self._last_checkpoint_hash: str | None = None
        self._checkpoint_index = 0

    def save_latest(self, *, instruction_prompt: dict[str, Any], string_seq: list[dict[str, Any]]) -> None:
        write_json(self.prompt_path, instruction_prompt)
        write_json(self.string_seq_path, string_seq)

    def save_checkpoint_if_changed(
        self,
        *,
        instruction_prompt: dict[str, Any],
    ) -> bool:
        snapshot = {"instruction_prompt": instruction_prompt}
        digest = hashlib.sha256(stable_json(snapshot).encode("utf-8")).hexdigest()
        if digest == self._last_checkpoint_hash:
            return False

        self._last_checkpoint_hash = digest
        self._checkpoint_index += 1
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.checkpoint_dir / f"checkpoint_{self._checkpoint_index:06d}.json", snapshot)
        return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM-only Gym env loop with run-local memory files.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--keep-alive", default="30s")
    parser.add_argument("--max-env-steps", type=int, default=250)
    parser.add_argument("--target-wins", type=int, default=20)
    parser.add_argument("--slippery", action="store_true", help="Use slippery FrozenLake dynamics.")
    parser.add_argument("--run-dir", type=Path, help="Optional existing/new run directory.")
    parser.add_argument("--string-seq-prompt-lines", type=int, default=STRING_SEQ_PROMPT_EVENTS)
    parser.add_argument("--analyst-temperature", type=float, default=0.4)
    parser.add_argument("--action-temperature", type=float, default=0.0)
    parser.add_argument("--analyst-seed", type=int, default=7101)
    parser.add_argument("--action-seed", type=int, default=9107)
    parser.add_argument("--analyst-num-predict", type=int, default=700)
    parser.add_argument("--action-num-predict", type=int, default=420)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or make_run_dir()

    instruction_prompt = read_json(TEMPLATE_PROMPT_PATH, default_instruction_prompt())
    instruction_prompt.setdefault("schema_version", 2)
    instruction_prompt.setdefault("objective", "Control the environment and get reward as fast as possible.")
    instruction_prompt.setdefault("action_space", ACTION_SPACE)
    instruction_prompt.setdefault("analyst_instruction", default_instruction_prompt()["analyst_instruction"])
    instruction_prompt.setdefault("action_instruction", default_instruction_prompt()["action_instruction"])
    instruction_prompt.setdefault("response_contract", default_instruction_prompt()["response_contract"])
    instruction_prompt.setdefault("Temporary_instructions", default_instruction_prompt()["Temporary_instructions"])

    env_kwargs = {}
    if args.env_id == "FrozenLake-v1":
        env_kwargs["is_slippery"] = args.slippery
    env = gym.make(args.env_id, **env_kwargs)

    store = RunStore(run_dir)
    string_seq: list[dict[str, Any]] = []
    started_at = time.perf_counter()
    wins = 0

    observation, _reset_info = reset_env(env)
    current_return = env_event(
        started_at=started_at,
        action=None,
        observation=observation,
        reward=None,
        done=False,
    )
    store.save_latest(instruction_prompt=instruction_prompt, string_seq=string_seq)

    try:
        while wins < args.target_wins and len(string_seq) < args.max_env_steps:
            analyst_messages = compose_analyst_messages(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
                env_return=current_return,
                string_seq_prompt_lines=args.string_seq_prompt_lines,
            )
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
                raise SystemExit(
                    f"Could not reach Ollama at {args.url}. Start Ollama and make sure "
                    f"model {args.model!r} is available."
                ) from exc

            analyst_content = (analyst_body.get("message", {}).get("content") or "").strip()
            action_messages = compose_action_messages(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
                env_return=current_return,
                string_seq_prompt_lines=args.string_seq_prompt_lines,
                analyst_output=analyst_content,
            )
            try:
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
            except urllib.error.URLError as exc:
                raise SystemExit(
                    f"Could not reach Ollama at {args.url}. Start Ollama and make sure "
                    f"model {args.model!r} is available."
                ) from exc

            action_content = (action_body.get("message", {}).get("content") or "").strip()
            action_result = parse_action_response(action_content, env.action_space.n)
            action = action_result["action"]
            instruction_changed = False
            if action_result["temporary_memory"] is not None:
                instruction_prompt["Temporary_instructions"] = merge_temporary_instructions(
                    instruction_prompt.get("Temporary_instructions", {}),
                    action_result["temporary_memory"],
                    mode=action_result["temporary_update_mode"],
                )
                instruction_changed = True

            step_result = env.step(action)
            if len(step_result) == 5:
                observation, reward, terminated, truncated, _info = step_result
                done = bool(terminated or truncated)
            else:
                observation, reward, done, _info = step_result
                done = bool(done)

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
            if instruction_changed:
                current_return["instruction_changed"] = True
            string_seq.append(current_return)

            if float(reward) > 0:
                wins += 1

            if done:
                observation, _reset_info = reset_env(env)
                current_return = env_event(
                    started_at=started_at,
                    action=None,
                    observation=observation,
                    reward=None,
                    done=False,
                )

            store.save_latest(instruction_prompt=instruction_prompt, string_seq=string_seq)
            saved = (
                store.save_checkpoint_if_changed(instruction_prompt=instruction_prompt)
                if instruction_changed
                else False
            )
            print(
                f"run_dir={run_dir} wins={wins}/{args.target_wins} "
                f"reward={reward} done={done} action={action} checkpoint={saved} "
                f"analyst_sec={analyst_elapsed:.1f} action_sec={action_elapsed:.1f}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
