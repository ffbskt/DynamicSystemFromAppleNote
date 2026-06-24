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
STRING_SEQ_PROMPT_EVENTS = 40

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
        "schema_version": 6,
        "objective": "Control the environment and get reward as fast as possible.",
        "action_space": ACTION_SPACE,
        "instruction": (
            "You are controlling FrozenLake. Analyze the recent sequence before choosing. "
            "The sequence to analyze is ONLY string_seq_compact; never copy synthetic "
            "examples into action_sequence, observation_sequence, or combined_sequence. "
            "First extract the action sequence, observation sequence, and combined "
            "action:observation sequence. Then find repeated action cycles, observation "
            "cycles, and combined cycles. Compare exploration vs exploitation. Then build "
            "a compact action_decision_table for every action 0,1,2,3 before choosing. If no "
            "positive reward was found, prefer exploration: find a new observation, avoid "
            "zero-reward cycles, and avoid actions that recently ended done=true with "
            "reward 0. If the same action kept the same observation for the last 2 events, "
            "that action must be rejected. You may write natural analysis like a tutorial. "
            "At the very end write exactly one machine-readable line: FINAL_ACTION: N, "
            "where N is 0, 1, 2, or 3."
        ),
        "response_contract": {
            "format": "json",
            "required": {
                "analysis": "object with sequences, cycles, exploration_vs_exploitation, next_goal, rejected_actions",
                "action_decision_table": "compact array with one row for each action 0,1,2,3",
                "final_action": "write FINAL_ACTION: N at the end",
            },
            "optional": {
                "temporary_memory": "optional compact memory/rules",
            },
            "example": {
                "analysis": {
                    "action_sequence": "2 0 2 0",
                    "observation_sequence": "1 0 1 0",
                    "combined_sequence": "2:1 0:0 2:1 0:0",
                    "cycles": {
                        "action_cycles": [
                            {
                                "pattern": "2 0",
                                "repeat_count": 2,
                                "reward_zero": True,
                                "leads_done_zero": False
                            }
                        ],
                        "observation_cycles": [
                            {
                                "pattern": "1 0",
                                "repeat_count": 2,
                                "reward_zero": True,
                                "leads_done_zero": False
                            }
                        ],
                        "combined_cycles": [
                            {
                                "pattern": "2:1 0:0",
                                "repeat_count": 2,
                                "reward_zero": True,
                                "leads_done_zero": False
                            }
                        ]
                    },
                    "exploration_vs_exploitation": "No positive reward found, so exploration is better than repeating this zero-reward cycle.",
                    "next_goal": "Escape the 2 0 cycle and find a new observation.",
                    "rejected_actions": [
                        {
                            "action": 2,
                            "reason": "Would continue the visible zero-reward cycle."
                        }
                    ]
                },
                "action_decision_table": [
                    {
                        "action": 0,
                        "tried": True,
                        "predicted": "continues zero-reward cycle",
                        "risk": "cycle",
                        "value": "low",
                        "decision": "reject"
                    },
                    {
                        "action": 1,
                        "tried": False,
                        "predicted": "unknown, may find a new observation",
                        "risk": "unknown",
                        "value": "high",
                        "decision": "choose"
                    },
                    {
                        "action": 2,
                        "tried": True,
                        "predicted": "continues zero-reward cycle",
                        "risk": "cycle",
                        "value": "low",
                        "decision": "reject"
                    },
                    {
                        "action": 3,
                        "tried": False,
                        "predicted": "unknown alternative",
                        "risk": "unknown",
                        "value": "medium",
                        "decision": "candidate"
                    }
                ],
                "FINAL_ACTION": 1,
                "temporary_memory": {
                    "avoid_cycles": [
                        "Avoid action pattern 2 0 when observations alternate 1 0 with reward 0."
                    ],
                    "terminal_zero_paths": [],
                    "next_exploration_goal": "Find new observation from current obs."
                },
            },
        },
        "Temporary_instructions": {
            "experiment_lesson": "Analyze sequence first, then compare all four actions before choosing.",
            "policy_rules": [
                "Extract action, observation, and action:observation sequences before acting.",
                "If no positive reward exists, prefer exploration over exploitation.",
                "Avoid repeating visible zero-reward cycles.",
                "Avoid repeating actions that recently led to done=true with reward 0 in similar context.",
                "Build an action_decision_table for actions 0,1,2,3.",
                "The final FINAL_ACTION must be the action whose table row says choose.",
                "Reject an action if the last 3 events show it keeping the same observation with reward 0.",
                "Choose a next goal: new observation, escape cycle, avoid terminal path, or test an untried action."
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
) -> tuple[dict[str, Any], float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0,
            "num_predict": 560,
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


def compose_messages(
    *,
    instruction_prompt: dict[str, Any],
    string_seq: list[dict[str, Any]],
    env_return: dict[str, Any],
    string_seq_prompt_lines: int,
) -> list[dict[str, str]]:
    payload = {
        "objective": instruction_prompt.get("objective"),
        "instruction": instruction_prompt.get("instruction"),
        "temporary_memory": instruction_prompt.get("Temporary_instructions", {}),
        "action_space": ACTION_SPACE,
        "cycle_lesson": cycle_lesson(),
        "synthetic_decision_examples": synthetic_decision_examples(),
        "string_seq_compact": compact_events(string_seq, max_events=string_seq_prompt_lines),
        "current_env_return": env_return,
        "answer_format": [
            "1. Full action sequence.",
            "2. Full observation sequence.",
            "3. Full action:observation sequence.",
            "4. Cycles: action cycles, observation cycles, combined cycles.",
            "5. Exploration vs exploitation evaluation.",
            "6. Action decision table for actions 0,1,2,3 with risk/value/decision.",
            "7. Next goal.",
            "8. Final line exactly: FINAL_ACTION: N",
            "Use only string_seq_compact for sequences. If string_seq_compact is empty, write EMPTY.",
        ],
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
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or make_run_dir()

    instruction_prompt = read_json(TEMPLATE_PROMPT_PATH, default_instruction_prompt())
    instruction_prompt.setdefault("schema_version", 2)
    instruction_prompt.setdefault("objective", "Control the environment and get reward as fast as possible.")
    instruction_prompt.setdefault("action_space", ACTION_SPACE)
    instruction_prompt.setdefault("instruction", default_instruction_prompt()["instruction"])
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
            messages = compose_messages(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
                env_return=current_return,
                string_seq_prompt_lines=args.string_seq_prompt_lines,
            )
            try:
                body, _elapsed = call_ollama(
                    url=args.url,
                    model=args.model,
                    messages=messages,
                    keep_alive=args.keep_alive,
                    timeout=args.timeout,
                )
            except urllib.error.URLError as exc:
                raise SystemExit(
                    f"Could not reach Ollama at {args.url}. Start Ollama and make sure "
                    f"model {args.model!r} is available."
                ) from exc

            content = (body.get("message", {}).get("content") or "").strip()
            llm_result = parse_llm_response(content, env.action_space.n)
            action = llm_result["action"]
            instruction_changed = False
            if llm_result["instruction"]:
                instruction_prompt["instruction"] = llm_result["instruction"]
                instruction_changed = True
            if llm_result["Temporary_instructions"] is not None:
                instruction_prompt["Temporary_instructions"] = merge_temporary_instructions(
                    instruction_prompt.get("Temporary_instructions", {}),
                    llm_result["Temporary_instructions"],
                    mode=llm_result["temporary_update_mode"],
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
            if llm_result["thoughts"]:
                current_return["thoughts"] = llm_result["thoughts"]
            if llm_result["analysis"]:
                current_return["analysis"] = llm_result["analysis"]
            if llm_result["action_decision_table"]:
                current_return["action_decision_table"] = llm_result["action_decision_table"]
            if llm_result["cycle_warnings"]:
                current_return["cycle_warnings"] = llm_result["cycle_warnings"]
            if llm_result["analysis_text"]:
                current_return["analysis_text"] = llm_result["analysis_text"]
            if not llm_result["parse_ok"]:
                current_return["parse_warning"] = "json_not_parseable_used_final_action_line"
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
                f"reward={reward} done={done} action={action} checkpoint={saved}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
