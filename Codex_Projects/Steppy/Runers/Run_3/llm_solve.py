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

DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_ENV_ID = "FrozenLake-v1"

ACTION_SPACE = {
    "0": "LEFT",
    "1": "DOWN",
    "2": "RIGHT",
    "3": "UP",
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
        "schema_version": 2,
        "objective": "Control the environment and get reward as fast as possible.",
        "action_space": ACTION_SPACE,
        "instruction": (
            "You are controlling FrozenLake. Study the compact string_seq window and "
            "current env_return. Return one JSON action quickly. If an action was tried "
            "while the observation was the same and the next observation still stayed the "
            "same with reward 0, do not repeat that action from this observation. Keep "
            "important compact memory in Temporary_instructions because only a small "
            "history window is visible. In every response include a justification object "
            "with current_obs, rejected_actions, and why_action."
        ),
        "response_contract": {
            "format": "json",
            "required": {
                "action": "integer action from action_space",
                "justification": "object with current_obs, rejected_actions, why_action",
            },
            "optional": {
                "thoughts": "short reasoning about how to get reward faster",
                "instruction": "edited replacement for the global instruction text",
                "Temporary_instructions": "object with compact memory/rules to append or rewrite",
                "temporary_update_mode": "append or rewrite; default append",
            },
            "example": {
                "thoughts": "State 0 needs progress toward lower/right states. Avoid actions that do not change obs.",
                "action": 1,
                "justification": {
                    "current_obs": 0,
                    "rejected_actions": [
                        {
                            "action": 0,
                            "reason": "recent memory shows obs stayed 0 and reward stayed 0"
                        }
                    ],
                    "why_action": "Trying DOWN because LEFT was a no-move zero-reward repeat."
                },
                "Temporary_instructions": {
                    "transition_notes": [
                        "If obs stays the same after an action, avoid repeating that action from that obs.",
                        "Track compact rules like (obs, action) -> next_obs/reward/done."
                    ]
                },
            },
        },
        "Temporary_instructions": {
            "experiment_lesson": (
                "Use think:false. Compact prompts worked: 20 history lines were enough "
                "for Gemma to avoid a known bad repeat in the prompt experiment."
            ),
            "policy_rules": [
                "Avoid repeating an action when recent memory shows it left the same observation with reward 0.",
                "Prefer an untried action from the current observation over a known no-move action.",
                "Write compact memory notes here instead of relying on long string_seq."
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
            "temperature": 0.2,
            "num_predict": 220,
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


def parse_llm_response(content: str, action_count: int) -> dict[str, Any]:
    think_block, cleaned = strip_think_blocks(content)
    parsed = parse_json_object(cleaned)

    action = parsed.get("action")
    if action is None and isinstance(parsed.get("actions"), list) and parsed["actions"]:
        action = parsed["actions"][0]
    if action is None:
        numbers = re.findall(r"-?\d+", cleaned)
        action = numbers[0] if numbers else 0

    try:
        action_int = int(action)
    except (TypeError, ValueError):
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
    temporary_update_mode = str(parsed.get("temporary_update_mode", "append")).lower()
    if temporary_update_mode not in {"append", "rewrite"}:
        temporary_update_mode = "append"

    return {
        "action": action_int,
        "justification": parsed.get("justification"),
        "thoughts": thoughts,
        "instruction": instruction.strip() if isinstance(instruction, str) and instruction.strip() else None,
        "Temporary_instructions": temporary_instructions,
        "temporary_update_mode": temporary_update_mode,
        "parsed": parsed,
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
        "instruction_prompt": instruction_prompt,
        "string_seq_window": limited_json_lines(string_seq, max_lines=string_seq_prompt_lines),
        "env_return": env_return,
    }
    return [
        {
            "role": "system",
            "content": (
                "You are the only policy. Use only the JSON memory and env_return. "
                "Return one JSON object with an action, and optionally improved "
                "Temporary_instructions. You see only the provided string_seq_window, "
                "so keep important long-term notes in Temporary_instructions. "
                "No prose outside JSON."
            ),
        },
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
    parser.add_argument("--max-env-steps", type=int, default=5000)
    parser.add_argument("--target-wins", type=int, default=20)
    parser.add_argument("--slippery", action="store_true", help="Use slippery FrozenLake dynamics.")
    parser.add_argument("--run-dir", type=Path, help="Optional existing/new run directory.")
    parser.add_argument("--string-seq-prompt-lines", type=int, default=STRING_SEQ_PROMPT_LINES)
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
                f"reward={reward} done={done} action={action} checkpoint={saved}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
