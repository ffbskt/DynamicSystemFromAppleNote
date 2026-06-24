from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym

from step import reset_env


BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
TEMPLATE_PROMPT_PATH = BASE_DIR / "instruct_prompt_1.json"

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
            "You are controlling FrozenLake. At every step, study the full string_seq "
            "memory and the current env_return. Think how to move better and get reward "
            "faster. Infer useful state/action patterns yourself. You may improve this "
            "instruction prompt when the memory shows a better rule."
        ),
        "response_contract": {
            "format": "json",
            "required": {
                "action": "integer action from action_space",
            },
            "optional": {
                "thoughts": "short reasoning about how to get reward faster",
                "instruction": "edited replacement for the instruction text",
            },
            "example": {
                "thoughts": "State 0 needs progress toward lower/right states.",
                "action": 1,
                "instruction": "Prefer actions that move toward states that previously led to reward.",
            },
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
        "keep_alive": keep_alive,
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

    return {
        "action": action_int,
        "thoughts": thoughts,
        "instruction": instruction.strip() if isinstance(instruction, str) and instruction.strip() else None,
        "parsed": parsed,
        "content": content,
    }


def compose_messages(
    *,
    instruction_prompt: dict[str, Any],
    string_seq: list[dict[str, Any]],
    env_return: dict[str, Any],
) -> list[dict[str, str]]:
    payload = {
        "instruction_prompt": instruction_prompt,
        "string_seq": string_seq,
        "env_return": env_return,
    }
    return [
        {
            "role": "system",
            "content": (
                "You are the only policy. Use only the JSON memory and env_return. "
                "Return one JSON object with an action, and optionally an improved instruction."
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
        "obs": json_safe(observation),
        "reward": reward,
        "done": done,
    }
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
        string_seq: list[dict[str, Any]],
    ) -> bool:
        snapshot = {
            "instruction_prompt": instruction_prompt,
            "string_seq": string_seq,
        }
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
    store.save_checkpoint_if_changed(instruction_prompt=instruction_prompt, string_seq=string_seq)

    try:
        while wins < args.target_wins and len(string_seq) < args.max_env_steps:
            messages = compose_messages(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
                env_return=current_return,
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
            if llm_result["instruction"]:
                instruction_prompt["instruction"] = llm_result["instruction"]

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
            if llm_result["instruction"]:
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
            saved = store.save_checkpoint_if_changed(
                instruction_prompt=instruction_prompt,
                string_seq=string_seq,
            )
            print(
                f"run_dir={run_dir} wins={wins}/{args.target_wins} "
                f"reward={reward} done={done} action={action} checkpoint={saved}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
