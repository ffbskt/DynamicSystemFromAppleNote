from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym


BASE_DIR = Path(__file__).resolve().parent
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


def make_run_dir() -> Path:
    stamp = datetime.now().strftime("explore4_%Y%m%d_%H%M%S")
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
) -> tuple[str, float, dict[str, Any]]:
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
    content = (body.get("message", {}).get("content") or "").strip()
    return content, time.perf_counter() - started, body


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


def parse_action(text: str, legal_actions: list[int]) -> tuple[int, dict[str, Any]]:
    parsed = parse_json_object(text)
    action = parsed.get("action")
    if action is None:
        numbers = re.findall(r"\b[0-3]\b", text)
        action = numbers[-1] if numbers else 0
    try:
        action_int = int(action)
    except (TypeError, ValueError):
        action_int = 0
    if action_int not in legal_actions:
        action_int = 0
    return action_int, parsed


def compact_attempt(attempt: dict[str, Any]) -> dict[str, Any]:
    evaluator = attempt.get("evaluator") or {}
    return {
        "attempt": attempt["attempt"],
        "actions": attempt["actions"],
        "observations": attempt["observations"],
        "unique_actions": attempt["unique_actions"],
        "unique_observations": attempt["unique_observations"],
        "local_score": attempt["local_score"],
        "ended_early": attempt["ended_early"],
        "evaluator_message": evaluator.get("message"),
    }


def head_prompt(attempt_index: int, memory: list[dict[str, Any]], prompt_notes: dict[str, Any]) -> list[dict[str, str]]:
    payload = {
        "role": "head_agent",
        "task": (
            "We are in FrozenLake-v1 non-slippery. For the next 4 environment steps, "
            "set a local exploration plan. The local goal is to use all 4 actions "
            "0,1,2,3 at least once and get as many different observations as possible. "
            "This is not the reward-winning task yet; it is an exploration/memory test."
        ),
        "attempt": attempt_index,
        "action_space": ACTION_SPACE,
        "memory": memory[-8:],
        "current_prompt_notes": prompt_notes,
        "return_json_only": {
            "subgoal": "short goal for this attempt",
            "four_step_plan": ["action idea for step 0", "step 1", "step 2", "step 3"],
            "avoid": ["known bad loops"],
            "memory_focus": "what memory should be tested or updated",
            "success_prediction": "what observations/actions should change",
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def action_prompt(
    *,
    head_plan: dict[str, Any],
    step_index: int,
    attempt_events: list[dict[str, Any]],
    memory: list[dict[str, Any]],
    prompt_notes: dict[str, Any],
    current_observation: Any,
) -> list[dict[str, str]]:
    used_actions = [event["action"] for event in attempt_events]
    payload = {
        "role": "action_agent",
        "instruction": (
            "Choose one action now. Primary local reward: use actions not yet used in this 4-step attempt. "
            "Secondary local reward: reach a new observation not yet seen in this attempt. "
            "Do not repeat an action if another legal action has not yet been used. Return JSON only."
        ),
        "head_plan": head_plan,
        "step_index": step_index,
        "current_observation": current_observation,
        "attempt_events": attempt_events,
        "used_actions": used_actions,
        "unused_actions": [action for action in [0, 1, 2, 3] if action not in used_actions],
        "memory": memory[-8:],
        "prompt_notes": prompt_notes,
        "return_json_only": {
            "action": "integer 0,1,2,3",
            "reason": "why this action maximizes new action and new observation",
            "expected_new_observation": "yes/no/unknown",
            "memory_used": [],
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def evaluator_prompt(attempt: dict[str, Any]) -> list[dict[str, str]]:
    payload = {
        "role": "evaluation_agent",
        "instruction": (
            "Evaluate the local exploration goal after exactly this attempt. "
            "Reward new actions and new observations. This is local reward only."
        ),
        "attempt": compact_attempt(attempt),
        "events": attempt["events"],
        "scoring_rule": {
            "new_action_points": "1 per unique action, max 4",
            "new_observation_points": "1 per unique observation",
            "penalty": "-1 for repeated same action-observation pair",
        },
        "return_json_only": {
            "local_score": 0,
            "message": "short diagnosis",
            "action_coverage_ok": True,
            "observation_exploration_ok": True,
            "bad_loops": [],
            "best_next_change": "what should change next attempt",
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def memory_prompt(attempt: dict[str, Any], evaluator: dict[str, Any], memory: list[dict[str, Any]]) -> list[dict[str, str]]:
    payload = {
        "role": "memory_agent",
        "instruction": (
            "Transform the attempt trace into compact memory for future attempts. "
            "Make rules that help use all 4 actions and find more different observations. "
            "Do not store verbose raw logs; compress to useful rules."
        ),
        "attempt": compact_attempt(attempt),
        "events": attempt["events"],
        "evaluation": evaluator,
        "previous_memory_tail": memory[-8:],
        "return_json_only": {
            "memory_items": [
                {
                    "type": "rule|avoid|try_next|observation_map",
                    "body": "compact useful memory",
                    "confidence": 0.0,
                    "evidence": ["attempt and step refs"],
                }
            ],
            "delete_or_downrank": ["memory item ids or descriptions that are misleading"],
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def middle_prompt(
    *,
    attempt: dict[str, Any],
    evaluator: dict[str, Any],
    memory_update: dict[str, Any],
    memory: list[dict[str, Any]],
    prompt_notes: dict[str, Any],
) -> list[dict[str, str]]:
    payload = {
        "role": "middle_agent_prompt_editor",
        "instruction": (
            "Analyze whether memory and prompts helped the local goal. "
            "Find what is wrong, then propose edits to the head_agent prompt and action_agent prompt. "
            "Be concrete and short. This answer will be shown to the user."
        ),
        "attempt": compact_attempt(attempt),
        "events": attempt["events"],
        "evaluation": evaluator,
        "new_memory_update": memory_update,
        "memory_tail": memory[-10:],
        "current_prompt_notes": prompt_notes,
        "return_json_only": {
            "what_went_wrong": [],
            "memory_problem": "short diagnosis",
            "head_prompt_edit": "specific edit",
            "action_prompt_edit": "specific edit",
            "next_attempt_rule": "one rule to apply next",
        },
    }
    return [{"role": "user", "content": json.dumps(payload, indent=2)}]


def compute_local_score(events: list[dict[str, Any]]) -> dict[str, Any]:
    actions = [event["action"] for event in events]
    observations = [event["observation"] for event in events]
    unique_actions = len(set(actions))
    unique_observations = len(set(observations))
    pairs = [(event["action"], event["observation"]) for event in events]
    repeated_pairs = len(pairs) - len(set(pairs))
    local_score = unique_actions + unique_observations - repeated_pairs
    return {
        "actions": actions,
        "observations": observations,
        "unique_actions": unique_actions,
        "unique_observations": unique_observations,
        "repeated_pairs": repeated_pairs,
        "local_score": local_score,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple Ollama exploration experiment: all 4 actions, new observations.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--steps-per-attempt", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1205)
    parser.add_argument("--num-predict", type=int, default=360)
    parser.add_argument("--run-dir", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or make_run_dir()
    results_path = run_dir / "results.json"
    report_path = run_dir / "report.md"
    trace_path = run_dir / "trace.txt"

    env = gym.make("FrozenLake-v1", is_slippery=False)
    memory: list[dict[str, Any]] = []
    prompt_notes: dict[str, Any] = {
        "head_agent": "Plan 4 steps to cover all actions and maximize unique observations.",
        "action_agent": "Prefer unused actions first; then prefer actions predicted to produce new observations.",
    }
    attempts: list[dict[str, Any]] = []
    middle_answers: list[dict[str, Any]] = []
    trace: list[str] = []

    try:
        for attempt_index in range(1, args.attempts + 1):
            observation, _ = reset_env(env)
            trace.append(f"\n# ATTEMPT {attempt_index} start_obs={observation}")

            head_content, head_elapsed, _ = call_ollama(
                url=args.url,
                model=args.model,
                messages=head_prompt(attempt_index, memory, prompt_notes),
                timeout=args.timeout,
                temperature=args.temperature,
                seed=args.seed + attempt_index,
                num_predict=args.num_predict,
            )
            head_plan = parse_json_object(head_content)
            trace.append(f"HEAD_AGENT {head_elapsed:.1f}s\n{head_content}")

            events: list[dict[str, Any]] = []
            ended_early = False
            for step_index in range(args.steps_per_attempt):
                action_content, action_elapsed, _ = call_ollama(
                    url=args.url,
                    model=args.model,
                    messages=action_prompt(
                        head_plan=head_plan,
                        step_index=step_index,
                        attempt_events=events,
                        memory=memory,
                        prompt_notes=prompt_notes,
                        current_observation=observation,
                    ),
                    timeout=args.timeout,
                    temperature=0.0,
                    seed=args.seed + 100 + attempt_index * 10 + step_index,
                    num_predict=260,
                )
                action, action_parsed = parse_action(action_content, [0, 1, 2, 3])
                step_result = env.step(action)
                if len(step_result) == 5:
                    observation, reward, terminated, truncated, info = step_result
                    done = bool(terminated or truncated)
                else:
                    observation, reward, done, info = step_result
                    done = bool(done)
                event = {
                    "attempt": attempt_index,
                    "step": step_index,
                    "action": action,
                    "observation": json_safe(observation),
                    "reward": float(reward),
                    "done": done,
                    "action_output": action_content,
                    "action_parsed": action_parsed,
                    "action_elapsed_sec": round(action_elapsed, 3),
                }
                events.append(event)
                trace.append(f"STEP {step_index} action={action} obs={observation} reward={reward} done={done} action_sec={action_elapsed:.1f}")
                if done:
                    ended_early = True
                    break

            metrics = compute_local_score(events)
            attempt = {
                "attempt": attempt_index,
                "head_output": head_content,
                "head_plan": head_plan,
                "head_elapsed_sec": round(head_elapsed, 3),
                "events": events,
                "ended_early": ended_early,
                **metrics,
            }

            evaluator_content, evaluator_elapsed, _ = call_ollama(
                url=args.url,
                model=args.model,
                messages=evaluator_prompt(attempt),
                timeout=args.timeout,
                temperature=0.0,
                seed=args.seed + 500 + attempt_index,
                num_predict=260,
            )
            evaluator = parse_json_object(evaluator_content)
            if not evaluator:
                evaluator = {"local_score": metrics["local_score"], "message": evaluator_content}
            attempt["evaluator"] = evaluator
            attempt["evaluator_output"] = evaluator_content
            attempt["evaluator_elapsed_sec"] = round(evaluator_elapsed, 3)
            trace.append(f"EVALUATOR {evaluator_elapsed:.1f}s\n{evaluator_content}")

            memory_content, memory_elapsed, _ = call_ollama(
                url=args.url,
                model=args.model,
                messages=memory_prompt(attempt, evaluator, memory),
                timeout=args.timeout,
                temperature=args.temperature,
                seed=args.seed + 700 + attempt_index,
                num_predict=320,
            )
            memory_update = parse_json_object(memory_content)
            if memory_update.get("memory_items"):
                for index, item in enumerate(memory_update["memory_items"]):
                    memory.append({"id": f"a{attempt_index}_m{index}", "attempt": attempt_index, **item})
            attempt["memory_agent_output"] = memory_content
            attempt["memory_update"] = memory_update
            attempt["memory_elapsed_sec"] = round(memory_elapsed, 3)
            trace.append(f"MEMORY_AGENT {memory_elapsed:.1f}s\n{memory_content}")

            middle_content, middle_elapsed, _ = call_ollama(
                url=args.url,
                model=args.model,
                messages=middle_prompt(
                    attempt=attempt,
                    evaluator=evaluator,
                    memory_update=memory_update,
                    memory=memory,
                    prompt_notes=prompt_notes,
                ),
                timeout=args.timeout,
                temperature=args.temperature,
                seed=args.seed + 900 + attempt_index,
                num_predict=360,
            )
            middle = parse_json_object(middle_content)
            if middle:
                if middle.get("head_prompt_edit"):
                    prompt_notes["head_agent"] = middle["head_prompt_edit"]
                if middle.get("action_prompt_edit"):
                    prompt_notes["action_agent"] = middle["action_prompt_edit"]
                if middle.get("next_attempt_rule"):
                    prompt_notes["next_attempt_rule"] = middle["next_attempt_rule"]
            middle_answers.append(
                {
                    "attempt": attempt_index,
                    "content": middle_content,
                    "parsed": middle,
                    "elapsed_sec": round(middle_elapsed, 3),
                }
            )
            attempt["middle_agent_output"] = middle_content
            attempt["middle_agent_parsed"] = middle
            attempt["middle_elapsed_sec"] = round(middle_elapsed, 3)
            attempts.append(attempt)
            trace.append(f"MIDDLE_AGENT {middle_elapsed:.1f}s\n{middle_content}")
            print(
                f"attempt={attempt_index} actions={metrics['actions']} obs={metrics['observations']} "
                f"unique_actions={metrics['unique_actions']} unique_obs={metrics['unique_observations']} "
                f"score={metrics['local_score']} ended_early={ended_early}",
                flush=True,
            )
            write_json(results_path, {"attempts": attempts, "memory": memory, "prompt_notes": prompt_notes, "middle_answers": middle_answers})
            trace_path.write_text("\n\n".join(trace), encoding="utf-8")
    finally:
        env.close()

    report = [
        "# Explore 4 Actions Experiment",
        "",
        "| attempt | actions | observations | unique actions | unique obs | local score | ended early |",
        "|---:|---|---|---:|---:|---:|:---:|",
    ]
    for attempt in attempts:
        report.append(
            f"| {attempt['attempt']} | {attempt['actions']} | {attempt['observations']} | "
            f"{attempt['unique_actions']} | {attempt['unique_observations']} | {attempt['local_score']} | {attempt['ended_early']} |"
        )
    report.append("")
    report.append("## Middle Agent Answers")
    for item in middle_answers:
        report.append(f"\n### After Attempt {item['attempt']}\n")
        report.append(item["content"])
    report_path.write_text("\n".join(report), encoding="utf-8")
    write_json(results_path, {"attempts": attempts, "memory": memory, "prompt_notes": prompt_notes, "middle_answers": middle_answers})
    trace_path.write_text("\n\n".join(trace), encoding="utf-8")
    print(f"Saved results: {results_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved trace: {trace_path}")


if __name__ == "__main__":
    main()
