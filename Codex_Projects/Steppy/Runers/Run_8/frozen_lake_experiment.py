from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym

from frozen_lake_ollama_run import (
    ACTION_SPACE,
    DEFAULT_ENV_ID,
    DEFAULT_MODEL,
    DEFAULT_URL,
    STRING_SEQ_PROMPT_EVENTS,
    call_ollama,
    compose_action_messages,
    compose_analyst_messages,
    default_instruction_prompt,
    env_event,
    json_safe,
    make_run_dir,
    merge_temporary_instructions,
    parse_action_response,
    reset_env,
    write_json,
)
from steppy_graph_agent.energy_manager import EnergyManager, EnergyState
from steppy_graph_agent.graph_storage import GraphStorage
from steppy_graph_agent.memory_manager import MemoryManager


def detect_same_loop(game_events: list[dict[str, Any]], repeat_limit: int) -> bool:
    if len(game_events) < repeat_limit:
        return False
    tail = game_events[-repeat_limit:]
    pairs = {(event.get("action"), event.get("obs"), event.get("reward"), event.get("done")) for event in tail}
    return len(pairs) == 1


def memory_suggestion_from_action_result(action_result: dict[str, Any]) -> Any:
    return action_result.get("temporary_memory") or action_result.get("why_action") or action_result.get("critic")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="10-game FrozenLake Ollama experiment with loop detection.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--max-steps-per-game", type=int, default=20)
    parser.add_argument("--loop-repeat-limit", type=int, default=3)
    parser.add_argument("--slippery", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--keep-alive", default="30s")
    parser.add_argument("--string-seq-prompt-lines", type=int, default=STRING_SEQ_PROMPT_EVENTS)
    parser.add_argument("--analyst-temperature", type=float, default=0.4)
    parser.add_argument("--action-temperature", type=float, default=0.0)
    parser.add_argument("--analyst-seed", type=int, default=7101)
    parser.add_argument("--action-seed", type=int, default=9107)
    parser.add_argument("--analyst-num-predict", type=int, default=360)
    parser.add_argument("--action-num-predict", type=int, default=260)
    parser.add_argument("--run-dir", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or make_run_dir()
    graph_path = run_dir / "experiment_memory_graph.json"
    results_path = run_dir / "experiment_results.json"
    report_path = run_dir / "experiment_report.md"
    trace_path = run_dir / "experiment_trace.txt"

    env_kwargs = {}
    if args.env_id == "FrozenLake-v1":
        env_kwargs["is_slippery"] = args.slippery
    env = gym.make(args.env_id, **env_kwargs)

    storage = GraphStorage()
    storage.add_node(type="start", label="$S")
    energy = EnergyState(energy=100)
    instruction_prompt = default_instruction_prompt()
    string_seq: list[dict[str, Any]] = []
    games: list[dict[str, Any]] = []
    trace: list[str] = []
    started_at = time.perf_counter()

    try:
        for game_index in range(args.games):
            observation, _ = reset_env(env)
            current_return = env_event(started_at=started_at, action=None, observation=observation, reward=None, done=False)
            game_events: list[dict[str, Any]] = []
            stop_reason = "max_steps"
            trace.append(f"\n# GAME {game_index + 1}")

            for local_step in range(args.max_steps_per_game):
                context_id = storage.add_node(
                    type="context",
                    label=f"game {game_index + 1} step {local_step} context",
                    game=game_index + 1,
                    local_step=local_step,
                    energy=energy.energy,
                    memory_size=energy.memory_size,
                    body={
                        "action_space": ACTION_SPACE,
                        "current_env_return": current_return,
                        "last_3_steps": string_seq[-3:],
                        "active_memory": MemoryManager(storage).active_memory_text(),
                    },
                )

                analyst_messages = compose_analyst_messages(
                    instruction_prompt=instruction_prompt,
                    string_seq=string_seq,
                    env_return=current_return,
                    string_seq_prompt_lines=args.string_seq_prompt_lines,
                )
                analyst_prompt_id = storage.add_node(type="prompt", label="analyst prompt", game=game_index + 1, local_step=local_step, body=analyst_messages)
                storage.add_edge(context_id, analyst_prompt_id, type="input_to")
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
                analyst_content = (analyst_body.get("message", {}).get("content") or "").strip()
                analyst_id = storage.add_node(
                    type="llm_output",
                    label="analyst output",
                    game=game_index + 1,
                    local_step=local_step,
                    elapsed_sec=round(analyst_elapsed, 3),
                    body=analyst_content,
                )
                storage.add_edge(analyst_prompt_id, analyst_id, type="output_of")

                action_messages = compose_action_messages(
                    instruction_prompt=instruction_prompt,
                    string_seq=string_seq,
                    env_return=current_return,
                    string_seq_prompt_lines=args.string_seq_prompt_lines,
                    analyst_output=analyst_content,
                )
                action_prompt_id = storage.add_node(type="prompt", label="action prompt", game=game_index + 1, local_step=local_step, body=action_messages)
                storage.add_edge(analyst_id, action_prompt_id, type="input_to")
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
                action_result = parse_action_response(action_content, env.action_space.n)
                action = action_result["action"]
                action_id = storage.add_node(
                    type="agent_action",
                    label=f"action={action}",
                    game=game_index + 1,
                    local_step=local_step,
                    elapsed_sec=round(action_elapsed, 3),
                    body={"raw_output": action_content, "parsed": action_result},
                )
                storage.add_edge(action_prompt_id, action_id, type="output_of")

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

                event = env_event(started_at=started_at, action=action, observation=observation, reward=float(reward), done=done)
                event.update(
                    {
                        "game": game_index + 1,
                        "local_step": local_step,
                        "analyst_elapsed_sec": round(analyst_elapsed, 3),
                        "action_elapsed_sec": round(action_elapsed, 3),
                        "why_action": action_result.get("why_action"),
                        "critic": action_result.get("critic"),
                        "temporary_memory": action_result.get("temporary_memory"),
                        "parse_ok": action_result.get("parse_ok"),
                    }
                )
                string_seq.append(event)
                game_events.append(event)

                env_id = storage.add_node(type="env_observation", label=f"obs={observation}", game=game_index + 1, local_step=local_step, body=json_safe(event))
                storage.add_edge(action_id, env_id, type="caused")
                step_node_id = storage.add_node(
                    type="step",
                    label=f"game {game_index + 1} step {local_step}",
                    game=game_index + 1,
                    local_step=local_step,
                    action=action,
                    observation=json_safe(observation),
                    reward=float(reward),
                    done=done,
                )
                storage.add_edge(env_id, step_node_id, type="stored_as")
                MemoryManager(storage).apply_patch(
                    {
                        "create_nodes": [
                            {
                                "type": "memory_item",
                                "label": f"g{game_index + 1}s{local_step}",
                                "body": f"game={game_index + 1}, step={local_step}, a={action}, o={observation}, r={float(reward)}, d={done}",
                                "score": float(reward),
                                "active": True,
                            }
                        ],
                        "create_edges": [],
                        "deprecate_nodes": [],
                    },
                    source_action_node_id=step_node_id,
                )
                energy = EnergyManager().update(
                    energy,
                    action_kind="env_action",
                    env_reward=float(reward),
                    active_memory_text=MemoryManager(storage).active_memory_text(),
                )
                storage.add_node(type="energy", label=str(energy.energy), game=game_index + 1, local_step=local_step, body={"energy": energy.energy, "memory_size": energy.memory_size})

                trace.append(
                    f"game={game_index + 1} step={local_step} obs={observation} action={action} "
                    f"reward={reward} done={done} energy={energy.energy} analyst_sec={analyst_elapsed:.1f} action_sec={action_elapsed:.1f}"
                )
                print(trace[-1], flush=True)

                current_return = event
                if float(reward) > 0:
                    stop_reason = "win"
                    break
                if done:
                    stop_reason = "done_no_reward"
                    break
                if detect_same_loop(game_events, args.loop_repeat_limit):
                    stop_reason = f"same_loop_{args.loop_repeat_limit}"
                    break

                storage.save(graph_path)
                write_json(results_path, {"games": games, "string_seq": string_seq})
                trace_path.write_text("\n".join(trace), encoding="utf-8")

            actions = [event["action"] for event in game_events]
            observations = [event["obs"] for event in game_events]
            rewards = [event["reward"] for event in game_events]
            game_summary = {
                "game": game_index + 1,
                "steps": len(game_events),
                "total_reward": sum(float(r or 0) for r in rewards),
                "won": any(float(r or 0) > 0 for r in rewards),
                "stop_reason": stop_reason,
                "actions": actions,
                "observations": observations,
                "same_action_count": max((actions.count(a) for a in set(actions)), default=0),
                "unique_observations": len(set(observations)),
                "memory_suggestions": [memory_suggestion_from_action_result(event) for event in game_events if memory_suggestion_from_action_result(event)],
            }
            games.append(game_summary)
            storage.save(graph_path)
            write_json(results_path, {"games": games, "string_seq": string_seq, "final_energy": energy.energy})
            trace_path.write_text("\n".join(trace), encoding="utf-8")

    finally:
        env.close()

    wins = sum(1 for game in games if game["won"])
    loop_stops = sum(1 for game in games if str(game["stop_reason"]).startswith("same_loop"))
    report = [
        "# FrozenLake Ollama Experiment",
        "",
        f"- games requested: {args.games}",
        f"- max steps per game: {args.max_steps_per_game}",
        f"- games completed: {len(games)}",
        f"- wins: {wins}",
        f"- loop stops: {loop_stops}",
        f"- final energy: {energy.energy}",
        "",
        "| game | steps | reward | won | stop | actions | observations | unique obs |",
        "|---:|---:|---:|:---:|---|---|---|---:|",
    ]
    for game in games:
        report.append(
            f"| {game['game']} | {game['steps']} | {game['total_reward']} | {game['won']} | "
            f"{game['stop_reason']} | {game['actions']} | {game['observations']} | {game['unique_observations']} |"
        )
    report.extend(
        [
            "",
            "## Diagnosis",
            "",
            "A run is considered stuck when the same `(action, observation, reward, done)` repeats for the loop limit.",
            "Memory suggestions are recorded from the action model `temporary_memory`, `why_action`, or `critic` fields.",
        ]
    )
    report_path.write_text("\n".join(report), encoding="utf-8")
    write_json(results_path, {"games": games, "string_seq": string_seq, "final_energy": energy.energy, "wins": wins, "loop_stops": loop_stops})
    storage.save(graph_path)
    trace_path.write_text("\n".join(trace), encoding="utf-8")
    print(f"Saved results: {results_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved graph: {graph_path}")


if __name__ == "__main__":
    main()

