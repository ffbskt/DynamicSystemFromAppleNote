from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym

from .agents import GraphRandomAgent, NonLlama1Agent, RandomTailAgent, RuleBlockAgent, SimpleOllamaAgent, StepContext
from .json_utils import write_json
from .memory import EnergyState, EventMemory, readable_now
from .ollama_client import DEFAULT_MODEL, DEFAULT_URL, OllamaClient
from .ollama_reason_analize import write_reason_analysis
from .resources import RagResource, current_game_sequence, render_rag_graph_png
from rag.transition_graph import context_by_obs, memory_to_transition_graph


RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"


def reset_env(env: Any) -> tuple[Any, dict[str, Any]]:
    result = env.reset()
    if isinstance(result, tuple):
        return result
    return result, {}


def step_env(env: Any, action: int) -> tuple[Any, float, bool, dict[str, Any]]:
    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        return observation, float(reward), bool(terminated or truncated), info
    observation, reward, done, info = result
    return observation, float(reward), bool(done), info


def make_run_paths(run_dir: Path | None = None) -> dict[str, Path]:
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        run_dir = RUNS_DIR / f"frozenlake_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    base_name = run_dir.name
    return {
        "run_dir": run_dir,
        "memory": run_dir / f"{base_name}_memory.json",
        "actions": run_dir / f"{base_name}_ollama_actions.json",
        "summary": run_dir / f"{base_name}_summary.json",
        "graph": run_dir / f"{base_name}_transition_graph.json",
        "graph_images": run_dir / "rag_graph_images",
        "agent_graphs": run_dir / "agent_graphs",
        "reason_analysis": run_dir / f"{base_name}_ollama_reason_analize.txt",
    }


def load_memory_checkpoint(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    memory_path = path
    if path.is_dir():
        matches = sorted(path.glob("*_memory.json"))
        if not matches:
            raise FileNotFoundError(f"No *_memory.json found in checkpoint directory: {path}")
        memory_path = matches[-1]
    return json.loads(memory_path.read_text(encoding="utf-8"))


def latest_run_folder(runs_dir: Path = RUNS_DIR) -> Path | None:
    if not runs_dir.exists():
        return None
    candidates = [path for path in runs_dir.iterdir() if path.is_dir() and list(path.glob("*_memory.json"))]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (_memory_event_count(path), path.name))


def _memory_event_count(run_folder: Path) -> int:
    matches = sorted(run_folder.glob("*_memory.json"))
    if not matches:
        return 0
    try:
        return len(json.loads(matches[-1].read_text(encoding="utf-8")).get("events", []))
    except (OSError, json.JSONDecodeError, TypeError):
        return 0


def resolve_checkpoint(value: str | Path | None, *, runs_dir: Path = RUNS_DIR) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if value in {"", "false", "False", "0", "none", "None"}:
        return None
    if value in {"true", "True", "1", "last"}:
        return latest_run_folder(runs_dir)
    return Path(value)


def merge_memory_for_graph(checkpoint_memory: dict[str, Any] | None, current_memory: EventMemory, energy: EnergyState) -> dict[str, Any]:
    return RagResource(checkpoint_memory=checkpoint_memory, graph_path=Path("__unused_graph_path.json")).merged_memory(current_memory, energy)


def save_merged_memory(
    *,
    memory_path: Path,
    checkpoint_memory: dict[str, Any] | None,
    current_memory: EventMemory,
    energy: EnergyState,
) -> dict[str, Any]:
    rag = RagResource(checkpoint_memory=checkpoint_memory, graph_path=memory_path.with_name("__unused_graph_path.json"))
    merged = rag.merged_memory(current_memory, energy)
    write_json(memory_path, merged)
    return merged


def update_rag_graph(
    *,
    graph_path: Path,
    checkpoint_memory: dict[str, Any] | None,
    current_memory: EventMemory,
    energy: EnergyState,
    current_obs: Any | None = None,
) -> dict[str, Any]:
    return RagResource(checkpoint_memory=checkpoint_memory, graph_path=graph_path).update_graph(
        current_memory=current_memory,
        energy=energy,
        current_obs=current_obs,
    )


def rag_context_for_prompt(
    *,
    checkpoint_memory: dict[str, Any] | None,
    current_memory: EventMemory,
    energy: EnergyState,
    current_obs: Any,
    game: int,
    graph_image_path: Path | None = None,
) -> dict[str, Any]:
    graph_path = graph_image_path.with_suffix(".json") if graph_image_path is not None else Path("__unused_graph_path.json")
    return RagResource(checkpoint_memory=checkpoint_memory, graph_path=graph_path).prompt_context(
        current_memory=current_memory,
        energy=energy,
        current_obs=current_obs,
        game=game,
        graph_image_path=graph_image_path,
    )


def _small_node(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "obs": node.get("obs"),
        "seen_count": node.get("seen_count", 0),
        "actions_tried": node.get("actions_tried", []),
        "actions_untried": node.get("actions_untried", [0, 1, 2, 3]),
        "terminal_seen": node.get("terminal_seen", False),
    }


def _current_game_sequence(events: list[dict[str, Any]], game: int) -> list[dict[str, Any]]:
    return current_game_sequence(events, game)


def summarize_game_events(
    *,
    game: int,
    events: list[dict[str, Any]],
    steps: int,
    reward: float,
    energy: int,
    stopped_by: str | None = None,
) -> dict[str, Any]:
    game_events = [event for event in events if event.get("n_game") == game]
    actions = [event["act"] for event in game_events if "act" in event]
    observations = ["er" if "error" in event else event["obs"] for event in game_events]
    fragment_lengths = [
        event["important_memory_fragments_len"]
        for event in game_events
        if "important_memory_fragments_len" in event
    ]
    reason_lengths = [
        event["reasons_of_action_len"]
        for event in game_events
        if "reasons_of_action_len" in event
    ]
    summary = {
        "game": game,
        "steps": steps,
        "reward": reward,
        "energy": energy,
        "actions": actions,
        "observations": observations,
        "important_memory_fragments_len": fragment_lengths,
        "reasons_of_action_len": reason_lengths,
        "raw_text": (
            f"game={game} actions={actions} observations={observations} "
            f"important_memory_fragments_len={fragment_lengths} "
            f"reasons_of_action_len={reason_lengths}"
        ),
    }
    if stopped_by is not None:
        summary["stopped_by"] = stopped_by
    return summary


def choose_action_with_validation(
    *,
    client: OllamaClient,
    memory: EventMemory,
    energy: EnergyState,
    game: int,
    step: int,
    observation: Any,
    timeout: int,
    seed: int,
    num_predict: int,
    context_limit: int,
    actions_log: list[dict[str, Any]],
    validation_error_count: int,
    checkpoint_memory: dict[str, Any] | None,
    graph_path: Path,
    graph_images_dir: Path,
) -> dict[str, Any]:
    agent = SimpleOllamaAgent(
        client=client,
        rag=RagResource(checkpoint_memory=checkpoint_memory, graph_path=graph_path),
        graph_images_dir=graph_images_dir,
        actions_log=actions_log,
        timeout=timeout,
        seed=seed,
        num_predict=num_predict,
    )
    decision = agent.get_action(
        StepContext(
            memory=memory,
            energy=energy,
            game=game,
            step=step,
            observation=observation,
            validation_error_count=validation_error_count,
        )
    )
    return {
        "ok": decision.ok,
        "id": decision.event_id,
        "action": decision.action,
        "reasons_of_action_len": decision.reasons_of_action_len,
        "validation_error_count": decision.validation_error_count,
        "error": decision.error,
    }


def messages_for_log(messages: list[dict[str, Any]], graph_image_path: Path) -> list[dict[str, Any]]:
    from .agents.simple_ollama_agent import messages_for_log as agent_messages_for_log

    return agent_messages_for_log(messages, graph_image_path)


def save_reason_analysis(paths: dict[str, Path]) -> None:
    if paths["actions"].exists() and paths["graph"].exists():
        write_reason_analysis(
            actions_path=paths["actions"],
            graph_path=paths["graph"],
            output_path=paths["reason_analysis"],
        )


def run_session(
    *,
    games: int = 10,
    moves_per_game: int = 20,
    model: str = DEFAULT_MODEL,
    url: str = DEFAULT_URL,
    timeout: int = 120,
    seed: int = 8120,
    num_predict: int = 500,
    start_energy: int = 60,
    context_limit: int = 30,
    slippery: bool = False,
    run_dir: Path | None = None,
    checkpoint: str | Path | None = "last",
    agent_kind: str = "simple",
) -> dict[str, Any]:
    checkpoint_path = resolve_checkpoint(checkpoint)
    paths = make_run_paths(run_dir)
    checkpoint_memory = load_memory_checkpoint(checkpoint_path)
    client = OllamaClient(url=url, model=model)
    memory = EventMemory()
    energy = EnergyState(total=start_energy, max_total=max(100, start_energy))
    actions_log: list[dict[str, Any]] = []
    game_summaries: list[dict[str, Any]] = []
    validation_error_count = 0
    rag = RagResource(checkpoint_memory=checkpoint_memory, graph_path=paths["graph"])
    if agent_kind == "simple":
        agent = SimpleOllamaAgent(
            client=client,
            rag=rag,
            graph_images_dir=paths["graph_images"],
            actions_log=actions_log,
            timeout=timeout,
            seed=seed,
            num_predict=num_predict,
        )
    elif agent_kind == "rule":
        agent = RuleBlockAgent(
            client=client,
            rag=rag,
            actions_log=actions_log,
            timeout=timeout,
            seed=seed,
            num_predict=min(num_predict, 160),
        )
    elif agent_kind == "random-tail":
        agent = RandomTailAgent(
            client=client,
            actions_log=actions_log,
            timeout=timeout,
            seed=seed,
            num_predict=min(num_predict, 160),
        )
    elif agent_kind == "graph-random":
        agent = GraphRandomAgent(
            client=client,
            actions_log=actions_log,
            graph_dir=paths["agent_graphs"],
            timeout=timeout,
            seed=seed,
            num_predict=min(num_predict, 240),
        )
    elif agent_kind == "non_llama_1":
        agent = NonLlama1Agent(
            actions_log=actions_log,
            graph_dir=paths["agent_graphs"],
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown agent_kind: {agent_kind}")
    rag.update_graph(
        current_memory=memory,
        energy=energy,
    )

    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    try:
        for game in range(1, games + 1):
            observation, _info = reset_env(env)
            game_reward = 0.0
            steps_taken = 0
            for step in range(moves_per_game):
                if energy.total <= 0:
                    break
                decision = agent.get_action(
                    StepContext(
                        memory=memory,
                        energy=energy,
                        game=game,
                        step=step,
                        observation=observation,
                        validation_error_count=validation_error_count,
                    )
                )
                validation_error_count = int(decision.validation_error_count)
                if not decision.ok:
                    game_summaries.append(
                        summarize_game_events(
                            game=game,
                            events=memory.events,
                            steps=steps_taken,
                            reward=game_reward,
                            energy=energy.total,
                            stopped_by=decision.error,
                        )
                    )
                    save_merged_memory(
                        memory_path=paths["memory"],
                        checkpoint_memory=checkpoint_memory,
                        current_memory=memory,
                        energy=energy,
                    )
                    write_json(paths["actions"], {"actions": actions_log})
                    save_reason_analysis(paths)
                    summary = {
                        "model": model,
                        "agent": agent_kind,
                        "url": url,
                        "games_requested": games,
                        "moves_per_game": moves_per_game,
                        "games_completed": len(game_summaries),
                        "final_energy": energy.total,
                        "total_reward": sum(item["reward"] for item in game_summaries),
                        "memory_path": str(paths["memory"]),
                        "actions_path": str(paths["actions"]),
                        "graph_path": str(paths["graph"]),
                        "reason_analysis_path": str(paths["reason_analysis"]),
                        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
                        "games": game_summaries,
                    }
                    write_json(paths["summary"], summary)
                    return {"paths": paths, "summary": summary}
                action = int(decision.action)
                energy.spend_action()
                observation, reward, done, _info = step_env(env, action)
                energy.recover_reward(reward)
                novelty_rew = memory.count_novelty(
                    observation,
                    done,
                    novelty_gain=energy.novelty_gain,
                )
                energy.recover_novelty(novelty_rew)
                event = memory.add_event(
                    event_id=str(decision.event_id),
                    game=game,
                    step=step,
                    act=action,
                    obs=observation,
                    rew=reward,
                    novelty_rew=novelty_rew,
                    done=done,
                    important_memory_fragments_len=0,
                    reasons_of_action_len=int(decision.reasons_of_action_len),
                    energy_after=energy.total,
                )
                game_reward += reward
                steps_taken += 1

                save_merged_memory(
                    memory_path=paths["memory"],
                    checkpoint_memory=checkpoint_memory,
                    current_memory=memory,
                    energy=energy,
                )
                write_json(paths["actions"], {"actions": actions_log})
                update_rag_graph(
                    graph_path=paths["graph"],
                    checkpoint_memory=checkpoint_memory,
                    current_memory=memory,
                    energy=energy,
                    current_obs=observation,
                )

                print(
                    f"game={game} step={step} action={action} obs={observation} "
                    f"reward={reward} novelty_rew={novelty_rew} done={done} energy={energy.total}",
                    flush=True,
                )
                if done:
                    break
            game_summaries.append(
                summarize_game_events(
                    game=game,
                    events=memory.events,
                    steps=steps_taken,
                    reward=game_reward,
                    energy=energy.total,
                )
            )
            if energy.total <= 0:
                break
    finally:
        env.close()

    summary = {
        "model": model,
        "agent": agent_kind,
        "url": url,
        "games_requested": games,
        "moves_per_game": moves_per_game,
        "games_completed": len(game_summaries),
        "final_energy": energy.total,
        "total_reward": sum(item["reward"] for item in game_summaries),
        "memory_path": str(paths["memory"]),
        "actions_path": str(paths["actions"]),
        "graph_path": str(paths["graph"]),
        "reason_analysis_path": str(paths["reason_analysis"]),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "games": game_summaries,
    }
    save_merged_memory(
        memory_path=paths["memory"],
        checkpoint_memory=checkpoint_memory,
        current_memory=memory,
        energy=energy,
    )
    write_json(paths["actions"], {"actions": actions_log})
    save_reason_analysis(paths)
    write_json(paths["summary"], summary)
    return {"paths": paths, "summary": summary}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FrozenLake with Ollama JSON action choices.")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--moves-per-game", type=int, default=20)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--seed", type=int, default=8120)
    parser.add_argument("--num-predict", type=int, default=500)
    parser.add_argument("--start-energy", type=int, default=60)
    parser.add_argument("--context-limit", type=int, default=30)
    parser.add_argument("--slippery", action="store_true")
    parser.add_argument("--agent", choices=["simple", "rule", "random-tail", "graph-random", "non_llama_1"], default="simple")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--checkpoint",
        nargs="?",
        const="last",
        default="last",
        help="Checkpoint path, or omit value/use true/last for latest run folder. Default: latest run folder.",
    )
    parser.add_argument("--no-checkpoint", action="store_true", help="Start from zero memory/RAG.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_session(
        games=args.games,
        moves_per_game=args.moves_per_game,
        model=args.model,
        url=args.url,
        timeout=args.timeout,
        seed=args.seed,
        num_predict=args.num_predict,
        start_energy=args.start_energy,
        context_limit=args.context_limit,
        slippery=args.slippery,
        run_dir=args.run_dir,
        checkpoint=None if args.no_checkpoint else args.checkpoint,
        agent_kind=args.agent,
    )
    print(f"Saved memory: {result['summary']['memory_path']}")
    print(f"Saved actions: {result['summary']['actions_path']}")
    print(f"Saved summary: {result['paths']['summary']}")
    print(f"Saved graph: {result['paths']['graph']}")


if __name__ == "__main__":
    main()
