import re
import json
import urllib.request
from pathlib import Path

import gymnasium as gym

from model import Model
from utils import LOG_HISTORY_PATH, append_log, load_graph, save_graph
from Agents.A1.agent import get_prompt
from Prompt_finder.baseline_evolution import build_prompt, finish_iteration, start_iteration


def ollama(prompt):
    data = json.dumps({
        "model": "gemma4:e2b",
        "stream": False,
        "options": {"num_predict": 8, "temperature": 0},
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=data, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=240).read().decode())["message"]["content"]


def get_action(text):
    match = re.search(r"[0-3]", text)
    return int(match.group(0)) if match else 0


def run_ollama(
    *,
    agent_get_prompt=get_prompt,
    agent_dir=Path("Agents/A1"),
    games=2,
    max_steps=20,
):
    env = gym.make("FrozenLake-v1", is_slippery=False)
    model = Model()
    model.load_graph(load_graph())
    task = "You play in environment. Actions are numbers 0, 1, 2, 3. Answer should be action: n\n"
    prompt = ""
    rows = []
    try:
        for game in range(games):
            start_iteration(agent_dir, LOG_HISTORY_PATH)
            reset = env.reset()
            obs = reset[0] if isinstance(reset, tuple) else reset
            for i in range(max_steps):
                prev_obs = obs
                event = f"game={game}, step={i}, observation={prev_obs}"
                llm_prompt = build_prompt(
                    task,
                    prompt,
                    event,
                    agent_dir=agent_dir,
                    agent_get_prompt=agent_get_prompt,
                )
                text = ollama(llm_prompt)
                action = get_action(text)
                out = env.step(action)
                obs, reward, done, info = (out[0], out[1], out[2] or out[3], out[4]) if len(out) == 5 else out
                event += f", action={action}, reward={reward}, done={done}\n"
                prompt += event
                append_log({"game": game, "step": i, "prompt": llm_prompt, "answer": text, "event": event})
                model.input(obs=prev_obs, act=action, reward=reward, done=done)
                save_graph(model.G_current)
                print(
                    f"game={game} step={i} obs={prev_obs} action={action} "
                    f"reward={reward} done={done}",
                    flush=True,
                )
                if done:
                    prompt += f"Previous game done, new game {game}\n"
                    break
            rows.append(finish_iteration(agent_dir, LOG_HISTORY_PATH))
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    run_ollama()
