# FrozenLake Ollama Research

This project studies how to work with a local Ollama model in a small
environment loop. The first goal is not strong FrozenLake performance. The goal
is clear experiments where every function has an obvious effect.

## Principle

Keep the runner explicit:

- FrozenLake produces observations and rewards.
- Memory is saved as JSON events.
- RAG converts memory to a transition graph.
- The graph is rendered as a PNG and sent to Ollama as image input.
- Ollama chooses one action in JSON.
- The validator checks only JSON shape and legal action.
- Validation errors are saved to memory and sent back as a short correction.
- Repeated validation errors cost exponential energy fines: `2, 4, 8, ...`.
- Reason analysis is computed after each run outside Ollama.

Add a new function only when it tests one clear idea.

## Files

- `run_frozen_lake_ollama.py` - command line entrypoint.
- `frozen_lake_ollama/memory.py` - plain memory events and energy.
- `frozen_lake_ollama/prompts.py` - system prompt and compact user context.
- `frozen_lake_ollama/validator.py` - JSON/action validator.
- `frozen_lake_ollama/ollama_client.py` - Ollama API call.
- `frozen_lake_ollama/runner.py` - FrozenLake session loop.
- `frozen_lake_ollama/agents/` - action agents used by the runner.
- `frozen_lake_ollama/resources.py` - reusable RAG memory and graph PNG helpers.
- `frozen_lake_ollama/rule_program.py` - minimal rule-block context loader/parser.
- `frozen_lake_ollama/ollama_reason_analize.py` - post-run action/reason scoring.
- `rag/transition_graph.py` - memory to transition graph.

## Agents

The runner supports selectable agents:

- `simple` - old one-call graph/image Ollama agent.
- `rule` - calls Ollama over small rule blocks and repairs from allowed lines.
- `random-tail` - generates random action tails, replays the last non-terminal
  novelty prefix, and appends a fresh random tail on each new episode.

## Pipeline

1. Choose checkpoint.

   By default, `--checkpoint last` means the run folder with the longest saved
   memory, not simply the newest folder. This prevents short test runs from
   shrinking the graph.

2. Load checkpoint memory.

   Every new run saves merged memory:

   ```text
   checkpoint_memory + current_run_memory
   ```

   So memory should only grow when checkpointing is enabled.

3. Build RAG graph.

   RAG edges are transitions:

   ```text
   obs --action--> next_obs
   ```

   Example PNG label:

   ```text
   a1 c2
   ```

   means action `1`, seen `2` times.

4. Render graph PNG.

   Each Ollama action attempt gets a graph image in:

   ```text
   runs/<run_id>/rag_graph_images/
   ```

   The yellow node is current observation. Red edges are terminal-zero holes.

5. Prompt Ollama.

   Ollama receives:

   - the graph PNG as image input
   - current observation
   - current node stats
   - last 5 env transitions
   - untried actions from the current node
   - any validator error from the previous attempt

   It should return compact JSON:

   ```json
   {"reasons_of_action":["short reason"],"action":0}
   ```

6. Validate.

   The validator requires:

   - one JSON object
   - `reasons_of_action` as a list
   - `action` as one of `[0, 1, 2, 3]`

   If invalid, the validator writes an error event to memory, applies an energy
   fine, and asks Ollama to retry.

7. Save run artifacts.

   Each run creates:

   ```text
   *_memory.json
   *_ollama_actions.json
   *_summary.json
   *_transition_graph.json
   *_ollama_reason_analize.txt
   rag_graph_images/*.png
   ```

8. Analyze reasons.

   `ollama_reason_analize.py` reads the final RAG graph and Ollama action log.
   It computes Q-learning-style utility scores per action:

   - unknown/unvisited actions get max score
   - known actions propagate reward closeness
   - terminal-zero actions are penalized
   - visited actions receive a small visit penalty

   The text report aligns every Ollama reason with:

   ```text
   step, obs, chosen action, chosen score, best action, best score
   reason text
   ```

## Outputs

Memory JSON is merged full memory:

```json
{
  "total_energy": 763,
  "open_states": ["0", "1", "2"],
  "novelty_rew": 110,
  "events": [
    {
      "id": "2026-05-15T12:00:00.000+04:00",
      "n_game": 1,
      "n_step": 0,
      "act": 2,
      "obs": 1,
      "rew": 0.0,
      "novelty_rew": 5,
      "done": false,
      "energy_after": 800
    }
  ]
}
```

Ollama actions JSON stores prompt, answer, graph image path, and speed/debug
metadata:

```json
{
  "actions": [
    {
      "id": "2026-05-15T12:00:00.000+04:00",
      "graph_image_path": "runs/.../rag_graph_images/...png",
      "prompt": [],
      "ollama_answer": "{\"reasons_of_action\":[\"try low-count edge\"],\"action\":2}",
      "ollama_done_reason": "stop",
      "ollama_eval_count": 35
    }
  ]
}
```

## Run

```bash
python3 run_frozen_lake_ollama.py --games 10 --moves-per-game 20 --start-energy 800
```

Choose an agent:

```bash
python3 run_frozen_lake_ollama.py --agent random-tail --games 100 --moves-per-game 20 --start-energy 1200 --no-checkpoint
```

Useful checkpoint options:

```bash
python3 run_frozen_lake_ollama.py --checkpoint last
python3 run_frozen_lake_ollama.py --checkpoint /path/to/run_folder
python3 run_frozen_lake_ollama.py --no-checkpoint
```

## Latest result

The `random-tail` agent solved deterministic FrozenLake in a 100 game /
20 move run from empty memory:

- first reached the goal on game 21
- reached the goal in 40 of 100 games
- discovered observations `0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15`
- learned active prefix `[1, 3, 2, 2, 1, 1, 0, 1, 2]`, which reaches obs `14`

## Test

```bash
python3 -m unittest discover tests
python3 -m unittest discover rag/tests
```
