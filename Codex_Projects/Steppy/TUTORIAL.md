# Steppy Tutorial

## 1. Environment Line To Graph
Commit `17ec757`: build environment transition lines and save graph images.
The code reads data from a Gymnasium env and writes it into one NetworkX graph.
The graph starts with `$S`, stored as `{"type": "st", "label": "$S"}`.
`create_line(env, graph, nc)` appends to `graph.graph["last_node_id"]`.
One line has this shape:
```text
last node -> act -> rew -> done -> obs
```
Every node has only `type` and `label`.
Types: `st`, `act`, `rew`, `done`, `obs`.
Labels: `$S`, action value, reward value, done value, observation value.
Edges use `type="F"`; the first edge also has `weight=1.0`.
The script runs two lines, saves `outputs/step_graph_1.png` and `outputs/step_graph_2.png`, then prints the connecting edge.

## 2. LLM Solver Loop

`llm_solve.py` plays the Gymnasium environment with a local Ollama model, defaulting to `gemma4:e2b` at `http://127.0.0.1:11434/api/chat`.

Every run creates a new timestamped folder:
```text
runs/YYYYMMDD_HHMMSS/
  instruct_prompt_1.json
  string_seq.json
  checkpoints/
```

Run:
```bash
python3 llm_solve.py
```

There is no random exploration phase now. The LLM is the only policy. Each call receives a JSON payload containing the current instruction prompt, the full `string_seq` memory for this run, and the latest env return. `string_seq` stores only action results from `env.step`; reset observations are used as the current env return but are not recorded as extra steps.

The env event memory is intentionally small:
```text
time_sec
action
obs
reward
done
thoughts, when the model returns them
instruction_changed, when the model edits the instruction
```

The LLM may return an updated instruction. The script writes that instruction into the run folder's `instruct_prompt_1.json` and uses it on the next call.

Checkpoints are saved only when the combined instruction plus `string_seq` snapshot changed.

The solver sends `keep_alive` to Ollama. The default is `30s`, so Gemma can stay warm between nearby calls but should unload soon after the loop stops. For lowest idle power:
```bash
python3 llm_solve.py --keep-alive 0
```

The loop stops after 20 positive rewards by default. Change that with `--target-wins`.
