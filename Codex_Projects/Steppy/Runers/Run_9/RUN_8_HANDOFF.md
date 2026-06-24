# Run 8 Handoff

Run 8 was an exploratory prototype for a graph-memory RL/LLM agent. It is messy, but it contains useful pieces to reuse.

## What Run 8 Built

Main folder:

```text
/Users/mushroom/Documents/Codex/Projects/Steppy/Runers/Run_8
```

Core package:

```text
Run_8/steppy_graph_agent/
```

Useful modules:

```text
graph_storage.py        Run_6-style JSON graph: nodes_collection + edges_collection
parser.py               JSON/action/memory patch parsing
energy_manager.py       energy and memory-size accounting
memory_manager.py       patch application and active memory text
verifier.py             simple env/memory patch checks
retriever.py            recent steps and active memory retrieval
prompt_builder.py       structured JSON prompts for agents
execution_engine.py     function-node execution over control_next graph edges
env_adapter.py          Gym-like wrapper plus CounterEnv
graph_viewer.py         HTML graph viewer with node context panel
```

Tests:

```text
Run_8/tests/
```

Status: 23 tests were passing. Keep these tests as reference for minimal contracts.

## Useful Experiments

FrozenLake with Ollama:

```text
frozen_lake_ollama_run.py
frozen_lake_experiment.py
```

Exploration/memory experiments:

```text
Expirement_ollama/explore_4_actions.py
Expirement_ollama/explore_8_structured_memory.py
```

Best final experiment output:

```text
Run_8/Expirement_ollama/runs/explore8_struct_20260512_122138/
```

Important files there:

```text
results.json
report.md
trace.txt
memory_graph.json
memory_graph_viewer.html
```

## Main Lessons From Run 8

String memory alone was weak.

The LLM often produced vague memory like:

```text
avoid bad loops
use learned sequence
try goal-directed exploration
```

But this did not reliably stop bad actions.

Structured memory improved things.

Final structured memory learned transitions like:

```text
0 --1--> 4
4 --1--> 8
8 --2--> 9
14 --2--> 15 reward=1 done=true
4 --2--> 5 reward=0 done=true
```

This is much better than raw text logs.

The graph/action-preserver idea is correct.

When action selection checked structured memory, exploration improved and one game reached reward:

```text
Game 4 path:
actions:      [1, 1, 2, 1, 1, 2, 1, 2]
observations: [4, 8, 9, 13, 13, 14, 14, 15]
reward: 1.0
```

## Weak Points To Fix In Run 9

Run 8 mixed too many concerns in one file:

```text
LLM calls
environment stepping
graph storage
memory patching
preserver checks
reports
experiments
```

Run 9 should split these cleanly.

Memory actor often failed schema.

The deterministic fallback patch saved the run, but this means the LLM memory actor was not reliable enough. In Run 9, exact transition edges should be written by code, not by LLM.

Action-preserver was too weak.

It rejected some known terminal-zero actions, but it did not strongly reject repeated no-change loops like:

```text
0 --3--> 0
8 --0--> 8
```

Run 9 should add hard loop penalties.

Graph viewer is useful.

Keep or rewrite:

```text
Run_8/graph_viewer.py
```

It is good enough for inspecting nodes and full context.

## Recommended Run 9 Architecture

Use code as truth writer:

```text
env.step(action)
 -> code writes transition edge
 -> code updates KG
 -> code verifies candidate actions
```

Use LLM only for small local reasoning:

```text
head_agent: choose exploration/goal subgoal
action_agent: choose among safe candidate actions
memory_reflector: write optional human-readable rule
```

Use graph for hard checks:

```text
current_obs
 -> outgoing known edges
 -> untried actions
 -> terminal-zero actions
 -> no-change loops
 -> known path to reward
```

Run 9 should start with a small clean loop:

```text
1. reset env
2. retrieve current observation neighborhood from KG
3. action agent proposes action
4. action verifier may reject/replace action
5. env.step
6. code writes graph transition
7. repeat
```

## Suggested Files For Run 9

```text
kg_store.py             typed transition graph
env_runner.py           FrozenLake adapter and run loop
action_policy.py        action proposal + deterministic verifier
ollama_agents.py        small prompts and Ollama calls
memory_reflection.py    optional summaries/rules
graph_viewer.py         copy or adapt from Run 8
tests/                  unit tests for graph and verifier first
```

