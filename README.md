# DynamicSystemFromAppleNote

This repository is a cleaned monorepo snapshot of the dynamic-system, graph,
HoTT/path, action-graph, and agent experiments from
`/Users/mushroom/Documents`.

The local folder was messy and contained many related projects. This README is
the map.

## What To Read First

Start here:

```text
Project_DS/
Project_DS/instruction.md
Project_DS/Readme_examples/README.md
Codex_Projects/PROJECTS_MAP.md
Codex_Projects/Graphy/paths/CONCEPT_01.md
```

`Project_DS` is the current clean core. `Graphy` is the older source project
with many experiments and historical attempts.

## Top-Level Folders

```text
Project_DS/
```

Clean current implementation. It contains the small graph-transformation core:
model, matcher, searcher, aggregation/gluing, transformation/materialization,
action runtime, path/equality/compose experiments, examples, tests, and
visualisation helpers.

Important files:

```text
Project_DS/instruction.md
Project_DS/project_ds/
Project_DS/tests/
Project_DS/Readme_examples/
```

Run:

```bash
cd Project_DS
python3 -m unittest discover -s tests
python3 -m unittest discover -s Readme_examples/tests
```

```text
Codex_Projects/Graphy/
```

Main older experimental project. This is where most ideas were prototyped:
HoTT-like gluing, aggregation, transformation, flexible path search, loop
families, pointer agents, action graph runs, and visualizations.

Important subfolders:

```text
path_v2/       flexible loop search, generation, glue
paths/         path-family, transport, composition concepts
neighbour/     generated graph library and approximate search attempts
run/           action graph families, memory graph runs, pointers
Claude/        alternative agent/object-generator experiments
Test/          older transformation tests and examples
```

```text
Codex_Projects/DS/
```

Small dynamic-system/logging root.

```text
Codex_Projects/G_net/
```

Graph-network sandbox. Dependency/vendor folders were excluded.

```text
Codex_Projects/Awareness/
```

Older awareness/autopoiesis experiments. Large MNIST/data artifacts were
excluded.

```text
Codex_Projects/LLM2/
Codex_Projects/LLMs/
```

LLM/Gemma/Ollama/inspection experiments. Local model files and imported heavy
external projects were excluded.

```text
Codex_Projects/Steppy/
```

FrozenLake, manual step, graph-agent, and transformation experiments. Runtime
outputs, checkpoints, and virtualenvs were excluded.

```text
ollama_rules_and_random_seq/
```

Ollama and FrozenLake rule-program experiments, including memory, prompts,
validators, RAG transition graphs, and tests.

```text
Colorizing/
```

Kept as a top-level placeholder/snapshot from Documents. The local folder was
mostly git metadata, so no meaningful files remain after excluding nested git
state.

## Conceptual Thread

The shared idea is:

```text
all is path
objects are path families
equality is gluing by pattern
transport moves abstract path structure onto concrete graph nodes
graph transformation creates new objects
entropy reduction tells whether an object clarifies the path to reward
```

`Project_DS/instruction.md` is the current statement of this direction.

## What Was Excluded

This repository intentionally does not include machine/runtime weight:

```text
.git folders from nested projects
virtualenvs
__pycache__
local model folders
checkpoints
outputs
vendor bundles
large pretrained weights
large MNIST/pickle datasets
duplicated imported external projects under LLM2/imports
```

Those files made the raw `Documents/Codex/Projects` tree around 14 GB. The
clean snapshot is code, docs, examples, tests, and lightweight artifacts.

## Status

This is not yet a polished library. It is a preserved research workspace with a
clean current core (`Project_DS`) and historical experiments kept nearby for
context.
