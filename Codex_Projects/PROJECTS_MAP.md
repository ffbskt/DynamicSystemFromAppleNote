# Graph Project Map

Compact map of the graph-related projects under `/Users/mushroom/Documents/Codex/`.

## Clean Current Core

`/Users/mushroom/Documents/Codex/Project_DS`

Small extracted graph-transformation package. This is the clean place to continue
the current implementation.

Main modules:

```text
project_ds/model.py           graph model and node collection
project_ds/matcher.py         wildcard and named-wildcard matching
project_ds/searcher.py        NetworkX subgraph search wrapper
project_ds/aggregation.py     $Ea glue and current-node -> pattern-node M links
project_ds/transformation.py  $Ep -> $Etr transforms and final output materialization
tests/test_transformation.py  focused glue/transformation tests
instruction.md                graph-first architecture instruction copied from Graphy/Claude
```

Main graph chain:

```text
current node -M-> pattern node -Tr-> transform node -M-> final new node
```

## Source Project

`/Users/mushroom/Documents/Codex/Projects/Graphy`

The older full experimental project. It contains the original implementation,
path experiments, neighbour search, pointer runs, and visual/test artifacts.

Important graph files:

```text
Graphy/model.py
Graphy/matcher.py
Graphy/searcher.py
Graphy/aggregation.py
Graphy/transformation.py
Graphy/README.md
Graphy/Claude/instruction.md
```

Useful subfolders:

```text
Graphy/path_v2     loop/flexible search, generation, glue with Mp_n links
Graphy/paths       path-family and transport concepts/prototypes
Graphy/run         action graph, memory graph, pointer experiments
Graphy/Claude      graph-first agent notes and alternative implementation attempts
```

## Older / Related Roots

`/Users/mushroom/Documents/Codex/Projects/Steppy`

FrozenLake and LLM/graph-agent experiment line. Useful historically, especially
`Manual_steps/Agents/A2/Transformation`, which is close to the Graphy
transformation idea.

`/Users/mushroom/Documents/Codex/Projects/Awareness`

Older autopoiesis and graph-environment experiments. Some exact copies are also
inside `LLM2/imports/Awareness`.

`/Users/mushroom/Documents/Codex/Projects/LLM2`

Gemma/Transformers workspace plus imported references: Dynamic_system,
AlphaZero, MuZero, GNN, MCIS, and copied Awareness code.

`/Users/mushroom/Documents/Codex/Projects/G_net`

Graph ML sandbox with vendored NodeFormer.

## Main Graph Docs Only

```text
/Users/mushroom/Documents/Codex/Project_DS/README.md
/Users/mushroom/Documents/Codex/Project_DS/instruction.md
/Users/mushroom/Documents/Codex/Projects/Graphy/README.md
/Users/mushroom/Documents/Codex/Projects/Graphy/README_PATH_1.md
/Users/mushroom/Documents/Codex/Projects/Graphy/paths/CONCEPT_01.md
/Users/mushroom/Documents/Codex/Projects/Graphy/paths/transport.md
/Users/mushroom/Documents/Codex/Projects/Graphy/neighbour/Readmi.md
/Users/mushroom/Documents/Codex/Projects/Graphy/run/README.md
/Users/mushroom/Documents/Codex/Projects/Graphy/Claude/instruction.md
```
