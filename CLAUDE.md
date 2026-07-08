# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repository Is

A cleaned monorepo snapshot of a personal research workspace exploring one idea: **"all is path"** — objects are path families, equality is gluing by pattern, transport moves abstract path structure onto concrete graph nodes, and entropy reduction measures whether a new object clarifies the path to reward. HoTT (Homotopy Type Theory) is used as the conceptual language, but the code is construction-first: it starts from matching/alignment and builds equality evidence, rather than starting from proofs.

It is not a polished library. There are three tiers:

- **`Project_DS/`** — the clean, current core. This is where active development happens.
- **`ollama_rules_and_random_seq/`** — a separate, self-contained FrozenLake + local Ollama experiment loop (memory JSON → RAG transition graph → graph PNG → Ollama picks an action → JSON validator with energy fines).
- **`Codex_Projects/`** — historical/experimental projects kept for context (`Graphy` is the older source project most ideas came from; also `Awareness`, `Steppy`, `LLM2`, `LLMs`, `G_net`, `DS`). Treat these as read-only reference unless explicitly asked to change them. Many contain absolute paths from the original machine (`/Users/mushroom/...`) — do not rely on those paths.

Read first: `Project_DS/instruction.md` (the authoritative design document), `Project_DS/Readme_examples/README.md`, `Codex_Projects/PROJECTS_MAP.md`, `Codex_Projects/Graphy/paths/CONCEPT_01.md`.

## Commands

There is no build step, linter config, or CI. Everything is plain Python 3 with `unittest`.

```bash
# Project_DS dependencies
pip3 install networkx matplotlib

# Project_DS tests (run from Project_DS/)
cd Project_DS
python3 -m unittest discover -s tests
python3 -m unittest discover -s Readme_examples/tests

# Single test module / case
python3 -m unittest tests.test_transformation
python3 -m unittest tests.test_equality.TestEquality -v

# ollama_rules_and_random_seq (needs gymnasium; ollama runs need a local Ollama server)
cd ollama_rules_and_random_seq
python3 -m unittest discover tests
python3 -m unittest discover rag/tests
python3 run_frozen_lake_ollama.py --games 10 --moves-per-game 20 --start-energy 800
```

Test discovery is directory-relative, so run the commands from inside the project folder (`Project_DS/` or `ollama_rules_and_random_seq/`), not the repo root.

## Project_DS Architecture

The core package `Project_DS/project_ds/` is deliberately small. Modules and their roles:

```text
model.py           Model / NodeCollection: the graph model (nodes, typed edges)
matcher.py         wildcard ($X) and bound-wildcard ($X1) matching
searcher.py        NetworkX subgraph search wrapper (find_pattern / PatternMatch)
aggregation.py     $Ea gluing: aggregate concrete nodes, link them to pattern nodes via M edges
transformation.py  $Ep -> $Etr transforms and materialization of final output nodes
equality.py        equality-object candidates: match, evaluate, rank (coverage/entropy stats)
path_search.py     path finding and composition over memory triples
action_runtime.py  ActionGraph/MemoryGraph, $X<loop> generation, env stepping, pointer runs
action_compose.py  building action routes to a goal via path composition
```

The main graph chain the whole system revolves around:

```text
current node -M-> pattern node -Tr-> transform node -M-> final new node
```

### Graph vocabulary (used across code, tests, and docs)

Node types: `node` (ordinary data; also a trivial path), `$Ep` (stored pattern/object family container), `$Ea` (concrete aggregation/path witness — evidence, not just a Python set), `$Etr` (transform-template container), `En` (edge-node/loop instruction with `loop`, `max_num` in {0, n, all, <n, =n, >n}, `connection_type` in {children, parents, links}), `$X`/`$X1` (wildcard / bound wildcard).

Edge types: `N` (semantic edge), `T` (containment/gluing), `M` (match/materialization), `Tr` (transformation/transport), `O` (output from $Etr), `Bind` (explicit variable binding).

`$X<loop>` is an equality class, not a literal two-node loop: a node belongs if it has an outgoing edge to another node also in the class. Both action graphs and memory graphs are `$X<loop>` instances. Agents (pointer, environment, substitution) realize transport by walking action graphs and writing effects into memory graphs — see the "Agents And Transport" section of `instruction.md`.

## Key Conventions (from instruction.md — follow these)

1. **Examples are required.** Every semantic rule or transformation concept follows `concept text -> example function -> test -> optional visualization`. New concepts go into `Project_DS/Readme_examples/examples/` with a test in `Readme_examples/tests/` first; only proven, clear concepts move into the core `project_ds/` package. If a concept can't be shown as a small executable graph example, it is not ready for the core.
2. **Keep the core library small.** The examples carry the growing language; resist adding speculative machinery to `project_ds/`.
3. **Everything must be graph-visible.** Policies, counts, bindings, and equality modes (exact, loose, canonical, generator-only) must be explicit in the graph or in the named function producing it — no hidden Python branches encoding semantics.
4. **Preserve evidence.** Every gluing/equality/composition must keep enough trace (which subpaths, which M/T/Tr edges, which policy) to replay it. Generation output must be reproducible from inputs + policy.
5. **Objects report statistics.** New equality/objects should report coverage, support, mistakes, and entropy_before/entropy_after — entropy reduction is the practical usefulness test.
6. **Reuse edge types.** Use `T`/`N`/`M`/`Bind` before inventing new edge types; share identical count nodes unless separate evidence matters.
7. **Every semantic object needs a sentence** stating what it is equal to or what family it covers (applies to `$Ea`, `$Ep`, `$Etr`, `En`, `$X`, named loops/counts).
8. Transformation concepts that affect gluing/transport/materialization get a square-layout visualization (input paths / pattern / $Etr / output regions) in `Readme_examples/visualisation/`.

The full invariant list (12 items) is in `Project_DS/instruction.md` under "Invariants".

## ollama_rules_and_random_seq Notes

- Entry point is `run_frozen_lake_ollama.py`; agents are selectable via `--agent` (`simple`, `rule`, `random-tail`). The `random-tail` agent needs no LLM.
- `--checkpoint last` picks the run folder with the *longest saved memory*, not the newest; memory is merged (checkpoint + current run) so it only grows.
- The validator only checks JSON shape and legal action (`{"reasons_of_action": [...], "action": 0-3}`); validation errors are written to memory and fined exponentially (2, 4, 8, ...).
- Run artifacts land in `runs/<run_id>/` (memory, action log, summary, transition graph, reason analysis, RAG graph PNGs).
- Add a new function only when it tests one clear idea — the runner is intentionally explicit.
