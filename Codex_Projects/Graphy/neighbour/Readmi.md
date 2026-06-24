# Neighbour Search Notes

This folder is the clean start for graph-neighbour search. The first goal is not full
isomorphism. The first goal is to align a pattern graph walk with a memory graph walk and
return the best scored map.

## Current Data

`generation.py` creates small weighted cyclic pattern graphs:

- 3-6 pattern nodes
- labels from `a,b,c,d,e,f`
- directed `N` edges with weights
- at least one directed cycle
- at least one self-loop data edge with attached `En` parameter nodes

It also generates memory samples by walking the pattern graph for 3-30 nodes. The saved
`library_200.pt` file contains 200 records:

- `pattern`: the source graph
- `sample`: the generated memory graph

## Current Search Model

`search.py` compares one pattern move with one memory move:

```text
pattern: i -> i2
memory:  j -> j2
```

The step receives:

- node score `1.0` when labels match, otherwise `0.0`
- edge score `1.0` when edge type and weight match exactly, partial score for close weight
- final score normalized by all memory nodes and memory edges

So if a pattern explains the full generated memory walk, score is `1.0`.

Wildcard attributes follow the older `matcher.py` behavior:

- `$X` matches anything and does not bind across uses
- `$X1`, `$X2`, ... are named wildcards
- the same named wildcard must keep the same value in the same attribute scope
- different named wildcards in the same attribute scope must take different values

## Policies

### Exact Search

Exact search starts from every matching `(pattern_node, memory_node)` pair. It follows only
steps where the next node and edge fully match. At the first error, that map is rejected and
the search tries a different start/path.

### Random Search

Random search uses 10 attempts by default. It is MCTS-like but intentionally small:

- unvisited areas get optimistic score
- visited actions use the previous best score
- local node/edge score biases the next move

It can continue through mistakes and records them in `AlignmentResult.errors`.

### Beam Search

Beam search keeps only the best `beam_width` partial maps after each step. It is the small
middle policy: less expensive than exhaustive search, less noisy than random search.

## En Options

`En` is implemented for the neighbour search with the same local meaning as in `path_v2`:

- `max_num`: `0`, `n`, `all`, `<n`, `=n`, `>n`
- `connection_type`: `children`, `parents`, `links`
- `loop`: `True` by default; if `False`, revisiting already used nodes is a mistake

Direct `En` edges work as edge modifiers, for example `a1 -> En -> a2` with `max_num=2`
keeps the first two matching child links. Loop `En` edges work as loop modifiers, for example
`$X -> En -> $X` controls how many loop moves can be consumed, which neighbour direction is
used, and whether revisiting a node is a mistake. `all children links` consumes the whole
outgoing matching layer in one search step.

## Deferred Options

These are useful, but not part of this first module:

- WL precompute: color/refine memory nodes by local neighbourhood so bad starts are filtered
  before search.
- Paths to possible labels: precompute which labels are reachable within `k` steps from each
  memory node, then skip impossible pattern continuations early.
- Matrix policy: use adjacency/label matrices to score many one-step transitions in batches.
- GNN embeddings: learn approximate node/subgraph similarity for large noisy memory graphs.
- More policies: A-star, edit-distance dynamic programming on walks, and proper MCTS with
  rollout value.

The current module is deliberately simpler: generate graphs, run exact/random/beam search,
and prove with tests that a generated pattern scores higher than a mutated pattern.
