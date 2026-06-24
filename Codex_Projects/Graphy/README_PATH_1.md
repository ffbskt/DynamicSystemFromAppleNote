# Paths And Family Paths 0.1

This note documents the current path-family experiment in `paths/path_graph.py`.
The goal is to make paths and path families first-class graph objects while
keeping the minimal Graphy model: nodes have `label` and `type`, and semantic
variants are stored as attributes such as `stype`.

## Core Idea

A path family is represented as an aggregation node:

```text
label="path or human description"
type="$Ea"
stype="$Ea_family"
```

The same container style can later be used for loops and canonical colors:

```text
type="$Ea", stype="$Ea_path"    concrete ordered path
type="$Ea", stype="$Ea_loop"    repeated body path
type="$Ea", stype="$Ea_family"  family of many possible paths
type="$Ea", stype="$Ea_norm"    canonical/color representative
```

This keeps path structures compatible with existing aggregation/glue logic.

## Current Minimal Representation

The current simplified code does not use `$PathStep`, `$PathPattern`, or
`Body` edges. Those were part of an earlier marker-heavy design and should not
be treated as current implementation.

Current nodes:

```text
$Ea      aggregation container, with stype for meaning
En       edge-node, used as source -> En -> target
count    count/bound node, shared when many En nodes have the same bound
src      source pointer node
trg      target pointer node
act/obs/rew/done/etc semantic memory nodes
```

Current edge types:

```text
T    containment/glue edge into an $Ea
N    normal transition edge
```

An edge-node transition looks like:

```text
source_node -N-> En -N-> target_node
En -N-> count
```

Every usable `En` should have a count edge. The count can be bounded or
unbounded:

```text
count label="<3"   pass this En fewer than 3 times
count label="2"    bridge/count limit 2
count label="inf"  unbounded, still explicit
```

If many `En` nodes share the same bound, they should point to one shared count
node. Do not duplicate identical count nodes.

Example action family:

```text
Ea_actions -T-> a1
Ea_actions -T-> a2
Ea_actions -T-> a3
Ea_actions -T-> a4
a1 -N-> En_a1_a2 -N-> a2
En_a1_a2 -N-> count_lt3
```

We do not need `Ea -T-> En` for ordinary internal edges if the `En` is already
recoverable from its endpoints. It can still be useful for debug views or for
explicit ownership when an edge belongs to a higher-level composition.

## Family Paths

Current family paths are graphs that generate paths by walking:

```text
src -N-> start
start -N-> En -N-> next
...
trg -N-> allowed_target
```

`expand_path` samples random completed paths. `expand_path_dfs` enumerates all
completed paths up to a fixed length. Both should only use counted `En` nodes.

Family membership means:

```text
this concrete path can be produced by DFS/random expansion of this family graph
```

This is not yet an exact HoTT equality proof.

## Older Marker Design

Earlier notes mentioned:

```text
$PathStep
$PathPattern
Body
Src / Tgt / Step / StepNode / Norm / Color
```

These are not in the current code. They were proposed for a representation
where one explicit `$Ea_path` stores an ordered sequence, even when the same
semantic node appears many times. That design may become necessary if we need
exact proof objects with stable path order independent of DFS. For now, the
current direction is simpler:

```text
Ea family + En edge-nodes + count nodes + DFS expansion
```

So any README claims about `$PathStep`, `$PathPattern`, or `Body` should be
read as historical design options, not current implementation.

## Doubts About Canonicality

There is no canonicalizer in the current simplified code. We still need a
policy before claiming that one compressed graph is the canonical
representative of many raw paths.

Known ambiguity:

```text
1 - 2 - 1 - 2
```

could be represented as:

```text
loop(1-2, n=2)
1 - loop(2-1, n=1) - 2
loop(1-2-1-2, n=1)
```

Different policies will choose different compressed structures. A loop policy,
a repeated-node policy, and a repeated-subpath policy may all produce valid but
different summaries.

The policy we want to make explicit:

```text
1. minimize expanded-equivalent top-level path length
2. minimize total graph nodes
3. minimize total graph edges
4. prefer earliest/leftmost repeated body
5. prefer stable lexical fingerprint if still tied
```

We should encode this policy as data, probably with an explicit `$Policy` node,
before claiming "canonical" in the stronger HoTT sense.

## HoTT Mapping

Graphy paths line up with HoTT/Arend ideas like this:

```text
HoTT point/type inhabitant     Graphy node
HoTT path p : a = b            explicit path object, TODO
idp                            path from node to itself, still TODO
inverse p^-1                   reverse path object, TODO
trans p q                      path composition, TODO
transport along p              rewrite/transform property subgraph along path, TODO
higher equality p = q          explicit equality node between paths, TODO
normal form/canonical proof    canonical/color object, TODO
family of paths                $Ea_family with En/count transitions
```

Important distinction:

```text
exact equality:   two paths expand to the same concrete path
family membership: one path matches a generator/family
policy equality:  two paths behave the same under a chosen observation policy
```

We should not merge these into one edge type. HoTT equality is proof-like;
family membership is search/matching; policy equality is behavioral.

## What Exists Now

Implemented:

```text
expand_path
expand_path_dfs
down_path
simple action-family demo
composition/down_path demo
first-100-memory visualization
```

Tests cover:

```text
random expansion from counted En graph
DFS expansion from counted En graph
composition with one a2 -> a3 bridge
down_path lowering Ea -> En -> Ea into concrete action bridges
```

## What To Do Next

1. Add `count label="inf"` support explicitly and test it.
2. Decide whether ordinary `En` nodes need `Ea -T-> En`, or whether endpoint
   ownership is enough.
3. Add first-100-memory compression from the JSON line.
4. Add repeated-node and repeated-subpath compression policies.
5. Add exact membership check: every original raw path should exist in the
   compressed graph.
6. Add loose membership/generator mode separately.
7. Add explicit equality/canonical/color objects only after the policy is clear.

## Options: Repeated-Node Compression Policies

Current direction after the simpler `En` experiment:

```text
Ea -T-> semantic nodes
semantic source -> En -> semantic target
En -> count
```

We probably do not need `Ea -T-> En` for ordinary internal edges. An `En` is
already defined by its source node, target node, and count. It belongs to the
family implied by those endpoint nodes. We may still keep `Ea -T-> En` only for
debug views, indexing, or explicit ownership when an edge is not recoverable
from its endpoints.

The key compression question is what to do when repeated nodes or repeated
subpaths appear in many raw paths. Example from memory:

```text
act -> obs
       -> rew:0
       -> done:False
       -> next act
```

Since `rew:0` and `done:False` repeat almost everywhere, we want an aggregation:

```text
Ea_rew_done_false -T-> rew:0
Ea_rew_done_false -T-> done:False
```

But merging repeated nodes can accidentally join different future paths. This
is the main ambiguity.

### Policy 1: Global Node Merge

Merge every repeated node by `(type, label)`.

Example:

```text
a - b - v - c
u - b - v - l
```

becomes one shared `b` and one shared `v`.

Benefits:

```text
highest compression
smallest graph
fastest repeated-value lookup
good for value/state abstraction
```

Cost:

```text
can create false paths
```

After global merge, the graph may allow:

```text
a - b - v - l
u - b - v - c
```

even if those paths were not observed.

Accuracy:

```text
low for exact path memory
good for approximate behavioral family
```

Use when:

```text
we want a loose family/generator
we accept new combinations
we compare by behavior, not exact history
```

### Policy 2: Context-Preserving Subpath Merge

Merge only the repeated internal subpath, not the surrounding context.

Example:

```text
a - b - v - c
u - b - v - l
```

becomes:

```text
a -> Ea_bv -> c
u -> Ea_bv -> l
Ea_bv -T-> b
Ea_bv -T-> v
```

The shared object is only:

```text
b - v
```

but the entry and exit context stays separate.

Benefits:

```text
good compression of repeated chunks
does not create cross-products by default
keeps exact raw paths recoverable
best default for memory compression
```

Cost:

```text
less compression than global merge
more Ea nodes
needs boundary bookkeeping
```

Accuracy:

```text
high for exact path memory
medium/high compression
```

Use when:

```text
we want exact observed paths to remain exact
we compress repeated chunks but avoid invented futures
```

### Policy 3: Merge With Boundary Links

Merge the repeated node/subpath globally, but also add extra boundary links that
remember which outer contexts were observed.

Example:

```text
a - b - v - c
u - b - v - l
```

can store:

```text
Ea_bv -T-> b
Ea_bv -T-> v
a -Ctx-> c
u -Ctx-> l
```

or more explicitly:

```text
context_1: a -> Ea_bv -> c
context_2: u -> Ea_bv -> l
```

Benefits:

```text
more compression than policy 2
can support exact mode and loose mode
keeps evidence for observed boundaries
```

Cost:

```text
most complex
needs two search modes: exact boundary-respecting and loose generator
can confuse visualization
```

Accuracy:

```text
high if boundary links are enforced
low/loose if boundary links are ignored
```

Use when:

```text
we need both exact replay and generalized generation
we want one graph to serve memory and policy search
```

### Comparison

```text
Policy 1 global merge:
  compression: best
  exactness: worst
  risk: creates false paths

Policy 2 context-preserving Ea:
  compression: good
  exactness: best
  risk: more structure

Policy 3 boundary links:
  compression: very good
  exactness: configurable
  risk: most complicated
```

Recommended default:

```text
Policy 2 first.
```

Then add Policy 3 only when we need one compressed graph to answer both exact
membership and generalized family generation.

## Short Programming Plan

Add a small compression pipeline:

```python
extract_memory_line(json_nodes, json_edges, limit=100)
find_repeated_nodes(paths, key=("type", "label"))
find_repeated_subpaths(paths, min_len=2)
compress_by_policy(paths, policy="context_subpath")
verify_exact_membership(raw_paths, compressed_graph)
```

For the first 100 memory nodes:

```text
1. Build the exact line:
   act -> obs
          -> rew
          -> done -> act -> obs ...

2. Detect repeated leaf nodes:
   rew:0
   done:False

3. Detect repeated chunks:
   rew:0 -> done:False
   obs -> rew:0
   obs -> done:False

4. Under Policy 2, replace repeated chunks by Ea nodes without merging the
   surrounding path contexts.

5. Run DFS/membership:
   every original path segment must still exist in the compressed graph.
```

Function names:

```python
compress_repeated_nodes(graph, policy="global" | "context_subpath" | "boundary_links")
compress_repeated_subpaths(graph, policy="context_subpath")
path_exists_exact(compressed_graph, raw_path)
path_exists_loose(compressed_graph, raw_path)
```

The exact checker should respect context/boundary links. The loose checker may
ignore them and allow generalized paths.

## Accuracy And Compression Benefits

For JSON memory:

```text
rew:0 and done:False repeat heavily.
```

Policy 1 will collapse these to very few nodes, but it may join unrelated
episodes.

Policy 2 will compress repeated local chunks like:

```text
obs -> rew:0
obs -> done:False
```

while preserving the outer act/obs/done/next_action line. This should keep
accuracy close to exact replay.

Policy 3 can additionally remember:

```text
which act led to which obs
which done led to which next act
which terminal reset led to which next game
```

and choose at search time whether to enforce or ignore those links.

The practical rule:

```text
If we are building memory compression, use Policy 2.
If we are building a generator/model, use Policy 1 or Policy 3 loose mode.
If we need both, use Policy 3 with explicit exact/loose search modes.
```
