# Step 2: Objects And Equalities Via Pointer Agents

This file extends `instruction.md` (Map Of Steps → step 2, and the
"Agents And Transport" section) with concrete patterns, equality rules,
construction functions, and tests. Everything below is built from the same
pointer-agent logic used in Step 1: nothing new in the kernel, only a new
specialisation and a new atom vocabulary.

## Goal

Step 1 produced:

```text
PA  pointer-walks $X<loop> -> memory_graph that IS the $Etr template
SA  substitutes act_0..3 into $Etr positions
EA  walks act-graph against env -> standard memory:
    act -> obs -> rew -> done
```

Step 2 builds **equality objects** over EA's memory_graph (and optionally over
PA's structure). Each object carries:

```text
pattern       $Ep template (graph)
rule          what is asserted equal under this pattern
witnesses     $Ea aggregations of concrete matches in the observed graph
stats         coverage, support, mistakes, entropy_before, entropy_after,
              entropy_reduction
```

An object is **useful** when `entropy_reduction > 0` on the obs / rew / done
distribution. Useless objects are kept as evidence but ranked low.

## Equality Agent (EqA)

Reuses the Agent shape from `instruction.md`. Specialisation:

```text
action_graph     class of valid walks over a pattern+observed pair
memory_graph     two regions:
                   region pattern   the equality template ($Ep)
                   region observed  the graph being matched against
memory_pointers  pattern_pointer, observed_pointer (move/stay independently)
vision           depth-2 around each pointer
second track     concrete (pattern-walk, observed-walk, witness store) for replay
```

Atom vocabulary — small and shared across ALL five examples; pattern shape
carries the variation:

```text
move_pattern_pointer     traverse pattern 1- or 2-hop
move_observed_pointer    traverse observed 1- or 2-hop
match_step               compare current pattern + observed nodes;
                         compatible if label / type / wildcard bind agree
bind_wildcard            bind $X (or $X1, $N, ...) at pattern_pointer
                         to current observed node / value
record_witness           commit current match as $Ea witness
                         (with all binds preserved as Bind edges)
record_mistake           declare mismatch (extra / missing / contradictory);
                         kept as evidence in a separate sub-region
emit_stats               compute coverage / support / mistakes / entropy
                         from the witness store
```

Termination: family-class count semantics on pattern edges, same as PA.
EqA stops when no traversable atom remains.

## Five Concrete Equality Examples

### Example 1 — `two-loops-equal`

Rule: nodes with the same number of self-loops are equal.

Pattern ($Ep):

```text
p:x  ($X)
p:en (En, loop=True, count_mode="=", count_bound=n)
p:x -N(role=loop)-> p:en -N(role=return)-> p:x
```

Construction:

```python
def make_n_loops_pattern(n: int) -> dict:
    return {
        "pattern_nodes": [
            {"id": "p:x",  "label": "$X", "type": "$X"},
            {"id": "p:en", "label": "En", "type": "En",
             "loop": True, "count_mode": "=", "count_bound": n},
        ],
        "pattern_edges": [
            {"from": "p:x",  "to": "p:en", "type": "N", "role": "loop"},
            {"from": "p:en", "to": "p:x",  "type": "N", "role": "return"},
        ],
    }
```

EqA run (atom sequence on each observed node):

```text
move_observed_pointer  -> candidate node
match_step             -> count outgoing self-loops at observed_pointer
                          (degenerate match: pattern is one $X with a count)
if loop_count == n:  record_witness
else:                record_mistake
```

Witness shape: `{node_id, loop_count, equality_class: "n_loops=2"}`.
Equivalence: all witnesses are equal under this rule, regardless of label.

### Example 2 — `same-loops-neighbor`

Rule: acts that move from an n-loop node to another n-loop node are equal
(for any n shared across the endpoints).

Pattern ($Ep):

```text
p:x1 ($X1) -- with self-loop, count bound to $N
p:x2 ($X2) -- with self-loop, count bound to $N
p:act -- act node
p:x1 -N(role=act)-> p:act -N(role=act_target)-> p:x2
p:x1 -Bind(role=loop_count)-> p:n
p:x2 -Bind(role=loop_count)-> p:n
```

`p:n` is a count variable; both $X1 and $X2 reference it. The pattern matches
only when both endpoints have the SAME loop count, whatever that count is.

Construction:

```python
def make_same_loops_neighbor_pattern() -> dict:
    # nodes for p:x1, p:x2, p:n, p:act, plus En nodes for the two loops
    # edges: act traversal, Bind edges to the shared count variable
    ...
```

EqA atom sequence:

```text
move_observed_pointer  -> candidate node A
bind_wildcard $X1=A, $N=loop_count(A)
move_observed_pointer  -> follow act edge to B
match_step             -> loop_count(B) must equal $N
if match: record_witness  ({src:A, act, dst:B, n:$N, class:"act_preserves_loop_count"})
else:     record_mistake
```

Equivalence: two acts (act_i, act_j) belong to this class if both produced a
witness with the same value of $N — they preserve the loop-count invariant.

### Example 3 — `if` (subgraph IS the condition)

There is no `if` atom, no `p:if` dispatch node, no branching dispatcher.
The pattern is just a small subgraph; matching the subgraph in observed
memory IS the conditional. "If pointer is at `obs1` and takes `act1`, then
the next observation is `obs2`" is literally the three-node pattern
`obs1 -N(act1)-> obs2`.

Pattern ($Ep):

```text
p:obs_in  -N(role=act, label=act_k)-> p:obs_out
   p:obs_in, p:obs_out are obs-typed; may be exact labels or wildcards ($X)
```

Construction:

```python
def make_if_pattern(obs_in, act, obs_out) -> dict:
    return {
        "pattern_nodes": [
            {"id": "p:obs_in",  "label": obs_in,  "type": "obs"},
            {"id": "p:obs_out", "label": obs_out, "type": "obs"},
        ],
        "pattern_edges": [
            {"from": "p:obs_in", "to": "p:obs_out",
             "type": "N", "role": "act", "label": act},
        ],
    }
```

EqA atom sequence — same atoms as Examples 1 and 2:

```text
move_observed_pointer -> candidate obs node
match_step against p:obs_in   (label or wildcard)
move both pointers along the act edge
match_step against p:obs_out
if both match: record_witness  ({obs_in, act, obs_out})
```

Witness: each match is one observed transition the rule predicts. The
"conditional" character is structural — the rule fires exactly where its
subgraph is present.

### Example 4 — `multiple-if` (three structural variants)

All three variants are pure subgraph patterns. EqA needs no extra atoms; the
**shape of the pattern** decides OR vs AND.

**(a) OR-grid.** A set of independent condition subgraphs, gathered under one
`$Ea_or` aggregation by T edges. Any single sub-pattern matching is a hit.

```text
$Ea_or
   -T-> cond_1   (obs_a -act_i-> obs_b)
   -T-> cond_2   (obs_c -act_j-> obs_d)
   -T-> cond_n   ...
```

EqA: for each T-child of `$Ea_or`, run the Example-3 atoms; record one
witness per matching child. Multiple children may match — that is fine; each
witness records which child fired.

**(b) AND-sequence.** Conditions chained in observed walk order. All links
must match together as a connected walk; if any link is missing, no witness.

```text
(obs1 -act1-> obs2) -N-> (obs2 -act2-> obs3) -N-> (obs3 -act3-> obs4) ...
```

EqA: walk the chain with both pointers in lockstep; `match_step` at every
node; abort the walk on first mismatch. A witness is emitted only when the
full chain matches.

**(c) AND-$Ea-aggregate.** All conditions gathered under one `$Ea` by T
edges; an outgoing `N` edge from that `$Ea` to a `next` aggregation means
"if **every** condition under `$Ea_source` exists somewhere in observed,
then `$Ea_next` becomes applicable / fires".

```text
$Ea_source
   -T-> cond_1
   -T-> cond_2
   -T-> cond_n
$Ea_source -N(role=next)-> $Ea_next
```

EqA: independently match each T-child against observed (Example-3 atoms
per child). If every T-child produced at least one witness, emit a
`$Ea_source` witness AND a `$Ea_next` activation witness. If any T-child
has no match, no `$Ea_source` witness — `$Ea_next` is not activated.

Construction:

```python
def make_multiple_if_pattern(
    conditions: list[dict],
    *,
    mode: str,            # "or" | "and_sequence" | "and_ea"
    next_ea: dict | None = None,   # used only by mode="and_ea"
) -> dict:
    ...
```

Difference is only in `mode`; the underlying matching uses the same EqA
atoms. The pattern shape (T-grid vs N-chain vs $Ea + next) carries the
OR / AND-sequence / AND-aggregate semantics.

### Example 5 — `not` (no repeated nodes)

Rule: a `$X<loop>` walk belongs to the "no-repeat" class iff no two
positions bind to the same observed node.

Pattern ($Ep):

```text
$X<loop>  with a constraint node
p:no_repeat -T-> p:x  (constraint: every bind of $X must produce
                       a distinct observed node)
```

Construction:

```python
def make_no_repeat_pattern(max_steps: int) -> dict:
    # $X loop pattern + p:no_repeat constraint node T-attached to p:x
    ...
```

EqA atom sequence (during a walk over the loop pattern):

```text
each bind_wildcard $X = observed_node
  check observed_node against the set of prior binds for $X
  if collision:  record_mistake; abort walk
  else:          continue
walk completes without collision: record_witness
```

Witness shape:
`{path: [observed_node_ids], length, equality_class: "no_repeat"}`.

Equivalence: two paths are equal under this rule iff both are no-repeat
of the same length; bridges chains of distinct nodes across different label
sets.

## Quantifiers And Aggregators On `$Ea`

`$Ea` is an aggregation / path family. Marks make its acceptance rule
graph-visible. The marks are themselves **patterns**, never attribute
fields, because **all is path**: every "loop", "length", "count", or
"min/max" check is realised as an **isomorphism** — a path of equality
witnesses — between a small pattern and a candidate.

A loop is not an attribute; it is the subgraph pattern
`$X -N-> $X` (an `$X<loop>`-class instance of the smallest kind). Saying
"this node has a loop" is shorthand for: an isomorphism exists between the
loop pattern and a subgraph at that node.

A length / count is not a number; it is the chain pattern
`$Y_1 -N-> $Y_2 -N-> ... -N-> $Y_n`. Saying "length n" is shorthand for:
an isomorphism exists between the n-chain pattern and the candidate.

Isomorphism is a path between two objects (pattern and entity); all the
quantifier / aggregator machinery below is just isomorphism witnesses.

Structural quantifiers (same shape as Example 4):

```text
$Ea_all     universal: every T-child member produces a witness
$Ea_exist   existential: at least one T-child member produces a witness
$Ea_not     negation: the T-child member produces NO witness
```

Relation to Example 4:

```text
$Ea_or       in Example 4(a) is just $Ea_exist  (same shape, renamed)
$Ea_source   in Example 4(c) is just $Ea_all    (same shape, renamed)
```

Numeric / aggregate marks are NOT attribute bounds. They are isomorphism
checks between two graphs: the **witness `$Ea`** on one side, a **numeric
chain pattern `N_n`** on the other.

```text
N_n:  $Y_1 -N-> $Y_2 -N-> ... -N-> $Y_n          (the number n, as a chain)
```

Comparisons reduce to direction of the asserted isomorphism:

```text
"at least n"   N_n -> $Ea_witnesses        (n-chain embeds into the witness set)
"at most n"    $Ea_witnesses -> N_n        (witness set embeds into the n-chain)
"exactly n"    both directions             (bijective isomorphism)
```

Both sides are `$X<loop>`-class graphs; the comparison runs through the same
EqA `match_step` atoms — nothing special about numbers. The atom vocabulary
does not grow.

### Example 6 — "path where at least two loops exist"

Step 1 — the **loop pattern** `LP` (a single node with a self-loop):

```text
LP:  $X -N(role=loop)-> $X
```

Step 2 — collect LP-witnesses in the candidate path. For each subgraph that
admits an isomorphism with `LP`, record a member of `$Ea_loops` (chained in
observed-walk order).

Step 3 — the **numeric pattern** `N_2` (the number "2", as a 2-chain):

```text
N_2:  $Y_1 -N-> $Y_2
```

Step 4 — try the isomorphism `N_2 -> $Ea_loops`. If a witness path exists
(i.e., `N_2` embeds into the loop set), the candidate path has at least two
loops; `record_witness` on the path.

Construction (returns the two patterns and the asserted isomorphism
direction; no attribute fields):

```python
def make_at_least_n_loops_pattern(n: int) -> dict:
    return {
        "loop_pattern": LP_pattern(),
        "numeric_pattern": chain_pattern(n),
        "isomorphism_direction": "numeric_into_witnesses",
    }
```

EqA atoms unchanged. Two passes of the same atoms — one to gather the LP
witnesses, one to check `N_n` embeds.

### Example 7 — "no obs3 in the path"

(Unchanged — purely structural negation, no numeric aggregator.)

Pattern:

```text
$Ea_path -T-> $Ea_not -T-> p:obs3
```

`$Ea_not` over `p:obs3` asserts: no member of `$Ea_path` matches the
forbidden subgraph. Absence of a witness IS the `$Ea_not` witness.

### Example 8 — path length as isomorphism with a chain

"Length n" is an isomorphism check between the candidate path and the chain
pattern `L_n`:

```text
L_n:  $X_1 -N-> $X_2 -N-> ... -N-> $X_n
```

```text
"length >= n"   L_n -> path        (the n-chain embeds into the path)
"length <= n"   path -> L_n        (the path embeds into the n-chain)
"length = n"    both directions    (isomorphism is bijective)
```

Construction returns just the chain pattern and the asserted direction:

```python
def make_path_length_pattern(n: int, direction: str) -> dict:
    # direction in {"chain_into_path", "path_into_chain", "bijection"}
    return {
        "chain_pattern": chain_pattern(n),
        "isomorphism_direction": direction,
    }
```

### Composition

All marks compose under `$Ea_all` / `$Ea_exist` as before. Numeric, length,
and loop-count checks all reduce to isomorphism witnesses, so they slot into
composition identically — no new atoms, no special numeric path.

```text
"path with at least 2 loops AND no obs3"
  = $Ea_all
       -T-> Example 6   (LP plus N_2 embedding)
       -T-> Example 7   ($Ea_not on obs3)

"exists a path of length >= 5 that contains obs1"
  = $Ea_exist
       -T-> $Ea_all
              -T-> Example 8  (L_5 -> path)
              -T-> $Ea_path containing p:obs1 (Example 4(c)-style)
```

Stats (`coverage / support / mistakes / entropy_*`) are computed the same
way regardless of which marks fired; the mark only decides WHEN a witness
fires, not WHAT a witness records. Because the marks are isomorphism
checks, the stats themselves can in principle be defined the same way —
by isomorphism with a target distribution pattern — once the entropy model
is in place.

## Statistics

Computed by `emit_stats` over the witness store and the mistake store:

```text
coverage           witnesses / candidate_attempts
support            count of witnesses
mistakes           count of record_mistake atoms
entropy_before     H(obs | act) under the prior model
entropy_after      H(obs | act, this_equality) under the conditioned model
entropy_reduction  entropy_before - entropy_after
```

Library policy: keep all objects as evidence; rank by `entropy_reduction`;
prefer objects with high support and few mistakes.

## Tests

Per equality (A–E):

```text
A  construct pattern; assert structural counts
   (pattern node count, pattern edge count, En count bounds, Bind count)
B  run EqA over a fixed seeded EA memory_graph;
   assert witness count == hand-counted ground truth
C  parameter sensitivity:
   change one parameter (n = 2 -> 3) and assert support moves the
   expected direction
D  reproducibility:
   same (pattern, observed_graph, seed) -> equal witness set + equal stats
E  composition:
   chain Example 3 (if) with Example 1 (two-loops);
   assert composed stats are consistent with each sub-equality
```

Cross-equality (F–G):

```text
F  coverage union:
   coverage(A or B) >= max(coverage(A), coverage(B))
G  entropy-reduction monotonicity:
   applying useful equalities in succession is monotone non-decreasing in
   cumulative entropy_reduction
```

## Open Questions Before Coding Step 2

```text
1  Does EqA observe PA's $X graph, EA's memory_graph, or both?
   Likely EA's memory_graph (env data is what we want to compress).
2  Single atom vocabulary for all 5 examples, or example-specific atoms?
   Proposed: single vocabulary; patterns carry the variation.
3  Witness store: in EqA's memory_graph as $Ea aggregations under T edges,
   or in a separate side-graph?
4  Entropy prior model: uniform over observed events, or empirical from
   PA / SA / EA runs?
5  Should `if` / `multiple-if` policies (first / all / best) be selectable
   per-pattern or globally?
```
