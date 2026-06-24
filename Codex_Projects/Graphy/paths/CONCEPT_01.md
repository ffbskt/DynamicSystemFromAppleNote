# CONCEPT 01: Path Families, Transport, And Compression

This document summarizes the path-family attempts in `paths/`, why they became
complex, and how they connect to HoTT, compiler optimization, and graph
supernode finding.

The current lesson is simple:

```text
Path compression is not one algorithm.
It is a language of graph transformations controlled by policies.
```

Graphy should keep the core small:

```text
nodes with label/type
aggregations with type="$Ea" and stype
edge-nodes En
count/bound nodes
ordinary T/N/M/Bind links
policies as graph-visible objects
```

Everything else should be built from gluing, matching, aggregation, and
transformation.

## 1. Why Paths Became The Base Entity

The first idea was to compress graphs by finding repeated subgraphs. That
quickly becomes path work, because most useful memory graphs are made of
routes:

```text
act -> obs
       -> rew
       -> done -> next act -> obs ...
```

A graph can have many edges, but an agent experiences a path through it.
Compression therefore needs to answer:

```text
Which paths are possible?
Which paths were observed?
Which paths are equal under a policy?
Which parts of a path can be replaced by an aggregation?
Which family generates this path?
```

So the main object is not only a node or an edge. It is a family of paths.

## 2. Attempt 1: Marker-Heavy Explicit Paths

The first design made path order explicit:

```text
$Ea_path -Step-> $PathStep(order=i) -StepNode-> concrete node
```

It also used:

```text
Src
Tgt
Body
Norm
Color
FamilyPattern
```

This was useful for thinking like HoTT:

```text
path has source and target
inverse reverses a path
composition joins paths
normal form gives a canonical representative
color links equal paths to canonical
```

But it produced too many marker nodes. The pictures became noisy and the code
was too early, too abstract.

Conclusion:

```text
Keep this as a possible proof-object layer later.
Do not use it as the first implementation layer.
```

## 3. Attempt 2: Edge-Nodes And Count Nodes

The simpler current representation is:

```text
source_node -N-> En -N-> target_node
En -N-> count
```

where:

```text
En      edge-node / transition object
count   bound or multiplicity object
$Ea     aggregation / family container
T       containment/glue
N       ordinary transition
```

Important rule:

```text
Every usable En should have a count node.
```

The count can be:

```text
<3
2
inf
```

If many `En` nodes share the same count, they should point to the same count
node. Do not create duplicated count nodes unless the count nodes intentionally
mean different evidence.

This representation is small and visible:

```text
$Ea_actions -T-> a1,a2,a3,a4
a1 -N-> En -N-> a2
En -N-> count(<3)
```

It is close to a finite-state generator.

## 4. Attempt 3: Composition And `down_path`

Composition can be represented at two levels.

High level:

```text
Ea_left -N-> En_bridge -N-> Ea_right
En_bridge -N-> count(2)
```

Lowered level:

```text
a1 -N-> En -N-> a3
a1 -N-> En -N-> a4
a2 -N-> En -N-> a3
a2 -N-> En -N-> a4
```

`down_path` lowers a high-level `Ea -> En -> Ea` relation into concrete
node-to-node `En` bridges.

This showed the key tension:

```text
high-level graph = compact, policy-rich
lowered graph    = executable by DFS/random expansion
```

Both are needed.

## 5. Attempt 4: First 100 Memory Nodes

The first 100 memory nodes from `collorizing/last_run.json` are not separate
`act->obs` windows. They are one memory line:

```text
act -> obs
       -> rew
       -> done -> act -> obs ...
```

There are also hanging branches:

```text
obs -> rew
obs -> done
done -> next_action
```

A source-to-target path from node 1 to node 100 should ignore dead-end hanging
branches if those branches cannot reach the target.

This led to a reachability filter in expansion:

```text
when sampling or DFS, use only En transitions whose next node can still reach trg
```

That keeps `rew` in the graph, but avoids sampling a completed path into a dead
end.

## 6. Two Compression Policies Implemented

### Policy 1: Global Merge

Merge repeated semantic nodes by:

```text
(type, label)
```

Example:

```text
all done:False nodes become one done:False node
all rew:0.0 nodes become one rew:0.0 node
```

Benefits:

```text
very high compression
small graph
good for loose generator behavior
```

Problem:

```text
creates shortcuts and false paths
```

In the first 100 memory nodes, the target is a `done:False`. If all
`done:False` nodes are merged, then the generator can stop at the first
`done:False`, not the actual 100th node.

This is not a bug. It is the meaning of global merge.

### Policy 2: Context Subpath

Keep the exact concrete line, but add repeated-value and repeated-pair
aggregations:

```text
Ea_value_done_False
Ea_pair_obs_done_false
Ea_pair_obs_rew_zero
```

The original nodes remain separate:

```text
m:3 done:False
m:7 done:False
m:11 done:False
```

but an `Ea` says they are the same repeated value or repeated structure.

Benefits:

```text
keeps exact path replay
adds compression evidence
does not invent future paths by default
```

Problem:

```text
less compressed than global merge
requires an extra generation policy if we want to use Ea groups to create new paths
```

This is the best default for memory compression.

## 7. Attempt 5: Transport

Transport is not a special loop primitive. It is a transformation creator.

Input:

```text
initial pattern matches
transfer structure
binding policy
generation policy
```

Example initial structure:

```text
a1,a2,a3,a4
Ep($X, action)
a_i -M-> $X
```

Transfer structure:

```text
$X -N-> En -N-> $X
En -N-> count(<3)
```

Binding policy:

```text
deterministic_first
deterministic_all
random_n
```

Generation policy:

```text
all_edges
self_only
no_self
```

If:

```text
$X = [a1,a2]
generation = all_edges
```

then output is:

```text
a1 -> En -> a1
a1 -> En -> a2
a2 -> En -> a1
a2 -> En -> a2
```

This is transport in Graphy:

```text
move an abstract structure over variables onto concrete matched nodes
```

It is implemented as graph construction, not hidden logic.

## 8. Logic Operators

The family language needs operators:

```text
ALL
AND
OR
MINUS later
COMPOSE later
EXPAND
COMPRESS
```

Current implemented helpers:

```text
ALL(items)
AND(groups)
OR(groups)
```

Meaning:

```text
ALL = use every matched object
OR  = union alternatives
AND = common alternatives
```

These are not only set operations. They are also instructions for how a graph
transformation should select inputs.

## 9. HoTT Connection

HoTT has:

```text
type
term
path/equality proof
transport
composition
inverse/symmetry
forall
exists
unique
```

Graphy analogs:

```text
HoTT type/family        Graphy $Ea_family
term/witness            concrete path generated by family
path/equality proof     Eq/Ea aggregation under policy
transport               move transfer structure through match/alignment
composition             concatenate or bridge families
inverse/symmetry        reverse proof/path, if policy allows
forall                  ALL over generated/matched members
exists                  witness path + proof aggregation
unique                  canonical representative + all witnesses equal to it
```

Important difference:

```text
HoTT transport assumes an equality proof.
Graphy transport often starts with matching/alignment and builds evidence.
```

HoTT is proof-first:

```text
p : x = y
transport P p : P(x) -> P(y)
```

Graphy is construction-first:

```text
match current nodes to pattern variables
bind variables by policy
materialize transfer structure
store trace/evidence as graph
```

So Graphy transport is closer to:

```text
transport by discovered alignment
```

not pure HoTT transport. The graph must remember the policy, otherwise the
proof is not reproducible.

## 10. Compiler Optimization Connection

The path-family work looks very much like compiler optimization.

### Common Subexpression Elimination

Repeated subpaths:

```text
obs -> rew:0
obs -> done:False
```

are like common expressions. We can replace them by an `Ea` supernode:

```text
Ea_pair_obs_rew_zero
Ea_pair_obs_done_false
```

### Basic Blocks

A chain with single entry and single exit:

```text
a -> b -> c -> d
```

can be a basic block / supernode. This is very close to path compression.

### Control Flow Graphs

Path families are like control-flow graphs:

```text
nodes = states / operations
En    = control transitions
count = loop bound
```

`expand_path_dfs` is like enumerating bounded execution traces.

### Loop Detection

Compiler loop optimization finds:

```text
back edges
natural loops
induction variables
loop bounds
```

Graphy loop compression finds:

```text
repeated path body
count node
loop family
transported self-edge
```

But Graphy should not hardcode a loop primitive too early. A loop can be built
from:

```text
$X -> En -> $X
```

plus policy and count.

### SSA And Phi Nodes

When paths merge:

```text
a -> b
u -> b
```

the shared `b` is like a merge point. Compiler SSA uses phi nodes to remember
which value came from which branch. Graphy needs something similar if we want
both compression and exact replay.

This is policy 3 from the README:

```text
merge globally but keep boundary/context links
```

That is Graphy's phi-like option.

## 11. Graph Supernodes Connection

There is/was neighboring work in this project around graph supernode finding.
This path-family work should connect to it directly.

A supernode is an aggregation:

```text
Ea_supernode -T-> internal nodes
```

Path compression asks:

```text
which repeated path chunk should become an Ea?
```

Supernode finding asks:

```text
which graph region should become an Ea?
```

They are the same problem at different angles.

Candidate supernode rules:

```text
1. repeated exact subpath
2. repeated typed pattern
3. single-entry single-exit region
4. high-frequency region
5. behavior-equivalent region
6. policy-equivalent family
```

The path folder can become the path-specific front end. The supernode branch
can become the general region-finding backend.

Shared output:

```text
Ea with stype="$Ea_supernode" or "$Ea_path_family"
T edges to members
policy node
count/evidence nodes
optional transformation trace
```

## 12. Current Code Map

`path_graph.py`:

```text
expand_path
expand_path_dfs
down_path
build_memory_family
build_sequence_family
family_stats
loop_stats
```

`logic.py`:

```text
ALL
AND
OR
```

`policys.py`:

```text
BindingPolicy
GenerationPolicy
deterministic_first_policy
deterministic_all_policy
random_n_policy
all_edges_policy
self_only_policy
no_self_policy
bind_variables
generate_pairs
```

`Transport.py`:

```text
build_action_pattern_graph
all_matches
build_loop_transfer_structure
build_two_node_cycle_transfer_structure
apply_transport
build_binding_graph
materialize_transport
```

`transport.md`:

```text
design note for transport as graph transformation
```

`test_transport_example.py`:

```text
editable example that writes init, transfer, binding, and result PNGs
```

## 13. Invariants We Should Keep

```text
1. Every executable En has a count node.
2. Identical count nodes should be shared unless separate evidence matters.
3. Policy must be explicit or reconstructable.
4. Generation output should be reproducible from inputs + policy.
5. Exact memory compression must not invent paths unless policy says loose.
6. Loose generators must be labeled as loose.
7. Ea means aggregation; stype explains role.
8. Use T/N/M/Bind links before inventing new edge types.
```

## 14. What Is Too Complex Right Now

Too much complexity appears when we mix these levels without labels:

```text
exact path replay
loose family generation
canonical equality
transport/prediction
supernode compression
visual debugging
HoTT proof language
```

They are related, but they are not the same operation.

The fix is not to delete the ideas. The fix is to force every construction to
say which mode it is in:

```text
exact
loose
policy-equal
canonical
debug
proof
generator
```

## 15. Recommended Next Step

Do not add another abstract proof layer yet.

Implement one concrete loop:

```text
pattern matches actions
transport $X->En->$X
deterministic_all policy
all_edges generation
expand_path_dfs verifies generated paths
```

Then implement the two-node cycle:

```text
$X1 -> $X2 -> $X1
```

with three policy outputs:

```text
first pair
all pair bindings
no-self/all-cross bindings
```

After that, connect to memory compression:

```text
first 100 memory nodes
context_subpath compression
supernode candidates
transport/generation as optional loose model
```

That is enough structure to test the philosophy without drowning in it.
