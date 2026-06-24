# Transport In Path Families

Transport is not a special loop primitive. In Graphy, transport is an operation
that creates a transformation by gluing a transfer structure onto matched nodes
from an input pattern.

The philosophy:

```text
pattern/search/glue first
transport structure second
policy chooses how to instantiate
generation policy chooses which resulting edges exist
```

So a loop is only one possible transported structure.

## Main Picture

Initial structure:

```text
a1
a2
a3
a4
```

Pattern:

```text
$Ep_action
  matches all action nodes
```

Glue:

```text
a1 -M-> $X
a2 -M-> $X
a3 -M-> $X
a4 -M-> $X
```

Transfer structure:

```text
$X -> En -> $X
En -> count / n_max
```

Transport applies the transfer structure to every matched action node according
to policy.

## Needed Functions

```python
all_matches(pattern_ea, graph) -> Ea_all
```

Creates an aggregation of all matched nodes/subgraphs for the pattern.

For now `ALL` means:

```text
use every node in the pattern match result
```

Later:

```text
AND = only nodes/subgraphs that satisfy both structures
OR  = union of alternatives
```

```python
create_transport_structure(name, transfer_graph, src=None, trg=None, n_max=None) -> Ea_transfer
```

Stores the abstract transfer structure. Example:

```text
$X -> En -> $X
En -> count("<3")
src/trg optional
```

```python
create_policy(name, mode, params) -> Policy
```

Policy chooses how abstract variables bind to concrete nodes.

First policy:

```text
random_bind_n:
  choose n random matched nodes
  connect them to $X inside transfer
```

Useful params:

```text
n
seed
allow_self
node_type
label_filter
```

```python
create_generation_policy(name, mode, params) -> Policy
```

Generation policy chooses which instantiated edges are emitted.

First generation policy:

```text
ALL possible edges:
  if $X has bindings [a1, a2],
  emit a1->a1, a1->a2, a2->a1, a2->a2
```

Other later policies:

```text
self_only
no_self
weighted_random
one_step_from_current
bounded_by_count
```

```python
transport(pattern_matches, transfer_ea, policy, generation_policy) -> Ea_transport
```

Core operation. It:

1. Takes matched nodes from the input pattern.
2. Binds transfer variables like `$X` to concrete matched nodes.
3. Replaces `$X` in the transfer structure with each concrete node.
4. Uses generation policy to create concrete `En` edges.
5. Adds count / `n_max` nodes.
6. Stores the output as a new transported family.

```python
materialize_transport(transport_ea) -> nx.DiGraph
```

Builds the concrete output graph.

```python
transport_trace(transport_ea) -> list[Step]
```

Debug/proof trace:

```text
$X bound to a1
$X bound to a2
created a1 loop
created a1 -> a2
created a2 -> a1
created a2 loop
```

## Step By Step Example: One Variable Loop

Input matched actions:

```text
a1, a2, a3, a4
```

Transfer structure:

```text
$X -> En -> $X
En -> count("<3")
```

Policy:

```text
random_bind_n(n=2, seed=...)
```

Suppose policy chooses:

```text
$X queue = [a1, a2]
```

Generation policy:

```text
ALL possible edges
```

Execution:

```text
replace $X with a1
  create a1 -> En -> a1

because a2 is also in the $X queue
  create a1 -> En -> a2

replace $X with a2
  create a2 -> En -> a1
  create a2 -> En -> a2
```

Final output:

```text
a1 -> En -> a1
a1 -> En -> a2
a2 -> En -> a1
a2 -> En -> a2
En nodes -> count("<3")
```

If generation policy is `self_only`, output would be only:

```text
a1 -> En -> a1
a2 -> En -> a2
```

This matches the idea in the sketch: a1 gets a loop, a2 gets a loop, and with
ALL generation we also get cross edges between selected replacements.

## Example Output With Another Policy

Same input:

```text
a1, a2, a3, a4
```

Policy:

```text
random_bind_n(n=3) -> [a1, a3, a4]
```

Generation:

```text
no_self
```

Output:

```text
a1 -> En -> a3
a1 -> En -> a4
a3 -> En -> a1
a3 -> En -> a4
a4 -> En -> a1
a4 -> En -> a3
```

No loops, because `no_self` removes `ai -> ai`.

## Two-Node Cycle Transfer

Transfer structure:

```text
$X1 -> En12 -> $X2
$X2 -> En21 -> $X1
En12 -> count("<3")
En21 -> count("<3")
```

Policy:

```text
random_bind_n(n=2)
```

Suppose:

```text
$X1 = a1
$X2 = a2
```

Output:

```text
a1 -> En12 -> a2
a2 -> En21 -> a1
```

If policy has one-to-many bindings:

```text
$X1 = [a1, a3]
$X2 = [a2, a4]
```

Generation policy `ALL possible edges` gives:

```text
a1 -> a2
a1 -> a4
a3 -> a2
a3 -> a4
a2 -> a1
a2 -> a3
a4 -> a1
a4 -> a3
```

Each concrete edge is represented as:

```text
source -> En -> target
En -> count
```

## Why This Is Transport

Transport takes an abstract structure over variables:

```text
$X -> $X
```

and moves it onto concrete matched nodes:

```text
a1 -> a1
a1 -> a2
a2 -> a1
a2 -> a2
```

In HoTT, transport moves a property along equality. In Graphy, transport moves
a graph structure along a match/alignment. The equality proof is replaced by
matching/gluing evidence:

```text
matched node -M-> pattern variable
transport output -T-> transport proof Ea
policy -T-> transport proof Ea
```

So the proof is not hidden in code. It is a graph object made from:

```text
matches
bindings
policy
generated edges
counts
```

## Correctness Conditions

Transport is valid when:

```text
1. Every transfer variable has at least one binding.
2. Every generated En has a count node.
3. Every concrete generated edge comes from a transfer edge.
4. Generation policy is recorded.
5. The output can be regenerated from transfer structure + bindings + policy.
```

For exact mode, generated output should match only policy-approved edges.

For loose/family mode, output can be broader, but the policy must say so.

## Minimal Data Structures

Use only Graphy structures:

```text
$Ea with stype="$Ea_transport"
$Ea with stype="$Ea_transfer"
$Ea with stype="$Ea_all"
En edge nodes
count nodes
policy nodes
T / N / M links
```

No special loop node is required. A loop is just:

```text
$X -> En -> $X
```

transported onto concrete nodes.
