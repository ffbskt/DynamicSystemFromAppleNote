# Project_DS Readme Examples

This folder keeps the long explanation beside executable examples and tests.
The core package stays small; the examples show how each graph object behaves.

Every semantic rule and transformation concept should have:

```text
one explanation here
one executable example in examples/
one test in tests/
one visualisation helper or rendered example when layout matters
```

Visualisation helpers live in [`visualisation/`](visualisation/). Transformation
concepts use a square `$Etr` neighborhood layout so input, pattern, transform,
and output regions stay visually separate.

## Core Idea

We work with graphs as input and graphs as output. A function should read a
graph, add structure, and return or edit a graph. Pattern matching, aggregation,
and transformation are all graph operations.

## Main Types

We have these node types:

```text
node   ordinary data node
$Ep    stored pattern container
$Ea    aggregation/matched subgraph container
$Etr   transform-template container
En     edge/loop instruction node used in examples
```

Edge types:

```text
N    semantic graph edge
T    containment/aggregation edge
M    match/materialization edge
Tr   transformation edge
O    output edge from $Etr to output $Ea
```

## Ordinary `node`

We have ordinary `node` values for concrete data, for example observations,
actions, rewards, or any small object. See
[`ordinary_node_example`](examples/node_type_examples.py).

We use it when we need actual memory/entity content before any compression.
It gives us clear information about what happened, without assuming an
abstraction too early.

## `$Ep` Pattern Container

We have `$Ep` for stored patterns, like one copied node or a copied path. See
[`aggregation_pattern_example`](examples/node_type_examples.py).

We use `$Ep` when many concrete nodes or paths should point to the same pattern.
It helps compress repeated structure and removes ambiguity about which copied
pattern node is the reference object.

Example shape:

```text
$Ep -T-> copied pattern node
```

## `$Ea` Aggregation Container

We have `$Ea` for one concrete aggregation/match. See
[`aggregation_pattern_example`](examples/node_type_examples.py).

We use `$Ea` when we need to say: these concrete nodes are one path/object
instance. A single node can be a path too; a loop can also be represented as
identity/repetition over the aggregated path. `$Ea` gives us a clear witness
for "this exact occurrence matched this pattern".

Example shape:

```text
concrete node -T-> $Ea
$Ea          -T-> $Ep
concrete node -M-> copied pattern node
```

## `$Etr` Transform Template

We have `$Etr` for transform output templates. See
[`transform_template_example`](examples/node_type_examples.py).

We use `$Etr` when a matched pattern should materialize new graph nodes. This is
the transfer operation: matched current nodes connect to pattern nodes, pattern
nodes connect to transform nodes, and transform nodes materialize final output.

Example shape:

```text
current node -M-> pattern node -Tr-> transform node -M-> final node
```

## `En` Loop Options

`En` is example-only here. It is not added to the core searcher yet. See
[`all_loop_options`](examples/en_loop_examples.py) and
[`build_en_loop_pattern`](examples/en_loop_examples.py).

We use `En` when an edge in a pattern is not just one direct edge, but an
instruction for how many links can be consumed and in which direction.

Loop option fields:

```text
loop=True/False
max_num=0, n, all, <n, =n, >n
connection_type=children, parents, links
```

Meaning:

```text
children   outgoing edges from the current node
parents    incoming edges to the current node
links      both incoming and outgoing neighbors
all        all available links
n          at most n links
0          no links
<n         fewer than n links
=n         exactly n links, otherwise mark missing/excess as mistakes
>n         more than n links, otherwise mark missing as mistakes
loop=True  repeated links are intended and do not reduce score
loop=False repeated/excess links become mistakes and reduce score
```

Example shape:

```text
$X -N-> En -N-> $X1
En -N-> max_num
En -N-> connection_type
En -N-> loop
```

## Action Families

We have action graph families from `$X<>` templates. See
[`action_family_run_example`](examples/action_family_examples.py).

We use this when we need a family of possible agent policies before the agent is
smart. Each `$X` becomes one action option, then `run_action_graph` writes the
standard memory graph.

Standard memory event:

```text
previous obs -N(role=next_action)-> act
act          -N(role=act_obs)->     obs
obs          -N(role=obs_rew)->     rew
rew          -N(role=rew_done)->    done
```

There is no direct `obs -> done` edge. `done` stays below reward.

## Run Example Tests

```bash
cd /Users/mushroom/Documents/Codex/Project_DS
python3 -m unittest discover -s Readme_examples/tests
```
