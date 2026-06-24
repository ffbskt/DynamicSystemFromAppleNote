# A2 General Pattern Gluing Concept

## Understanding

The new idea is to replace the special hard-coded transformation
`lift_type_and_label_to_property_nodes()` with a more general pattern
abstraction system.

Instead of saying:

```text
for every node, create/connect type-node and label-node
```

we say:

```text
find all subgraphs matching a pattern
wrap each matched subgraph with its own E node
connect every E node to one shared aggregation node for that pattern-kind
```

The shape is:

```text
subgraph_1 --T--> E_1 --T--> AggregationNode
subgraph_2 --T--> E_2 --T--> AggregationNode
subgraph_3 --T--> E_3 --T--> AggregationNode
```

`E` means “sum” or “this exact occurrence of a matched subgraph”.

Important: different occurrences get different `E` nodes even if they have the
same type and label. This prevents different repeated subgraphs from being
mixed together too early.

The `AggregationNode` means “all these E nodes belong to the same abstract
pattern class”.

All abstraction edges use:

```text
type = T
```

## Wildcard Pattern

If a pattern node has:

```text
type = $X
label = $X
```

then this means:

```text
match any node type and any node label
```

For this wildcard pattern, all matched nodes belong to one pattern kind. The
actual matched `type` and `label` values do not create different aggregation
nodes at this level.

So the pattern:

```text
type=$X, label=$X
```

means:

```text
all nodes with any type and any label are occurrences of this one pattern
```

## Expected Second-Level Nodes For Current g_space

If we apply the single-node wildcard pattern:

```text
type=$X, label=$X
```

to all nodes in current `g_space`, then the second abstraction level
(`AggregationNode`, reached after two `T` edges) should contain exactly one
aggregation node.

So we should get:

```text
1 AggregationNode
```

All matched original nodes connect to their own occurrence node `E`, and every
`E` connects to the same aggregation node:

```text
node_1 --T--> E_1 --T--> AggregationNode($X,$X)
node_2 --T--> E_2 --T--> AggregationNode($X,$X)
node_3 --T--> E_3 --T--> AggregationNode($X,$X)
...
```

If we apply this after the graph already contains the lifted/g2eng nodes from
the previous experiment, then the selected count was:

```text
EN: 3199
obs: 290
act: 290
rew: 290
done: 290
label: 7
type: 4
```

The total matched nodes are:

```text
3199 + 290 + 290 + 290 + 290 + 7 + 4 = 4370
```

So the wildcard aggregation graph has:

```text
4370 original matched nodes
4370 E occurrence nodes
1 AggregationNode for the pattern ($X,$X)
```

The second level still has only:

```text
1 AggregationNode
```

## Relation To Old lift_type_and_label_to_property_nodes

The old transformation creates two separate abstraction families:

```text
node --T(role=type)--> TypeNode(type)
node --T(role=label)--> LabelNode(label)
TypeNode(type) --T(role=type-label)--> LabelNode(label)
```

For the current graph, that produces:

```text
4 type nodes:
act, done, obs, rew

7 label nodes:
0, 0.0, 1, 2, 4, False, True
```

The new pattern gluing can reproduce the same information only if the matcher
or pattern identity is more specific than the pure wildcard. For example, we
can use patterns whose aggregation key is actual type or actual label:

```text
Pattern A: type=$X, label=*
Pattern B: type=*, label=$X
```

Pattern A groups by actual type:

```text
act
done
obs
rew
```

Pattern B groups by actual label:

```text
0
0.0
1
2
4
False
True
```

Then the second-level aggregation graph contains the same abstract property
objects as the old lifted graph:

```text
4 type aggregations + 7 label aggregations = 11 property aggregations
```

The old `type-label` links can also be reconstructed from the occurrence layer:

```text
original node --T--> E_type --T--> TypeAggregation
original node --T--> E_label --T--> LabelAggregation
```

If one original node participates in both a type aggregation and a label
aggregation, then we know that this type and this label co-occur. Therefore we
can derive:

```text
TypeAggregation --T--> LabelAggregation
```

So the new system is more general:

1. Pure wildcard `(type=$X, label=$X)` gives 1 aggregation node.
2. Separate type and label gluing gives the same second-level property graph as
   `lift_type_and_label_to_property_nodes`.
3. The old special-case lift is therefore one instance of the more general
   `find_pattern -> glue_patterns` mechanism.

## g2eng

`g2eng` turns every edge into an explicit edge-node.

Before:

```text
A --F--> B
```

After:

```text
A --F--> EN --F--> B
```

The new `EN` node has:

```text
type = EN
label = EN
```

The original edge attributes are copied onto both new edges. This makes an edge
usable as a normal graph object that can later be matched by `find_pattern`.

## General del_subg

`del_subg` is the general subgraph-removal transform.

It takes:

```text
graph
pattern_list from find_pattern(...)
```

It finds every matching subgraph. For each matched subgraph:

1. Find every outside node with an edge into the matched subgraph.
2. Find every outside node reached by an edge out of the matched subgraph.
3. Connect every outside predecessor to every outside successor.
4. Remove the matched subgraph nodes.

Example:

```text
A -> B -> C
X -> B -> E
```

If `B` matches the remove pattern, then after removal:

```text
A -> C
A -> E
X -> C
X -> E
```

The same rule works when `B` is not one node but an internal subgraph:

```text
A -> F -> V -> C
X -> F -> V -> E
```

If the pattern matches the internal subgraph `F -> V`, then after removal:

```text
A -> C
A -> E
X -> C
X -> E
```

So ordinary edge-node removal is just a special case:

```text
g2eng(graph)
pattern_list = find_pattern(en_graph, pattern=(type=EN,label=EN), matcher)
del_subg(en_graph, pattern_list)
```

This must reconstruct the original graph, because every `EN` node has exactly
the incoming side and outgoing side of one old edge.

## Replacing The Old Glued Graph

The old `agent.py` glued graph was saved only as a regression fixture. The new
transformation module should not contain a duplicate of that old function.

The replacement idea is:

```text
graph
-> find_pattern(...)
-> glue_patterns(...)
-> optional del_subg(...) for occurrence nodes
-> optional g2eng(...)
```

For the regression test, we compare against the old saved glued graph by using
the abstraction links created by `glue_patterns`. The test materializes the
same quotient graph from those links and verifies it is equal to the old saved
fixture.

This proves the flexible transformation primitives are enough, while keeping
the old hard-coded gluing logic out of the transformation module.

## Usage Notes

The basic flow is:

```text
pattern -> find_pattern(graph, pattern, matcher) -> transformation
```

For example, a pattern can be a subgraph with several nodes. Any node or edge
attribute can use `$X` to mean “match anything”:

```text
node_a: type=obs, label=$X
node_b: type=act, label=$X
edge:   type=F
```

This finds observation-to-action edges for any observation label and any action
label.

You can also use a custom matcher. For example, one pattern node can match only
nodes whose label is in a current list:

```python
labels = [0, True, False]

pattern = nx.DiGraph()
pattern.add_node("node", type="$X", label="$X")

matches = find_pattern(
    G,
    pattern,
    lambda G, _pattern, mapping: str(G.nodes[mapping["node"]].get("label")) in {
        str(label) for label in labels
    },
)
```

Then the returned `matches` can be passed into:

```python
glue_patterns(G, matches, ...)
del_subg(G, matches)
```
