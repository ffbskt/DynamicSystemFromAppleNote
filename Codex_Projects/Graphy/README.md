# Graphy: Pattern Glue, Function Apply, And Transformation

This note documents the current `find_pattern -> add_pattern -> glue_patterns -> apply_function` flow and the graph transformation flow in `transformation.py`. The full generated document is `G_transformation.docx`; this README keeps only the symbols and structures needed to avoid ambiguity.

## Symbols

| Symbol | Kind | Meaning |
| --- | --- | --- |
| `node` | node type | Ordinary graph node, for example `a`, `b`, `c`. |
| `$X` | label/type value | Wildcard used by pattern matching. |
| `$Ep` | node type | Stored pattern container. |
| `$Ea` | node type | Aggregation node for one selected subgraph. |
| `$Etr` | node type | Transform-template aggregation node. Current code uses `label="$Etr", type="$Etr"`. |
| `func` | node type | Function node, for example `count_nodes`. |
| `N` | edge type | Next-letter/base graph edge: `a -N> b`. |
| `O` | edge type | Function/transform output edge: `func -O> output $Ea`, `$Etr -O> output $Ea`. |
| `T` | edge type | Technical containment/selection edge. |
| `F` | edge type | Function/application edge: `$Ep -F> func`, input `$Ea -F> output $Ea`. |
| `Tr` | edge type | Transformation edge: `$Ep -Tr> $Etr`, pattern node `-Tr>` transform node, input `$Ea -Tr>` output `$Ea`. |
| `M` | edge type | Match/materialization edge: graph node `-M>` pattern node, transform node `-M>` output node. |

## Structures

### Base graph

Letter chains use `N`:

```text
a -N> b
a -N> b -N> c -N> a -N> b
```

### `find_pattern`

Adds nothing to the graph. It returns mappings:

```text
pattern node -> graph node
```

### `add_pattern(pattern)`

Copies pattern nodes and pattern edges into `G_base`, then adds `$Ep`:

```text
$Ep -T> pattern node(s)
pattern node -N> pattern node   # only if the pattern has a letter-next edge
```

Examples:

```text
$Ep -T> (label a, type $X)

$Ep -T> (label a, type node) -N> (label b, type node)
$Ep -T> (label b, type node)
```

### `glue_patterns(matches, pattern_id)`

For each matched subgraph, add one input `$Ea`:

```text
all nodes in matched subgraph -T> input $Ea -T> $Ep
each matched graph node -M> matched pattern node
```

Example for matching `a`:

```text
a -T> $Ea -T> $Ep -T> (label a, type $X)
a -M> (label a, type $X)
```

Example for matching `a -N> b`:

```text
a -T> $Ea -T> $Ep -T> pattern a -N> pattern b
b -T> $Ea
$Ep -T> pattern b
a -M> pattern a
b -M> pattern b
```

### `add_function(function_name, execution_str, pattern_id)`

Adds a function node and connects the pattern container to it:

```text
$Ep -F> (count_nodes, func)
```

### `apply_function(function_name)`

For each input `$Ea` connected to the function pattern:

```text
input $Ea -> select input subgraph
execution_str(input subgraph) -> output graph
output graph nodes -T> output $Ea
func -O> output $Ea
input $Ea -F> output $Ea
```

For `count_nodes`, the output graph is one node with label equal to the input subgraph size:

```text
(count node) -T> output $Ea
(count_nodes, func) -O> output $Ea
input $Ea -F> output $Ea
```

Full one-match structure:

```text
a -N> b
a -T> input $Ea -T> $Ep -T> (label a, type $X)
a -M> (label a, type $X)
$Ep -F> (count_nodes, func) -O> output $Ea
input $Ea -F> output $Ea
(label 1, type node) -T> output $Ea
```

## Transformation

`transformation.py` adds transform templates. A transformation is stored as pattern plus transform plus links between them:

```text
$Ep -Tr> $Etr
pattern nodes <-T- $Ep
transform nodes -T> $Etr
pattern node -Tr> transform node
```

The `pattern node -Tr> transform node` links define how data and boundary edges flow from matched input nodes to output nodes.

### `add_transform(transform_graph, pattern_id, pattern_to_transform)`

Copies `transform_graph` into `G_base`, adds `$Etr`, and connects the stored pattern to the transform:

```text
$Ep -Tr> $Etr
transform nodes -T> $Etr
pattern node -Tr> transform node
```

Example `a => c`:

```text
$Ep -T> pattern a
$Ep -Tr> $Etr
pattern a -Tr> transform c
transform c -T> $Etr
```

Example `$X1 -N> $X2 => $X1 -N> $X2 -N> $X2`:

```text
$Ep -T> pattern $X1 -N> pattern $X2
$Ep -Tr> $Etr
pattern $X1 -Tr> transform $X1
pattern $X2 -Tr> transform $X2
pattern $X2 -Tr> transform $X2
transform $X1 -N> transform $X2 -N> transform $X2
all transform nodes -T> $Etr
```

### `apply_transformation($Etr, $Ep)`

For each input `$Ea` connected to `$Ep`, the transform is materialized:

```text
input graph node -M> pattern node -Tr> transform node -M> output graph node
```

Then:

```text
output graph nodes -T> output $Ea
$Etr -O> output $Ea
input $Ea -Tr> output $Ea
```

The output node data rule is:

```text
constant transform attributes stay constant
transform attributes beginning with $X copy from the matched input node
```

Example:

```text
input node:     (label b, type node)
transform node: (label $X2, type $X)
output node:    (label b, type node)
```

But:

```text
input node:     (label a, type node)
transform node: (label c, type node)
output node:    (label c, type node)
```

### Boundary Edge Transfer

Semantic edges outside the matched subgraph are preserved. Technical edges are not copied:

```text
skip T, Tr, O, F, M
copy N and other semantic edge types
```

If input is:

```text
m -N> a -N> b -N> m
```

and pattern is:

```text
a -N> b
```

and transform is:

```text
c -N> c
```

then output keeps the boundary:

```text
m -N> c -N> c -N> m
```

The internal `a -N> b` edge is not copied because the transform graph defines the internal output structure.

### Why `M` Exists

Before `M`, transformation had to match input `$Ea` back to `$Ep` again. Now glue saves the match:

```text
input node -M> pattern node
```

and materialization saves the output relation:

```text
transform node -M> output node
```

So there is a direct history path:

```text
input node -M> pattern node -Tr> transform node -M> output node
```

This path is the main structure for tracing attributes and future edge-transfer rules.

### Transformation Neighborhood Layout

`visualize_transformation_neighborhood(model, etr_id, path)` draws the radius-3 neighborhood around `$Etr` using fixed quadrants:

```text
input subgraphs     pattern
input $Ea       $Ep
output $Ea      $Etr
output subgraphs    transform
```

Coordinate rules:

```text
input $Ea:  (0, 1), (-1, 1), ...
$Ep:        (1, 1)
$Etr:       (1, 0)
output $Ea: (0, 0), (-1, 0), ...

nodes attached to input $Ea:  x < 0, y > 1
nodes attached to $Ep:        x > 1, y > 1
nodes attached to $Etr:       x > 0, y < 0
nodes attached to output $Ea: x < 0, y < 0
```

## Glue Pattern Pictures

### `a -N> b`

![ab glue label a](glued_graphs/ab_glue_label_a.png)

![ab glue a-N-b](glued_graphs/ab_glue_ab.png)

![ab glue wildcard label type](glued_graphs/ab_glue_wildcard_label_type.png)

### `a -N> b -N> c -N> a -N> b`

![abcab glue label a](glued_graphs/abcab_glue_label_a.png)

![abcab glue a-N-b](glued_graphs/abcab_glue_ab.png)

![abcab glue wildcard label type](glued_graphs/abcab_glue_wildcard_label_type.png)

## Apply Function Pictures

### `a -N> b` with `count_nodes`

![ab glue label a count nodes](glued_graphs/ab_glue_label_a_count_nodes.png)

![ab glue a-N-b count nodes](glued_graphs/ab_glue_ab_count_nodes.png)

![ab glue wildcard count nodes](glued_graphs/ab_glue_wildcard_label_type_count_nodes.png)

### `a -N> b -N> c -N> a -N> b` with `count_nodes`

![abcab glue label a count nodes](glued_graphs/abcab_glue_label_a_count_nodes.png)

![abcab glue a-N-b count nodes](glued_graphs/abcab_glue_ab_count_nodes.png)

![abcab glue wildcard count nodes](glued_graphs/abcab_glue_wildcard_label_type_count_nodes.png)
