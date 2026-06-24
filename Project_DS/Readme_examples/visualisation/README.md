# Visualisation Helpers

This folder contains small visualisation functions copied and simplified from
Graphy.

Main functions:

```text
apply_square_layout(graph)
    Stable type-column layout for ordinary examples.

transformation_neighborhood_pos(graph, etr_id)
    Square quadrant layout around a transform container.

transformation_neighborhood_view(graph_or_model, etr_id)
    Radius-limited view around `$Etr` with positions attached.

visualize_graph(graph, path)
    Render any positioned graph to PNG.

visualize_transformation_neighborhood(graph_or_model, etr_id, path)
    Render the `$Etr` neighborhood to PNG using the square layout.
```

Transformation quadrants:

```text
input concrete paths    pattern nodes
input $Ea               $Ep
output $Ea              $Etr
output concrete paths   transform nodes
```
