EXPECTED_X_TRANSFORM_APPLY_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node", "pos": (0.0, 5.0)}),
        (1, {"label": "b", "type": "node", "pos": (1.0, 5.0)}),

        (2, {"label": "$X1", "type": "$X", "pos": (3.6, 5.0)}),
        (3, {"label": "$X2", "type": "$X", "pos": (4.8, 5.0)}),

        (4, {"label": "$Ep", "type": "$Ep", "pos": (3.0, 4.4)}),
        (5, {"label": "$Ea", "type": "$Ea", "pos": (0.6, 4.25)}),

        (6, {"label": "$X1", "type": "$X", "pos": (4.2, 2.1)}),
        (7, {"label": "$X2", "type": "$X", "pos": (5.5, 2.1)}),
        (8, {"label": "$X2", "type": "$X", "pos": (6.7, 2.1)}),

        (9, {"label": "$Etr", "type": "$Etr", "pos": (3.2, 2.0)}),
        (10, {"label": "$Ea", "type": "$Ea", "pos": (0.65, 2.0)}),

        (11, {"label": "a", "type": "node", "pos": (-1.25, 0.75)}),
        (12, {"label": "b", "type": "node", "pos": (-0.25, 0.75)}),
        (13, {"label": "b", "type": "node", "pos": (0.75, 0.75)}),
    ],

    "edges": [
        # input graph, top-left
        (0, 1, {"type": "N"}),
        (0, 5, {"type": "T"}),
        (1, 5, {"type": "T"}),

        # connect input entity to pattern entity
        (5, 4, {"type": "T"}),

        # transformation pattern, top/right
        (2, 3, {"type": "N"}),
        (2, 4, {"type": "T"}),
        (3, 4, {"type": "T"}),

        # transformation outputs
        (4, 9, {"type": "Tr"}),
        (2, 6, {"type": "Tr"}),
        (3, 7, {"type": "Tr"}),
        (3, 8, {"type": "Tr"}),

        # lower transformed pattern
        (6, 7, {"type": "N"}),
        (7, 8, {"type": "N"}),
        (6, 9, {"type": "T"}),
        (7, 9, {"type": "T"}),
        (8, 9, {"type": "T"}),

        # result entity
        (9, 10, {"type": "O"}),
        (5, 10, {"type": "Tr"}),

        # resulted graph, bottom-left
        (11, 12, {"type": "N"}),
        (12, 13, {"type": "N"}),
        (11, 10, {"type": "T"}),
        (12, 10, {"type": "T"}),
        (13, 10, {"type": "T"}),
    ],
}
