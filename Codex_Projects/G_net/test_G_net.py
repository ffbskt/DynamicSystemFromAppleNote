"""Toy training check for the local NodeFormer-style model.

Run:
    python3 test_G_net.py
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from G_net import NodeFormerNodeClassifier


def make_toy_graph(num_nodes: int = 100, num_types: int = 4, seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    node_type = torch.arange(num_nodes) % num_types

    # Build a graph with strong same-type neighborhoods and a few long links.
    edges = []
    for i in range(num_nodes):
        for step in (num_types, 2 * num_types):
            j = (i + step) % num_nodes
            edges.append((i, j))
            edges.append((j, i))
        if i % 5 == 0:
            j = int(torch.randint(0, num_nodes, (1,), generator=generator))
            edges.append((i, j))
            edges.append((j, i))

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    type_centers = torch.eye(num_types)
    noise = 0.20 * torch.randn(num_nodes, num_types, generator=generator)
    x = type_centers[node_type] + noise

    # Synthetic next-node-type target: given the current type signal and graph
    # context, predict the following type in a small cyclic vocabulary.
    y = (node_type + 1) % num_types
    return x.float(), edge_index, y.long()


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == target).float().mean().item()


def main() -> None:
    torch.manual_seed(11)
    x, edge_index, y = make_toy_graph()

    split_generator = torch.Generator().manual_seed(19)
    permutation = torch.randperm(x.size(0), generator=split_generator)
    train_mask = torch.zeros(x.size(0), dtype=torch.bool)
    train_mask[permutation[:70]] = True
    test_mask = ~train_mask

    model = NodeFormerNodeClassifier(
        in_channels=x.size(-1),
        hidden_channels=32,
        out_channels=4,
        num_layers=2,
        num_heads=4,
        dropout=0.05,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)

    for epoch in range(251):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        train_acc = accuracy(logits[train_mask], y[train_mask])
        test_acc = accuracy(logits[test_mask], y[test_mask])
        majority_class = torch.mode(y[train_mask]).values
        majority_acc = (y[test_mask] == majority_class).float().mean().item()

    print("Toy 100-node NodeFormer-style classification")
    print(f"train accuracy:    {train_acc:.3f}")
    print(f"test accuracy:     {test_acc:.3f}")
    print(f"majority baseline: {majority_acc:.3f}")
    assert train_acc > 0.95
    assert test_acc > majority_acc


if __name__ == "__main__":
    main()
