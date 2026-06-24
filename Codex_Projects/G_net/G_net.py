"""Small NodeFormer-style model for node type prediction on ~100-node graphs.

The official NodeFormer implementation is cloned under ``vendor/NodeFormer``.
That code targets larger benchmark datasets and depends on PyG/torch-sparse.
This module keeps the useful modeling idea for small graphs: global all-pair
attention between nodes, plus a local graph bias from the observed adjacency.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def normalize_adjacency(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Build a dense symmetric normalized adjacency matrix with self loops."""
    device = edge_index.device
    adj = torch.zeros((num_nodes, num_nodes), device=device)
    if edge_index.numel() > 0:
        src, dst = edge_index.long()
        adj[src, dst] = 1.0
        adj[dst, src] = 1.0
    adj.fill_diagonal_(1.0)
    degree = adj.sum(dim=-1).clamp_min(1.0)
    norm = degree.pow(-0.5)
    return norm[:, None] * adj * norm[None, :]


class NodeFormerBlock(nn.Module):
    """All-pair node attention with an observed-graph residual bias."""

    def __init__(
        self,
        hidden_channels: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        graph_bias_weight: float = 0.35,
    ) -> None:
        super().__init__()
        if hidden_channels % num_heads != 0:
            raise ValueError("hidden_channels must be divisible by num_heads")

        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.graph_bias_weight = graph_bias_weight

        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels)
        self.out_proj = nn.Linear(hidden_channels, hidden_channels)
        self.graph_proj = nn.Linear(hidden_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        q = self.q_proj(x).view(n, self.num_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(x).view(n, self.num_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(x).view(n, self.num_heads, self.head_dim).transpose(0, 1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_bias = torch.log(adj_norm.clamp_min(1e-6)).unsqueeze(0)
        attn = torch.softmax(scores + self.graph_bias_weight * attention_bias, dim=-1)
        global_msg = torch.matmul(attn, v).transpose(0, 1).reshape(n, self.hidden_channels)

        local_msg = adj_norm @ x
        x = self.norm1(x + self.dropout(self.out_proj(global_msg) + self.graph_proj(local_msg)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class NodeFormerNodeClassifier(nn.Module):
    """Predict a type/class for every node in one graph."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.blocks = nn.ModuleList(
            NodeFormerBlock(hidden_channels, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        )
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        adj_norm = normalize_adjacency(edge_index, x.size(0))
        h = F.gelu(self.input_proj(x))
        for block in self.blocks:
            h = block(h, adj_norm)
        return self.classifier(h)


class NextNodeTypePredictor(nn.Module):
    """Graph-level next-node-type classifier using node embeddings."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_node_types: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = NodeFormerNodeClassifier(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_node_types),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        node_embeddings = self.encoder(x, edge_index)
        graph_embedding = node_embeddings.mean(dim=0)
        return self.head(graph_embedding)
