from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BindingPolicy:
    name: str
    mode: str
    n: int | None = None
    seed: int = 0


@dataclass(frozen=True)
class GenerationPolicy:
    name: str
    mode: str


def deterministic_first_policy(n: int = 1) -> BindingPolicy:
    return BindingPolicy(name=f"deterministic_first_{n}", mode="first", n=n)


def deterministic_all_policy() -> BindingPolicy:
    return BindingPolicy(name="deterministic_all", mode="all")


def random_n_policy(n: int, seed: int = 0) -> BindingPolicy:
    return BindingPolicy(name=f"random_{n}_seed_{seed}", mode="random", n=n, seed=seed)


def all_edges_policy() -> GenerationPolicy:
    return GenerationPolicy(name="all_edges", mode="all")


def self_only_policy() -> GenerationPolicy:
    return GenerationPolicy(name="self_only", mode="self_only")


def no_self_policy() -> GenerationPolicy:
    return GenerationPolicy(name="no_self", mode="no_self")


def bind_variables(
    variables: list[str],
    nodes: list[Any],
    policy: BindingPolicy,
) -> dict[str, list[Any]]:
    if not variables:
        return {}
    if not nodes:
        return {variable: [] for variable in variables}

    ordered_nodes = list(nodes)
    if policy.mode == "first":
        if len(variables) == 1:
            return {variables[0]: ordered_nodes[: policy.n or 1]}
        return {
            variable: [ordered_nodes[index % len(ordered_nodes)]]
            for index, variable in enumerate(variables)
        }
    if policy.mode == "all":
        return {variable: list(ordered_nodes) for variable in variables}
    if policy.mode == "random":
        rng = random.Random(policy.seed)
        sample_size = min(policy.n or 1, len(ordered_nodes))
        return {
            variable: rng.sample(ordered_nodes, sample_size)
            for variable in variables
        }
    raise ValueError(f"unknown binding policy: {policy.mode}")


def generate_pairs(
    source_nodes: list[Any],
    target_nodes: list[Any],
    policy: GenerationPolicy,
) -> list[tuple[Any, Any]]:
    pairs = [(source, target) for source in source_nodes for target in target_nodes]
    if policy.mode == "all":
        return pairs
    if policy.mode == "self_only":
        return [(source, target) for source, target in pairs if source == target]
    if policy.mode == "no_self":
        return [(source, target) for source, target in pairs if source != target]
    raise ValueError(f"unknown generation policy: {policy.mode}")
