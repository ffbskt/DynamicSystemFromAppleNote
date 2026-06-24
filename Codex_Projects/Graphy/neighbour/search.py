from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import networkx as nx


WILDCARD = "$X"


@dataclass(frozen=True)
class SearchConfig:
    max_steps: int = 30
    beam_width: int = 8
    random_attempts: int = 10
    seed: int = 0
    mismatch_penalty: float = 0.25


@dataclass(frozen=True)
class AlignmentResult:
    score: float
    node_score: float
    edge_score: float
    errors: tuple[tuple[str, Any, Any, str], ...]
    pattern_path: tuple[Any, ...]
    memory_path: tuple[Any, ...]


@dataclass(frozen=True)
class _MatchCheck:
    score: float
    bindings: dict[tuple[str, str], str]


@dataclass(frozen=True)
class _LimitSpec:
    min_count: int = 0
    max_count: int | None = None
    explicit_all: bool = False


@dataclass(frozen=True)
class _LoopSpec:
    min_count: int = 0
    max_count: int | None = None
    link_mode: str = "1"
    direction: str = "children"
    loop: bool = True


@dataclass(frozen=True)
class _EdgeSpec:
    min_count: int = 0
    max_count: int | None = None
    direction: str = "children"
    loop: bool = True


@dataclass(frozen=True)
class _State:
    pattern_node: Any
    memory_node: Any
    pattern_path: tuple[Any, ...]
    memory_path: tuple[Any, ...]
    node_score: float
    edge_score: float
    bindings: dict[tuple[str, str], str] = field(default_factory=dict)
    errors: tuple[tuple[str, Any, Any, str], ...] = field(default_factory=tuple)


def exact_search(pattern: nx.Graph, memory: nx.Graph, config: SearchConfig | None = None) -> AlignmentResult:
    results = exact_search_all(pattern, memory, config)
    if not results:
        return _empty_result()
    return results[0]


def exact_search_all(pattern: nx.Graph, memory: nx.Graph, config: SearchConfig | None = None) -> list[AlignmentResult]:
    config = config or SearchConfig()
    results: list[AlignmentResult] = []
    for state in _start_states(pattern, memory, exact=True):
        results.append(_state_result(state, memory))
        stack = [state]
        visited = {(state.pattern_node, state.memory_node, len(state.memory_path))}
        while stack:
            current = stack.pop()
            if len(current.memory_path) >= config.max_steps:
                continue
            for action in _paired_actions(pattern, memory, current):
                if (
                    action["node_match"] < action["node_total"]
                    or action["edge_match"] < action["edge_total"]
                    or action["mistakes"]
                ):
                    continue
                next_state = _advance(current, action, allow_errors=False, config=config)
                if len(next_state.memory_path) > config.max_steps:
                    continue
                key = (next_state.pattern_node, next_state.memory_node, len(next_state.memory_path))
                if key in visited:
                    continue
                visited.add(key)
                results.append(_state_result(next_state, memory))
                stack.append(next_state)
    return _dedupe_results(results)


def random_search(pattern: nx.Graph, memory: nx.Graph, config: SearchConfig | None = None) -> AlignmentResult:
    config = config or SearchConfig()
    rng = random.Random(config.seed)
    starts = _start_states(pattern, memory, exact=False)
    if not starts:
        return _empty_result()

    best = _empty_result()
    action_stats: dict[tuple[Any, Any, Any, Any], tuple[int, float]] = {}
    for attempt in range(config.random_attempts):
        state = _best_start_state(starts, memory) if attempt == 0 else _choose_state(starts, action_stats, rng)
        best = max(best, _state_result(state, memory), key=lambda item: item.score)
        for _step in range(config.max_steps - 1):
            actions = _paired_actions(pattern, memory, state)
            if not actions:
                break
            action = _choose_action(actions, action_stats, rng)
            state = _advance(state, action, allow_errors=True, config=config)
            if len(state.memory_path) > config.max_steps:
                break
            result = _state_result(state, memory)
            best = max(best, result, key=lambda item: item.score)
            key = _action_key(action)
            visits, score = action_stats.get(key, (0, 0.0))
            action_stats[key] = (visits + 1, max(score, result.score))
    return best


def beam_search(pattern: nx.Graph, memory: nx.Graph, config: SearchConfig | None = None) -> AlignmentResult:
    config = config or SearchConfig()
    frontier = _start_states(pattern, memory, exact=False)
    if not frontier:
        return _empty_result()

    best = max((_state_result(state, memory) for state in frontier), key=lambda item: item.score)
    for _step in range(config.max_steps - 1):
        expanded = []
        for state in frontier:
            for action in _paired_actions(pattern, memory, state):
                next_state = _advance(state, action, allow_errors=True, config=config)
                if len(next_state.memory_path) <= config.max_steps:
                    expanded.append(next_state)
        if not expanded:
            break
        expanded.sort(key=lambda state: _state_result(state, memory).score, reverse=True)
        frontier = expanded[: config.beam_width]
        best = max(best, *(_state_result(state, memory) for state in frontier), key=lambda item: item.score)
    return best


def _start_states(pattern: nx.Graph, memory: nx.Graph, *, exact: bool) -> list[_State]:
    states = []
    for pattern_node, pattern_data in pattern.nodes(data=True):
        if _is_meta_node(pattern, pattern_node):
            continue
        for memory_node, memory_data in memory.nodes(data=True):
            check = _node_check(pattern_data, memory_data, {})
            if exact and check is None:
                continue
            node_score = check.score if check is not None else 0.0
            bindings = check.bindings if check is not None else {}
            errors = () if check is not None else (("node", pattern_node, memory_node, "label"),)
            states.append(
                _State(
                    pattern_node=pattern_node,
                    memory_node=memory_node,
                    pattern_path=(pattern_node,),
                    memory_path=(memory_node,),
                    node_score=node_score,
                    edge_score=0.0,
                    bindings=bindings,
                    errors=errors,
                )
            )
    return states


def _best_start_state(states: list[_State], memory: nx.Graph) -> _State:
    return max(
        states,
        key=lambda state: (
            state.node_score,
            -int(memory.in_degree(state.memory_node)) if hasattr(memory, "in_degree") else 0,
            int(memory.out_degree(state.memory_node)) if hasattr(memory, "out_degree") else 0,
        ),
    )


def _paired_actions(pattern: nx.Graph, memory: nx.Graph, state: _State) -> list[dict[str, Any]]:
    actions = []
    current_loop_spec = (
        _loop_spec(pattern, state.pattern_node)
        if _is_wildcard_node(pattern.nodes[state.pattern_node])
        else None
    )
    for pattern_edge in _out_edges(pattern, state.pattern_node):
        for memory_edge in _out_edges(memory, state.memory_node):
            pattern_target = pattern_edge["target"]
            if pattern_target == state.pattern_node and current_loop_spec is not None:
                continue
            if _is_en_node(pattern, pattern_target):
                continue
            if _is_meta_node(pattern, pattern_target):
                continue
            target_loop_spec = _loop_spec(pattern, pattern_target)
            if target_loop_spec is not None:
                if _is_wildcard_node(pattern.nodes[pattern_target]):
                    actions.extend(_loop_entry_actions(pattern, memory, state, pattern_target, target_loop_spec))
                    continue
            memory_target = memory_edge["target"]
            edge_check = _edge_check(pattern_edge["data"], memory_edge["data"], state.bindings)
            node_bindings = edge_check.bindings if edge_check is not None else state.bindings
            node_check = _node_check(pattern.nodes[pattern_target], memory.nodes[memory_target], node_bindings)
            mistakes = (
                _loop_mistakes(state, state.memory_node, memory_target, current_loop_spec)
                if current_loop_spec is not None
                else ()
            )
            actions.append(
                _action(
                    pattern_source=state.pattern_node,
                    pattern_target=pattern_target,
                    memory_source=state.memory_node,
                    memory_target=memory_target,
                    node_match=node_check.score if node_check is not None else 0.0,
                    edge_match=edge_check.score if edge_check is not None else 0.0,
                    bindings=node_check.bindings if node_check is not None else node_bindings,
                    mistakes=mistakes,
                )
            )
    if current_loop_spec is not None:
        actions.extend(_loop_actions(pattern, memory, state, state.pattern_node, current_loop_spec))
    actions.extend(_direct_en_actions(pattern, memory, state))
    return actions


def _advance(
    state: _State,
    action: dict[str, Any],
    *,
    allow_errors: bool,
    config: SearchConfig,
) -> _State:
    errors = list(state.errors)
    errors.extend(action["mistakes"])
    node_score = action["node_match"]
    edge_score = action["edge_match"]
    if allow_errors:
        if node_score < action["node_total"]:
            errors.append(("node", action["pattern_target"], action["memory_target"], "label"))
            node_score -= (action["node_total"] - node_score) * config.mismatch_penalty
        if edge_score < action["edge_total"]:
            errors.append(("edge", action["pattern_source"], action["memory_source"], "type"))
            edge_score -= (action["edge_total"] - edge_score) * config.mismatch_penalty
    return _State(
        pattern_node=action["pattern_target"],
        memory_node=action["memory_target"],
        pattern_path=(*state.pattern_path, *action["pattern_targets"]),
        memory_path=(*state.memory_path, *action["memory_targets"]),
        node_score=state.node_score + max(node_score, 0.0),
        edge_score=state.edge_score + max(edge_score, 0.0),
        bindings=dict(action["bindings"]),
        errors=tuple(errors),
    )


def _state_result(state: _State, memory: nx.Graph) -> AlignmentResult:
    covered = state.node_score + state.edge_score
    path_total = len(state.memory_path) + max(len(state.memory_path) - 1, 0)
    denominator = max(memory.number_of_nodes() + memory.number_of_edges(), path_total + len(state.errors), 1)
    score = min(1.0, covered / denominator)
    return AlignmentResult(
        score=score,
        node_score=state.node_score,
        edge_score=state.edge_score,
        errors=state.errors,
        pattern_path=state.pattern_path,
        memory_path=state.memory_path,
    )


def _empty_result() -> AlignmentResult:
    return AlignmentResult(0.0, 0.0, 0.0, (), (), ())


def _action(
    *,
    pattern_source: Any,
    pattern_target: Any,
    memory_source: Any,
    memory_target: Any,
    node_match: float,
    edge_match: float,
    bindings: dict[tuple[str, str], str],
    node_total: int = 1,
    edge_total: int = 1,
    pattern_targets: tuple[Any, ...] | None = None,
    memory_targets: tuple[Any, ...] | None = None,
    mistakes: tuple[tuple[str, Any, Any, str], ...] = (),
) -> dict[str, Any]:
    return {
        "pattern_source": pattern_source,
        "pattern_target": pattern_target,
        "memory_source": memory_source,
        "memory_target": memory_target,
        "node_match": node_match,
        "edge_match": edge_match,
        "node_total": node_total,
        "edge_total": edge_total,
        "pattern_targets": pattern_targets or (pattern_target,),
        "memory_targets": memory_targets or (memory_target,),
        "bindings": bindings,
        "mistakes": mistakes,
    }


def _loop_entry_actions(
    pattern: nx.Graph,
    memory: nx.Graph,
    state: _State,
    loop_node: Any,
    loop_spec: _LoopSpec,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    actions.extend(_loop_exit_actions(pattern, memory, state, loop_node, loop_spec))
    actions.extend(_loop_actions(pattern, memory, state, loop_node, loop_spec))
    return actions


def _loop_exit_actions(
    pattern: nx.Graph,
    memory: nx.Graph,
    state: _State,
    loop_node: Any,
    loop_spec: _LoopSpec,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for after_loop in _after_loop_nodes(pattern, loop_node):
        edge_data = _edge_data_between(pattern, loop_node, after_loop)
        for memory_edge in _memory_edges(memory, state.memory_node, "children"):
            memory_target = memory_edge["target"]
            edge_check = _edge_check(edge_data, memory_edge["data"], state.bindings)
            node_bindings = edge_check.bindings if edge_check is not None else state.bindings
            node_check = _node_check(pattern.nodes[after_loop], memory.nodes[memory_target], node_bindings)
            mistakes = _loop_mistakes(state, state.memory_node, memory_target, loop_spec)
            actions.append(
                _action(
                    pattern_source=loop_node,
                    pattern_target=after_loop,
                    memory_source=state.memory_node,
                    memory_target=memory_target,
                    node_match=node_check.score if node_check is not None else 0.0,
                    edge_match=edge_check.score if edge_check is not None else 0.0,
                    bindings=node_check.bindings if node_check is not None else node_bindings,
                    mistakes=mistakes,
                )
            )
    return actions


def _loop_actions(
    pattern: nx.Graph,
    memory: nx.Graph,
    state: _State,
    loop_node: Any,
    loop_spec: _LoopSpec,
) -> list[dict[str, Any]]:
    loop_count = _loop_count(state, loop_node)
    if loop_spec.max_count is not None and loop_count >= loop_spec.max_count:
        return []
    if loop_spec.link_mode == "all":
        return _all_loop_actions(pattern, memory, state, loop_node, loop_spec)

    actions: list[dict[str, Any]] = []
    edge_data = _loop_edge_data(pattern, loop_node)
    for memory_edge in _memory_edges(memory, state.memory_node, loop_spec.direction):
        memory_target = memory_edge["target"]
        edge_check = _edge_check(edge_data, memory_edge["data"], state.bindings)
        node_bindings = edge_check.bindings if edge_check is not None else state.bindings
        node_check = _node_check(pattern.nodes[loop_node], memory.nodes[memory_target], node_bindings)
        mistakes = _loop_mistakes(state, state.memory_node, memory_target, loop_spec)
        actions.append(
            _action(
                pattern_source=loop_node,
                pattern_target=loop_node,
                memory_source=state.memory_node,
                memory_target=memory_target,
                node_match=node_check.score if node_check is not None else 0.0,
                edge_match=edge_check.score if edge_check is not None else 0.0,
                bindings=node_check.bindings if node_check is not None else node_bindings,
                mistakes=mistakes,
            )
        )
    return actions


def _all_loop_actions(
    pattern: nx.Graph,
    memory: nx.Graph,
    state: _State,
    loop_node: Any,
    loop_spec: _LoopSpec,
) -> list[dict[str, Any]]:
    remaining = None if loop_spec.max_count is None else loop_spec.max_count - _loop_count(state, loop_node)
    if remaining is not None and remaining <= 0:
        return []

    edge_data = _loop_edge_data(pattern, loop_node)
    consumed: list[Any] = []
    node_score = 0.0
    edge_score = 0.0
    bindings = dict(state.bindings)
    mistakes: list[tuple[str, Any, Any, str]] = []
    for memory_edge in _memory_edges(memory, state.memory_node, loop_spec.direction):
        memory_target = memory_edge["target"]
        edge_check = _edge_check(edge_data, memory_edge["data"], bindings)
        node_bindings = edge_check.bindings if edge_check is not None else bindings
        node_check = _node_check(pattern.nodes[loop_node], memory.nodes[memory_target], node_bindings)
        if edge_check is None or node_check is None:
            continue
        consumed.append(memory_target)
        edge_score += edge_check.score
        node_score += node_check.score
        bindings = node_check.bindings
        mistakes.extend(_loop_mistakes(state, state.memory_node, memory_target, loop_spec))
        if remaining is not None and len(consumed) >= remaining:
            break
    if not consumed:
        return []

    return [
        _action(
            pattern_source=loop_node,
            pattern_target=loop_node,
            memory_source=state.memory_node,
            memory_target=current_after,
            node_match=node_score,
            edge_match=edge_score,
            node_total=len(consumed),
            edge_total=len(consumed),
            pattern_targets=(loop_node,) * len(consumed),
            memory_targets=tuple(consumed),
            bindings=bindings,
            mistakes=tuple(mistakes),
        )
        for current_after in consumed
    ]


def _direct_en_actions(pattern: nx.Graph, memory: nx.Graph, state: _State) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for pattern_edge in _out_edges(pattern, state.pattern_node):
        edge_node = pattern_edge["target"]
        edge_data = pattern_edge["data"]
        if not _is_en_node(pattern, edge_node):
            continue
        targets = [
            edge["target"]
            for edge in _out_edges(pattern, edge_node)
            if not _is_meta_node(pattern, edge["target"]) and edge["target"] != state.pattern_node
        ]
        if not targets:
            continue
        edge_spec = _edge_spec_from_en(pattern, edge_node)
        if edge_spec.max_count == 0:
            continue
        for pattern_target in targets:
            matched = 0
            for memory_edge in _memory_edges(memory, state.memory_node, edge_spec.direction):
                memory_target = memory_edge["target"]
                edge_check = _edge_check(edge_data, memory_edge["data"], state.bindings)
                node_bindings = edge_check.bindings if edge_check is not None else state.bindings
                node_check = _node_check(pattern.nodes[pattern_target], memory.nodes[memory_target], node_bindings)
                if node_check is None:
                    continue
                actions.append(
                    _action(
                        pattern_source=state.pattern_node,
                        pattern_target=pattern_target,
                        memory_source=state.memory_node,
                        memory_target=memory_target,
                        node_match=node_check.score,
                        edge_match=edge_check.score if edge_check is not None else 0.0,
                        bindings=node_check.bindings,
                        mistakes=_loop_mistakes(state, state.memory_node, memory_target, edge_spec),
                    )
                )
                matched += 1
                if edge_spec.max_count is not None and matched >= edge_spec.max_count:
                    break
            if matched < edge_spec.min_count:
                actions = [
                    action
                    for action in actions
                    if not (
                        action["pattern_source"] == state.pattern_node
                        and action["pattern_target"] == pattern_target
                    )
                ]
    return actions


def _node_check(
    pattern_data: dict[str, Any],
    memory_data: dict[str, Any],
    bindings: dict[tuple[str, str], str],
) -> _MatchCheck | None:
    next_bindings = dict(bindings)
    for key, pattern_value in pattern_data.items():
        if key == "type" and pattern_value == "pattern":
            continue
        if not _attr_matches(pattern_value, memory_data.get(key), f"node.{key}", next_bindings):
            return None
    return _MatchCheck(1.0, next_bindings)


def _edge_check(
    pattern_data: dict[str, Any],
    memory_data: dict[str, Any],
    bindings: dict[tuple[str, str], str],
) -> _MatchCheck | None:
    next_bindings = dict(bindings)
    score = 1.0
    for key, pattern_value in pattern_data.items():
        if key in {"role"}:
            continue
        if key == "weight" and _is_number(pattern_value) and _is_number(memory_data.get(key)):
            score = min(score, max(0.0, 1.0 - abs(float(pattern_value) - float(memory_data.get(key)))))
            continue
        if not _attr_matches(pattern_value, memory_data.get(key), f"edge.{key}", next_bindings):
            return None
    return _MatchCheck(score, next_bindings)


def _attr_matches(
    pattern_value: Any,
    memory_value: Any,
    attr_scope: str,
    bindings: dict[tuple[str, str], str],
) -> bool:
    pattern_text = str(pattern_value)
    if pattern_text == WILDCARD:
        return True
    if not _is_named_wildcard(pattern_text):
        return pattern_text == str(memory_value)

    memory_text = str(memory_value)
    binding_key = (attr_scope, pattern_text)
    bound = bindings.get(binding_key)
    if bound is not None:
        return bound == memory_text

    if any(
        scope == attr_scope and other_name != pattern_text and other_value == memory_text
        for (scope, other_name), other_value in bindings.items()
    ):
        return False

    bindings[binding_key] = memory_text
    return True


def _is_named_wildcard(value: str) -> bool:
    return value.startswith(WILDCARD) and value != WILDCARD


def _is_wildcard_node(data: dict[str, Any]) -> bool:
    return any(str(data.get(key, "")).startswith(WILDCARD) for key in ("label", "type"))


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _dedupe_results(results: list[AlignmentResult]) -> list[AlignmentResult]:
    unique: dict[tuple[tuple[Any, ...], tuple[Any, ...]], AlignmentResult] = {}
    for result in results:
        key = (result.pattern_path, result.memory_path)
        previous = unique.get(key)
        if previous is None or result.score > previous.score:
            unique[key] = result
    return sorted(
        unique.values(),
        key=lambda result: (result.score, len(result.memory_path), tuple(map(str, result.memory_path))),
        reverse=True,
    )


def _loop_count(state: _State, loop_node: Any) -> int:
    return sum(1 for pattern_node in state.pattern_path if pattern_node == loop_node)


def _loop_mistakes(
    state: _State,
    source: Any,
    target: Any,
    spec: _LoopSpec | _EdgeSpec,
) -> tuple[tuple[str, Any, Any, str], ...]:
    if spec.loop or target not in state.memory_path:
        return ()
    return (("edge", source, target, "loop_false"),)


def _loop_spec(pattern: nx.Graph, node: Any) -> _LoopSpec | None:
    if _has_edge(pattern, node, node):
        return _loop_spec_from_en(pattern, node, default=True)
    return _loop_spec_from_en(pattern, node, default=False)


def _loop_spec_from_en(pattern: nx.Graph, node: Any, *, default: bool) -> _LoopSpec | None:
    spec = _LoopSpec() if default else None
    for edge in _out_edges(pattern, node):
        edge_node = edge["target"]
        if not _is_en_node(pattern, edge_node) or not _has_edge(pattern, edge_node, node):
            continue
        limit = _limit_from_en(pattern, edge_node)
        spec = _LoopSpec(
            min_count=limit.min_count,
            max_count=limit.max_count,
            link_mode=_link_mode(pattern.nodes[edge_node], limit),
            direction=_direction_from_en(pattern, edge_node),
            loop=_loop_allowed_from_en(pattern, edge_node),
        )
    return spec


def _edge_spec_from_en(pattern: nx.Graph, edge_node: Any) -> _EdgeSpec:
    limit = _limit_from_en(pattern, edge_node)
    return _EdgeSpec(
        min_count=limit.min_count,
        max_count=limit.max_count,
        direction=_direction_from_en(pattern, edge_node),
        loop=_loop_allowed_from_en(pattern, edge_node),
    )


def _limit_from_en(pattern: nx.Graph, edge_node: Any) -> _LimitSpec:
    for edge in _out_edges(pattern, edge_node):
        count_node = edge["target"]
        if _is_count_node(pattern, count_node) or pattern.nodes[count_node].get("type") == "max_num":
            return _parse_limit(pattern.nodes[count_node].get("label"))
    return _LimitSpec()


def _direction_from_en(pattern: nx.Graph, edge_node: Any) -> str:
    for edge in _out_edges(pattern, edge_node):
        config_node = edge["target"]
        if pattern.nodes[config_node].get("type") == "connection_type":
            return _link_direction(pattern.nodes[config_node])
    return _link_direction(pattern.nodes[edge_node])


def _loop_allowed_from_en(pattern: nx.Graph, edge_node: Any) -> bool:
    for edge in _out_edges(pattern, edge_node):
        config_node = edge["target"]
        if pattern.nodes[config_node].get("type") == "loop":
            return _truthy(pattern.nodes[config_node].get("label"))
    return True


def _parse_limit(value: Any) -> _LimitSpec:
    text = str(value).strip()
    if text.lower() in {"all", "n", "*"}:
        return _LimitSpec(explicit_all=True)
    if text.startswith("<="):
        return _LimitSpec(max_count=int(text[2:]))
    if text.startswith("<"):
        return _LimitSpec(max_count=int(text[1:]))
    if text.startswith("="):
        return _LimitSpec(min_count=int(text[1:]), max_count=int(text[1:]))
    if text.startswith(">="):
        return _LimitSpec(min_count=int(text[2:]))
    if text.startswith(">"):
        return _LimitSpec(min_count=int(text[1:]))
    if text.isdigit():
        return _LimitSpec(max_count=int(text))
    return _LimitSpec()


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() not in {"false", "0", "no", "off"}


def _link_mode(data: dict[str, Any], limit: _LimitSpec) -> str:
    text = _policy_text(data)
    if "all" in text or limit.explicit_all:
        return "all"
    return "1"


def _link_direction(data: dict[str, Any]) -> str:
    text = _policy_text(data)
    if "parent" in text:
        return "parents"
    if "child" in text or "children" in text:
        return "children"
    if "link" in text:
        return "links"
    return "children"


def _policy_text(data: dict[str, Any]) -> str:
    return " ".join(str(data.get(key, "")) for key in ("label", "mode", "policy", "links")).lower()


def _after_loop_nodes(pattern: nx.Graph, loop_node: Any) -> list[Any]:
    return [
        edge["target"]
        for edge in _out_edges(pattern, loop_node)
        if edge["target"] != loop_node and not _is_meta_node(pattern, edge["target"])
    ]


def _loop_edge_data(pattern: nx.Graph, loop_node: Any) -> dict[str, Any]:
    direct = _edge_data_between(pattern, loop_node, loop_node)
    if direct:
        return direct
    for edge in _out_edges(pattern, loop_node):
        if _is_en_node(pattern, edge["target"]) and _has_edge(pattern, edge["target"], loop_node):
            return edge["data"]
    return {"type": "N"}


def _edge_data_between(pattern: nx.Graph, source: Any, target: Any) -> dict[str, Any]:
    if not _has_edge(pattern, source, target):
        return {"type": "N"}
    data = pattern.get_edge_data(source, target)
    if isinstance(pattern, (nx.MultiGraph, nx.MultiDiGraph)):
        first_key = next(iter(data))
        return dict(data[first_key])
    return dict(data)


def _memory_edges(graph: nx.Graph, node: Any, direction: str) -> list[dict[str, Any]]:
    if direction == "parents":
        return [
            {"source": node, "target": edge["source"], "key": edge["key"], "data": edge["data"]}
            for edge in _in_edges(graph, node)
        ]
    if direction == "links":
        seen: set[tuple[Any, Any]] = set()
        edges = []
        for edge in [
            *_out_edges(graph, node),
            *(
                {"source": node, "target": edge["source"], "key": edge["key"], "data": edge["data"]}
                for edge in _in_edges(graph, node)
            ),
        ]:
            key = (edge["source"], edge["target"])
            if key in seen:
                continue
            seen.add(key)
            edges.append(edge)
        return edges
    return _out_edges(graph, node)


def _is_meta_node(pattern: nx.Graph, node: Any) -> bool:
    data = pattern.nodes[node]
    return (
        _is_en_node(pattern, node)
        or _is_count_node(pattern, node)
        or data.get("type") in {"max_num", "connection_type", "loop"}
    )


def _is_en_node(pattern: nx.Graph, node: Any) -> bool:
    data = pattern.nodes[node]
    return data.get("type") == "En" or data.get("label") == "En"


def _is_count_node(pattern: nx.Graph, node: Any) -> bool:
    data = pattern.nodes[node]
    return data.get("type") in {"$N", "count", "max_num"} or str(data.get("label", "")).startswith(("<", "=", ">"))


def _has_edge(graph: nx.Graph, source: Any, target: Any) -> bool:
    return graph.has_edge(source, target)


def _choose_state(
    states: list[_State],
    action_stats: dict[tuple[Any, Any, Any, Any], tuple[int, float]],
    rng: random.Random,
) -> _State:
    unvisited = [
        state
        for state in states
        if not any(key[0] == state.pattern_node and key[2] == state.memory_node for key in action_stats)
    ]
    if unvisited:
        best_node_score = max(state.node_score for state in unvisited)
        return rng.choice([state for state in unvisited if state.node_score == best_node_score])
    best_node_score = max(state.node_score for state in states)
    strong_starts = [state for state in states if state.node_score == best_node_score]
    if strong_starts:
        return rng.choice(strong_starts)
    return rng.choice(states)


def _choose_action(
    actions: list[dict[str, Any]],
    action_stats: dict[tuple[Any, Any, Any, Any], tuple[int, float]],
    rng: random.Random,
) -> dict[str, Any]:
    scored = []
    for action in actions:
        visits, best_score = action_stats.get(_action_key(action), (0, 1.0))
        exploration = 1.0 / (visits + 1)
        local = action["node_match"] + action["edge_match"]
        scored.append((best_score + exploration + local, action))
    total = sum(max(score, 0.01) for score, _ in scored)
    point = rng.random() * total
    upto = 0.0
    for score, action in scored:
        upto += max(score, 0.01)
        if point <= upto:
            return action
    return scored[-1][1]


def _action_key(action: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    return (
        action["pattern_source"],
        action["pattern_target"],
        action["memory_source"],
        action["memory_target"],
    )


def _out_edges(graph: nx.Graph, node: Any) -> list[dict[str, Any]]:
    if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
        return [
            {"source": source, "target": target, "key": key, "data": dict(data)}
            for source, target, key, data in graph.out_edges(node, keys=True, data=True)
        ]
    return [
        {"source": source, "target": target, "key": None, "data": dict(data)}
        for source, target, data in graph.out_edges(node, data=True)
    ]


def _in_edges(graph: nx.Graph, node: Any) -> list[dict[str, Any]]:
    if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
        return [
            {"source": source, "target": target, "key": key, "data": dict(data)}
            for source, target, key, data in graph.in_edges(node, keys=True, data=True)
        ]
    return [
        {"source": source, "target": target, "key": None, "data": dict(data)}
        for source, target, data in graph.in_edges(node, data=True)
    ]
