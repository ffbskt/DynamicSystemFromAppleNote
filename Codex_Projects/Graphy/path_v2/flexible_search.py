from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx


WILDCARD = "$X"


@dataclass(frozen=True)
class FlexibleMatch:
    mapping: dict[Any, Any]
    path: tuple[Any, ...]
    cost: float
    score: float
    bindings: dict[tuple[str, str], str]
    mistakes: tuple[tuple[str, Any, Any, str], ...] = ()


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
class _LimitSpec:
    min_count: int = 0
    max_count: int | None = None
    explicit_all: bool = False


@dataclass(frozen=True)
class _NodeCheck:
    bindings: dict[tuple[str, str], str]
    cost: float
    exact: int
    total: int


def memory_json_graph(path: str | Path, *, limit: int | None = None) -> nx.DiGraph:
    data = json.loads(Path(path).read_text())
    memory = data["memory_graph"] if "memory_graph" in data else data
    nodes = memory["nodes"][:limit]
    graph = nx.DiGraph()
    kept = {node["id"] for node in nodes}

    for node in nodes:
        attrs = {key: value for key, value in node.items() if key != "id"}
        graph.add_node(node["id"], **attrs)

    for edge in memory["edges"]:
        if edge["from"] not in kept or edge["to"] not in kept:
            continue
        attrs = {key: value for key, value in edge.items() if key not in {"from", "to"}}
        graph.add_edge(edge["from"], edge["to"], **attrs)
    return graph


def path_pattern(start_label: str, end_label: str, *, start_type: str = "act", end_type: str = "act") -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("start", label=start_label, type=start_type)
    pattern.add_node("x", label=WILDCARD, type=WILDCARD)
    pattern.add_node("end", label=end_label, type=end_type)
    pattern.add_edge("start", "x", type="N")
    pattern.add_edge("x", "x", type="N")
    pattern.add_edge("x", "end", type="N")
    return pattern


def flexible_search(
    memory: nx.DiGraph,
    pattern: nx.DiGraph,
    *,
    edge_type: str = "N",
    max_length: int = 100,
    max_window: int = 100,
) -> list[FlexibleMatch]:
    pattern_nodes = _linear_pattern_nodes(pattern)
    loop_specs = {node: _loop_spec(pattern, node) for node in pattern_nodes}
    edge_specs = _linear_edge_specs(pattern, pattern_nodes)
    matches: list[FlexibleMatch] = []

    first_pattern = pattern_nodes[0]
    for memory_node in memory.nodes:
        start_check = _match_node(pattern.nodes[first_pattern], memory.nodes[memory_node], {})
        if start_check is None:
            continue
        window = _bfs_window(memory, memory_node, edge_type=edge_type, max_nodes=max_window)
        _dfs(
            memory,
            pattern,
            pattern_nodes,
            loop_specs,
            edge_specs,
            edge_type,
            max_length,
            window,
            current=memory_node,
            next_pattern_index=1,
            mapping={first_pattern: memory_node},
            path=(memory_node,),
            bindings=start_check.bindings,
            cost=start_check.cost,
            exact=start_check.exact,
            total=start_check.total,
            mistakes=(),
            out=matches,
        )

    unique_matches = _dedupe_matches(matches)
    unique_matches.sort(key=lambda item: (item.cost, len(item.path), tuple(map(str, item.path))))
    return unique_matches


def _dfs(
    memory: nx.DiGraph,
    pattern: nx.DiGraph,
    pattern_nodes: list[Any],
    loop_specs: dict[Any, _LoopSpec | None],
    edge_specs: dict[tuple[Any, Any], _EdgeSpec],
    edge_type: str,
    max_length: int,
    window: set[Any],
    *,
    current: Any,
    next_pattern_index: int,
    mapping: dict[Any, Any],
    path: tuple[Any, ...],
    bindings: dict[tuple[str, str], str],
    cost: float,
    exact: int,
    total: int,
    mistakes: tuple[tuple[str, Any, Any, str], ...],
    out: list[FlexibleMatch],
) -> None:
    if next_pattern_index >= len(pattern_nodes):
        score_total = total + len(mistakes)
        score = exact / score_total if score_total else 0.0
        out.append(FlexibleMatch(dict(mapping), path, cost, score, dict(bindings), mistakes))
        return
    if len(path) >= max_length:
        return

    next_pattern = pattern_nodes[next_pattern_index]
    loop_spec = loop_specs[next_pattern]
    if loop_spec is not None:
        after_loop_index = next_pattern_index + 1
        added_before = len(out)
        for target in _successors(memory, current, edge_type):
            if target not in window:
                continue
            _try_exit_loop(
                memory,
                pattern,
                pattern_nodes,
                loop_specs,
                edge_specs,
                edge_type,
                max_length,
                window,
                current=target,
                loop_pattern=next_pattern,
                after_loop_index=after_loop_index,
                mapping=mapping,
                path=path,
                bindings=bindings,
                cost=cost,
                exact=exact,
                total=total,
                mistakes=mistakes,
                out=out,
            )
        if len(out) > added_before:
            return

        loop_items = mapping.get(next_pattern, ())
        loop_items = loop_items if isinstance(loop_items, tuple) else (loop_items,)
        if loop_spec.max_count is not None and len(loop_items) >= loop_spec.max_count:
            return
        if loop_spec.link_mode == "all":
            _consume_all_loop_links(
                memory,
                pattern,
                pattern_nodes,
                loop_specs,
                edge_specs,
                edge_type,
                max_length,
                window,
                loop_spec,
                current=current,
                loop_pattern=next_pattern,
                next_pattern_index=next_pattern_index,
                mapping=mapping,
                path=path,
                bindings=bindings,
                cost=cost,
                exact=exact,
                total=total,
                mistakes=mistakes,
                out=out,
            )
            return

        for target in _loop_neighbors(memory, current, edge_type, loop_spec):
            if target not in window:
                continue
            check = _match_node(pattern.nodes[next_pattern], memory.nodes[target], bindings)
            if check is None:
                continue
            next_cost, next_mistakes = _apply_loop_policy(
                cost + check.cost,
                mistakes,
                path,
                current,
                target,
                loop_spec.loop,
            )
            next_mapping = dict(mapping)
            next_mapping[next_pattern] = loop_items + (target,)
            _dfs(
                memory,
                pattern,
                pattern_nodes,
                loop_specs,
                edge_specs,
                edge_type,
                max_length,
                window,
                current=target,
                next_pattern_index=next_pattern_index,
                mapping=next_mapping,
                path=path + (target,),
                bindings=check.bindings,
                cost=next_cost,
                exact=exact + check.exact,
                total=total + check.total,
                mistakes=next_mistakes,
                out=out,
            )
        return

    edge_spec = edge_specs.get((pattern_nodes[next_pattern_index - 1], next_pattern), _EdgeSpec())
    candidates = []
    if edge_spec.max_count == 0:
        return
    for target in _edge_neighbors(memory, current, edge_type, edge_spec):
        if target not in window:
            continue
        check = _match_node(pattern.nodes[next_pattern], memory.nodes[target], bindings)
        if check is None:
            continue
        candidates.append((target, check))
        if edge_spec.max_count is not None and len(candidates) >= edge_spec.max_count:
            break
    if len(candidates) < edge_spec.min_count:
        return
    for target, check in candidates:
        next_cost, next_mistakes = _apply_loop_policy(
            cost + check.cost,
            mistakes,
            path,
            current,
            target,
            edge_spec.loop,
        )
        next_mapping = dict(mapping)
        next_mapping[next_pattern] = target
        _dfs(
            memory,
            pattern,
            pattern_nodes,
            loop_specs,
            edge_specs,
            edge_type,
            max_length,
            window,
            current=target,
            next_pattern_index=next_pattern_index + 1,
            mapping=next_mapping,
            path=path + (target,),
            bindings=check.bindings,
            cost=next_cost,
            exact=exact + check.exact,
            total=total + check.total,
            mistakes=next_mistakes,
            out=out,
        )


def _consume_all_loop_links(
    memory: nx.DiGraph,
    pattern: nx.DiGraph,
    pattern_nodes: list[Any],
    loop_specs: dict[Any, _LoopSpec | None],
    edge_specs: dict[tuple[Any, Any], _EdgeSpec],
    edge_type: str,
    max_length: int,
    window: set[Any],
    loop_spec: _LoopSpec,
    *,
    current: Any,
    loop_pattern: Any,
    next_pattern_index: int,
    mapping: dict[Any, Any],
    path: tuple[Any, ...],
    bindings: dict[tuple[str, str], str],
    cost: float,
    exact: int,
    total: int,
    mistakes: tuple[tuple[str, Any, Any, str], ...],
    out: list[FlexibleMatch],
) -> None:
    loop_items = mapping.get(loop_pattern, ())
    loop_items = loop_items if isinstance(loop_items, tuple) else (loop_items,)
    remaining = None if loop_spec.max_count is None else loop_spec.max_count - len(loop_items)
    if remaining is not None and remaining <= 0:
        return

    checked = []
    next_bindings = dict(bindings)
    next_cost = cost
    next_exact = exact
    next_total = total
    next_mistakes = mistakes
    for target in _loop_neighbors(memory, current, edge_type, loop_spec):
        if target not in window:
            continue
        check = _match_node(pattern.nodes[loop_pattern], memory.nodes[target], next_bindings)
        if check is None:
            continue
        next_cost, next_mistakes = _apply_loop_policy(
            next_cost + check.cost,
            next_mistakes,
            path,
            current,
            target,
            loop_spec.loop,
        )
        checked.append((target, check))
        next_bindings = check.bindings
        next_exact += check.exact
        next_total += check.total
        if remaining is not None and len(checked) >= remaining:
            break

    if not checked:
        return

    consumed = tuple(target for target, _ in checked)
    next_mapping = dict(mapping)
    next_mapping[loop_pattern] = loop_items + consumed
    next_path = path + consumed
    if len(next_path) > max_length:
        return

    for target, _ in checked:
        _dfs(
            memory,
            pattern,
            pattern_nodes,
            loop_specs,
            edge_specs,
            edge_type,
            max_length,
            window,
            current=target,
            next_pattern_index=next_pattern_index,
            mapping=next_mapping,
            path=next_path,
            bindings=next_bindings,
            cost=next_cost,
            exact=next_exact,
            total=next_total,
            mistakes=next_mistakes,
            out=out,
        )


def _dedupe_matches(matches: list[FlexibleMatch]) -> list[FlexibleMatch]:
    unique: dict[tuple[Any, ...], FlexibleMatch] = {}
    for match in matches:
        key = (
            match.path,
            tuple(
                sorted(
                    (
                        str(pattern_node),
                        tuple(value) if isinstance(value, tuple) else (value,),
                    )
                    for pattern_node, value in match.mapping.items()
                )
            ),
        )
        previous = unique.get(key)
        if previous is None or match.cost < previous.cost:
            unique[key] = match
    return list(unique.values())


def _apply_loop_policy(
    cost: float,
    mistakes: tuple[tuple[str, Any, Any, str], ...],
    path: tuple[Any, ...],
    source: Any,
    target: Any,
    loop_allowed: bool,
) -> tuple[float, tuple[tuple[str, Any, Any, str], ...]]:
    if loop_allowed or target not in path:
        return cost, mistakes
    mistake = ("edge", source, target, "loop_false")
    return cost + 1.0, (*mistakes, mistake)


def _try_exit_loop(
    memory: nx.DiGraph,
    pattern: nx.DiGraph,
    pattern_nodes: list[Any],
    loop_specs: dict[Any, _LoopSpec | None],
    edge_specs: dict[tuple[Any, Any], _EdgeSpec],
    edge_type: str,
    max_length: int,
    window: set[Any],
    *,
    current: Any,
    loop_pattern: Any,
    after_loop_index: int,
    mapping: dict[Any, Any],
    path: tuple[Any, ...],
    bindings: dict[tuple[str, str], str],
    cost: float,
    exact: int,
    total: int,
    mistakes: tuple[tuple[str, Any, Any, str], ...],
    out: list[FlexibleMatch],
) -> None:
    loop_spec = loop_specs[loop_pattern]
    loop_items = mapping.get(loop_pattern, ())
    loop_items = loop_items if isinstance(loop_items, tuple) else (loop_items,)
    if loop_spec is None or len(loop_items) < loop_spec.min_count:
        return
    if after_loop_index >= len(pattern_nodes):
        _dfs(
            memory,
            pattern,
            pattern_nodes,
            loop_specs,
            edge_specs,
            edge_type,
            max_length,
            window,
            current=current,
            next_pattern_index=after_loop_index,
            mapping=mapping,
            path=path,
            bindings=bindings,
            cost=cost,
            exact=exact,
            total=total,
            mistakes=mistakes,
            out=out,
        )
        return

    after_loop = pattern_nodes[after_loop_index]
    check = _match_node(pattern.nodes[after_loop], memory.nodes[current], bindings)
    if check is None:
        return
    next_cost, next_mistakes = _apply_loop_policy(
        cost + check.cost,
        mistakes,
        path,
        path[-1] if path else current,
        current,
        loop_spec.loop,
    )
    next_mapping = dict(mapping)
    next_mapping[after_loop] = current
    _dfs(
        memory,
        pattern,
        pattern_nodes,
        loop_specs,
        edge_specs,
        edge_type,
        max_length,
        window,
        current=current,
        next_pattern_index=after_loop_index + 1,
        mapping=next_mapping,
        path=path + (current,),
        bindings=check.bindings,
        cost=next_cost,
        exact=exact + check.exact,
        total=total + check.total,
        mistakes=next_mistakes,
        out=out,
    )


def _linear_pattern_nodes(pattern: nx.DiGraph) -> list[Any]:
    data_nodes = [node for node in pattern.nodes if not _is_meta_node(pattern, node)]
    stepped_targets = {
        target
        for source in data_nodes
        for target in _next_data_nodes(pattern, source, data_nodes)
    }
    starts = [
        node
        for node in data_nodes
        if node not in stepped_targets
    ]
    if len(starts) != 1:
        raise ValueError("pattern must have exactly one data-node start")

    ordered = [starts[0]]
    seen = {starts[0]}
    while True:
        current = ordered[-1]
        next_nodes = _next_data_nodes(pattern, current, data_nodes)
        if not next_nodes:
            break
        if len(next_nodes) != 1:
            raise ValueError("path_v2 supports one linear forward branch for now")
        target = next_nodes[0]
        if target in seen:
            raise ValueError("path_v2 supports loops only through self-loop or En loop markers")
        ordered.append(target)
        seen.add(target)
    return ordered


def _linear_edge_specs(pattern: nx.DiGraph, pattern_nodes: list[Any]) -> dict[tuple[Any, Any], _EdgeSpec]:
    return {
        (source, target): _edge_spec(pattern, source, target)
        for source, target in zip(pattern_nodes, pattern_nodes[1:])
    }


def _next_data_nodes(pattern: nx.DiGraph, node: Any, data_nodes: list[Any]) -> list[Any]:
    outputs = []
    for _, target in pattern.out_edges(node):
        if target == node:
            continue
        if target in data_nodes:
            outputs.append(target)
            continue
        if _is_en_node(pattern, target):
            outputs.extend(
                data_target
                for _, data_target in pattern.out_edges(target)
                if data_target in data_nodes and data_target != node
            )
    return outputs


def _edge_spec(pattern: nx.DiGraph, source: Any, target: Any) -> _EdgeSpec:
    for _, maybe_en in pattern.out_edges(source):
        if _is_en_node(pattern, maybe_en) and pattern.has_edge(maybe_en, target):
            limit = _limit_from_en(pattern, maybe_en)
            return _EdgeSpec(
                min_count=limit.min_count,
                max_count=limit.max_count,
                direction=_direction_from_en(pattern, maybe_en),
                loop=_loop_allowed_from_en(pattern, maybe_en),
            )
    return _EdgeSpec()


def _loop_spec(pattern: nx.DiGraph, node: Any) -> _LoopSpec | None:
    if pattern.has_edge(node, node):
        return _loop_spec_from_en(pattern, node, default=True)
    spec = _loop_spec_from_en(pattern, node, default=False)
    if spec is not None:
        return spec
    return None


def _loop_spec_from_en(pattern: nx.DiGraph, node: Any, *, default: bool) -> _LoopSpec | None:
    spec = _LoopSpec() if default else None
    for _, edge_node in pattern.out_edges(node):
        if not _is_en_node(pattern, edge_node) or not pattern.has_edge(edge_node, node):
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


def _limit_from_en(pattern: nx.DiGraph, edge_node: Any) -> _LimitSpec:
    for _, count_node in pattern.out_edges(edge_node):
        if _is_count_node(pattern, count_node) or pattern.nodes[count_node].get("type") == "max_num":
            return _parse_limit(pattern.nodes[count_node].get("label"))
    return _LimitSpec()


def _direction_from_en(pattern: nx.DiGraph, edge_node: Any) -> str:
    for _, config_node in pattern.out_edges(edge_node):
        if pattern.nodes[config_node].get("type") == "connection_type":
            return _link_direction(pattern.nodes[config_node])
    return _link_direction(pattern.nodes[edge_node])


def _loop_allowed_from_en(pattern: nx.DiGraph, edge_node: Any) -> bool:
    for _, config_node in pattern.out_edges(edge_node):
        if pattern.nodes[config_node].get("type") == "loop":
            return _truthy(pattern.nodes[config_node].get("label"))
    return True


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
    return " ".join(
        str(data.get(key, ""))
        for key in ("label", "mode", "policy", "links")
    ).lower()


def _loop_neighbors(graph: nx.DiGraph, node: Any, edge_type: str, loop_spec: _LoopSpec) -> list[Any]:
    if loop_spec.direction == "parents":
        return _predecessors(graph, node, edge_type)
    if loop_spec.direction == "links":
        seen = []
        for target in [*_successors(graph, node, edge_type), *_predecessors(graph, node, edge_type)]:
            if target not in seen:
                seen.append(target)
        return seen
    return _successors(graph, node, edge_type)


def _edge_neighbors(graph: nx.DiGraph, node: Any, edge_type: str, edge_spec: _EdgeSpec) -> list[Any]:
    if edge_spec.direction == "parents":
        return _predecessors(graph, node, edge_type)
    if edge_spec.direction == "links":
        seen = []
        for target in [*_successors(graph, node, edge_type), *_predecessors(graph, node, edge_type)]:
            if target not in seen:
                seen.append(target)
        return seen
    return _successors(graph, node, edge_type)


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


def _match_node(
    pattern_data: dict[str, Any],
    memory_data: dict[str, Any],
    bindings: dict[tuple[str, str], str],
) -> _NodeCheck | None:
    next_bindings = dict(bindings)
    cost = 0.0
    exact = 0
    total = 0
    for key, pattern_value in pattern_data.items():
        if key in {"pos"}:
            continue
        total += 1
        memory_value = str(memory_data.get(key))
        pattern_text = str(pattern_value)
        if pattern_text == WILDCARD:
            cost += 1.0
            continue
        if _is_named_wildcard(pattern_text):
            binding_key = (key, pattern_text)
            bound = next_bindings.get(binding_key)
            if bound is not None and bound != memory_value:
                return None
            next_bindings[binding_key] = memory_value
            cost += 0.25
            continue
        if pattern_text != memory_value:
            return None
        exact += 1
    return _NodeCheck(next_bindings, cost, exact, total)


def _successors(graph: nx.DiGraph, node: Any, edge_type: str) -> list[Any]:
    return [
        target
        for _, target, data in graph.out_edges(node, data=True)
        if str(data.get("type")) == edge_type
    ]


def _predecessors(graph: nx.DiGraph, node: Any, edge_type: str) -> list[Any]:
    return [
        source
        for source, _, data in graph.in_edges(node, data=True)
        if str(data.get("type")) == edge_type
    ]


def _bfs_window(graph: nx.DiGraph, source: Any, *, edge_type: str, max_nodes: int) -> set[Any]:
    window = {source}
    queue = [source]
    while queue and len(window) < max_nodes:
        node = queue.pop(0)
        for target in _successors(graph, node, edge_type):
            if target in window:
                continue
            window.add(target)
            queue.append(target)
            if len(window) >= max_nodes:
                break
    return window


def _is_named_wildcard(value: str) -> bool:
    return value.startswith(WILDCARD) and value != WILDCARD


def _is_meta_node(pattern: nx.DiGraph, node: Any) -> bool:
    data = pattern.nodes[node]
    return (
        _is_en_node(pattern, node)
        or _is_count_node(pattern, node)
        or data.get("type") in {"max_num", "connection_type", "loop"}
    )


def _is_en_node(pattern: nx.DiGraph, node: Any) -> bool:
    data = pattern.nodes[node]
    return data.get("type") == "En" or data.get("label") == "En"


def _is_count_node(pattern: nx.DiGraph, node: Any) -> bool:
    data = pattern.nodes[node]
    return data.get("type") in {"$N", "count", "max_num"} or str(data.get("label", "")).startswith(("<", "=", ">"))
