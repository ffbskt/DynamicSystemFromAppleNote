from __future__ import annotations

from typing import Any, Callable, Iterable


def ALL(items: Iterable[Any]) -> list[Any]:
    """Use every item from a match result."""
    return list(items)


def OR(*groups: Iterable[Any], key: Callable[[Any], Any] | None = None) -> list[Any]:
    """Union alternatives while preserving first-seen order."""
    key = (lambda item: item) if key is None else key
    result = []
    seen = set()
    for group in groups:
        for item in group:
            item_key = key(item)
            if item_key in seen:
                continue
            seen.add(item_key)
            result.append(item)
    return result


def AND(*groups: Iterable[Any], key: Callable[[Any], Any] | None = None) -> list[Any]:
    """Intersect alternatives, ordered like the first group."""
    if not groups:
        return []
    key = (lambda item: item) if key is None else key
    group_lists = [list(group) for group in groups]
    common = set(key(item) for item in group_lists[0])
    for group in group_lists[1:]:
        common &= {key(item) for item in group}
    return [item for item in group_lists[0] if key(item) in common]


def apply_logic(name: str, *groups: Iterable[Any]) -> list[Any]:
    if name == "ALL":
        if len(groups) != 1:
            raise ValueError("ALL expects one group")
        return ALL(groups[0])
    if name == "OR":
        return OR(*groups)
    if name == "AND":
        return AND(*groups)
    raise ValueError(f"unknown logic operator: {name}")
