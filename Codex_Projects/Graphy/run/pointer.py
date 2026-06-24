from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

import networkx as nx

from joined_memory import MEMORY_TYPES


TYPE_ORDER = {"act": 0, "obs": 1, "rew": 2, "done": 3}


@dataclass(frozen=True)
class PointerGoal:
    """Small RL-style goal descriptor for the memory pointer."""

    kind: str = "find_new_obs"
    target_type: str | None = None
    target_label: str | None = None


@dataclass(frozen=True)
class PointerVisionStats:
    pointer_name: str
    pointer_node: str
    state_node: str
    pattern_node: str
    ep_node: str
    matched_nodes: int
    window_nodes: int
    ea_nodes: int
    created_nodes: int
    created_edges: int


@dataclass(frozen=True)
class PointerPattern:
    """One pattern pointer over the current memory state."""

    name: str
    label: str
    node_type: str
    match_label: str | None
    match_type: str | None


@dataclass(frozen=True)
class PointerTrajectory:
    """One stopped moving-pointer trajectory."""

    pointer_name: str
    path: tuple[str, ...]
    edge_roles: tuple[str, ...]
    edge_types: tuple[str, ...]
    signature: tuple[tuple[str, str, str], ...]
    stop_reason: str
    cost: float

    @property
    def length(self) -> int:
        return len(self.edge_roles)


@dataclass(frozen=True)
class PointerTrajectorySummary:
    pointer_name: str
    trajectory_count: int
    glued_trajectory_count: int
    longest: PointerTrajectory | None
    start_nodes: int = 0
    motion_count: int = 0
    energy_score: float = 0.0
    created_nodes: int = 0
    created_edges: int = 0


@dataclass
class PointerAgent:
    """Self-contained pointer agent with its own starts, memory, and motion."""

    pattern: PointerPattern
    source_node: str
    context_nodes: tuple[str, ...]
    start_nodes: tuple[str, ...]
    step_cost: float = -0.001
    max_moves: int | None = None
    trajectories: list[PointerTrajectory] = field(default_factory=list)
    motion_count: int = 0
    energy_score: float = 0.0

    @classmethod
    def from_pattern(
        cls,
        graph: nx.MultiDiGraph,
        pattern: PointerPattern,
        *,
        source_node: str,
        context_nodes: list[str] | tuple[str, ...],
        step_cost: float = -0.001,
        max_moves: int | None = None,
    ) -> "PointerAgent":
        starts = vision_pattern_nodes(graph, pattern, context_nodes=context_nodes)
        return cls(
            pattern=pattern,
            source_node=source_node,
            context_nodes=tuple(context_nodes),
            start_nodes=tuple(starts),
            step_cost=step_cost,
            max_moves=max_moves,
        )

    @property
    def pointer_name(self) -> str:
        return self.pattern.name

    def glue_pattern(self, graph: nx.MultiDiGraph) -> PointerVisionStats:
        """Create this agent's one-node pattern/Ea glue."""
        return glue_pointer_pattern(
            graph,
            self.source_node,
            self.pattern,
            self.start_nodes,
            window_nodes=len(self.context_nodes),
        )

    def move(self, graph: nx.MultiDiGraph) -> list[PointerTrajectory]:
        """Move from every start node, split on branches, and remember all paths."""
        self.trajectories = _move_pointer_agent(graph, self)
        self.motion_count = sum(trajectory.length for trajectory in self.trajectories)
        self.energy_score = round(self.motion_count * self.step_cost, 12)
        return self.trajectories

    def trajectory_groups(self, graph: nx.MultiDiGraph) -> dict[tuple[tuple[str, str, str], ...], list[PointerTrajectory]]:
        if not self.trajectories:
            self.move(graph)
        return _group_trajectories(self.trajectories)

    def summary(self, graph: nx.MultiDiGraph, *, created_nodes: int = 0, created_edges: int = 0) -> PointerTrajectorySummary:
        if not self.trajectories:
            self.move(graph)
        groups = _group_trajectories(self.trajectories)
        return PointerTrajectorySummary(
            pointer_name=self.pointer_name,
            trajectory_count=len(self.trajectories),
            glued_trajectory_count=len(groups),
            longest=_longest_trajectory(graph, self.trajectories),
            start_nodes=len(self.start_nodes),
            motion_count=self.motion_count,
            energy_score=self.energy_score,
            created_nodes=created_nodes,
            created_edges=created_edges,
        )

    def glue_trajectories(self, graph: nx.MultiDiGraph) -> PointerTrajectorySummary:
        """Group equal trajectories and create trajectory Ep/Ea glue."""
        if not self.trajectories:
            self.move(graph)
        created_nodes, created_edges = _glue_trajectory_groups(graph, self.pattern, self.trajectories)
        return self.summary(graph, created_nodes=created_nodes, created_edges=created_edges)


@dataclass
class MemoryPointer:
    """Pointer controller standing on a memory state and spawning pointer agents."""

    current_node: str
    goal: PointerGoal
    window_size: int = 300

    @classmethod
    def start(
        cls,
        graph: nx.MultiDiGraph,
        *,
        goal: PointerGoal | None = None,
        window_size: int = 300,
    ) -> "MemoryPointer":
        """Start on the latest observation, falling back to the latest memory node."""
        current_node = latest_memory_node(graph, node_type="obs") or latest_memory_node(graph)
        if current_node is None:
            raise ValueError("cannot start pointer on an empty memory graph")
        return cls(current_node=current_node, goal=goal or PointerGoal(), window_size=window_size)

    def state_node(self, graph: nx.MultiDiGraph) -> str:
        """Return the observation node that represents the pointer's current state."""
        return observation_state_node(graph, self.current_node)

    def current_obs(self, graph: nx.MultiDiGraph) -> str | None:
        """Return current observation label when the pointer state is an observation."""
        state = self.state_node(graph)
        data = graph.nodes[state]
        return str(data.get("label")) if data.get("type") == "obs" else None

    def context(self, graph: nx.MultiDiGraph) -> list[str]:
        """Return memory nodes visible from the pointer."""
        return memory_context_window(graph, self.state_node(graph), limit=self.window_size)

    def vision(self, graph: nx.MultiDiGraph) -> list[str]:
        """Return nodes with the same type/label as the current state inside context."""
        state = self.state_node(graph)
        return vision_same_nodes(graph, state, context_nodes=self.context(graph))

    def glue_vision(self, graph: nx.MultiDiGraph) -> PointerVisionStats:
        """Create an Ep/Ea/pattern object for what the pointer currently sees."""
        state = self.state_node(graph)
        context_nodes = self.context(graph)
        matches = vision_same_nodes(graph, state, context_nodes=context_nodes)
        return glue_pointer_vision(graph, state, matches, window_nodes=len(context_nodes))

    def pattern_collection(self, graph: nx.MultiDiGraph) -> list[PointerPattern]:
        """Return exact, type-wildcard, and fully-wildcard pattern pointers."""
        return pointer_pattern_collection(graph, self.state_node(graph))

    def agents(self, graph: nx.MultiDiGraph) -> list[PointerAgent]:
        """Return self-contained pointer agents for the current memory context."""
        state = self.state_node(graph)
        context_nodes = self.context(graph)
        return [
            PointerAgent.from_pattern(graph, pattern, source_node=state, context_nodes=context_nodes)
            for pattern in self.pattern_collection(graph)
        ]

    def glue_collection(self, graph: nx.MultiDiGraph) -> list[PointerVisionStats]:
        """Create glue for all one-node pointer patterns."""
        return [agent.glue_pattern(graph) for agent in self.agents(graph)]

    def trajectory_collection(self, graph: nx.MultiDiGraph) -> list[PointerTrajectorySummary]:
        """Move every pointer pattern through memory and summarize stopped trajectories."""
        return [agent.summary(graph) for agent in self.agents(graph)]

    def glue_trajectory_collection(self, graph: nx.MultiDiGraph) -> list[PointerTrajectorySummary]:
        """Move, group equal trajectories, and add Ep/Ea glue for every group."""
        agents = self.agents(graph)
        for agent in agents:
            agent.glue_pattern(graph)
        return [agent.glue_trajectories(graph) for agent in agents]


def latest_memory_node(graph: nx.MultiDiGraph, *, node_type: str | None = None) -> str | None:
    """Return the latest concrete memory node, optionally restricted by type."""
    candidates = [
        node
        for node, data in graph.nodes(data=True)
        if _is_memory_node(data) and (node_type is None or data.get("type") == node_type)
    ]
    return max(candidates, key=lambda node: _node_order(graph, node)) if candidates else None


def observation_state_node(graph: nx.MultiDiGraph, node: str) -> str:
    """Normalize act/obs/rew/done position to the observation state for that event."""
    if node not in graph:
        raise ValueError(f"node is not in graph: {node}")
    node_type = graph.nodes[node].get("type")
    if node_type == "obs":
        return node
    if node_type == "rew":
        obs = _incoming_by_role(graph, node, "obs_rew")
        return obs or node
    if node_type == "done":
        rew = _incoming_by_role(graph, node, "rew_done")
        obs = _incoming_by_role(graph, rew, "obs_rew") if rew is not None else None
        return obs or node
    if node_type == "act":
        obs = _first_successor_by_role(graph, node, "act_obs")
        return obs or node
    return node


def memory_context_window(
    graph: nx.MultiDiGraph,
    center: str,
    *,
    limit: int = 300,
    edge_type: str = "N",
) -> list[str]:
    """Breadth-first memory window around `center`, using semantic memory edges."""
    if limit <= 0:
        return []
    if center not in graph:
        raise ValueError(f"center is not in graph: {center}")

    seen = {center}
    queue: deque[str] = deque([center])
    window: list[str] = []

    while queue and len(window) < limit:
        node = queue.popleft()
        if _is_memory_node(graph.nodes[node]):
            window.append(node)

        for neighbor in _memory_neighbors(graph, node, edge_type=edge_type):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append(neighbor)

    return window


def vision_same_nodes(
    graph: nx.MultiDiGraph,
    source_node: str,
    *,
    context_nodes: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return visible nodes with the same concrete type and label as `source_node`."""
    if source_node not in graph:
        raise ValueError(f"source node is not in graph: {source_node}")
    source_data = graph.nodes[source_node]
    source_type = source_data.get("type")
    source_label = str(source_data.get("label"))
    if context_nodes is None:
        context_nodes = memory_context_window(graph, source_node)

    return [
        node
        for node in sorted(context_nodes, key=lambda item: _node_order(graph, item))
        if graph.nodes[node].get("type") == source_type
        and str(graph.nodes[node].get("label")) == source_label
        and not graph.nodes[node].get("is_pattern")
    ]


def pointer_pattern_collection(graph: nx.MultiDiGraph, source_node: str) -> list[PointerPattern]:
    """Build the three basic one-node pointer patterns from current state."""
    if source_node not in graph:
        raise ValueError(f"source node is not in graph: {source_node}")
    source_data = graph.nodes[source_node]
    current_label = str(source_data.get("label"))
    current_type = str(source_data.get("type"))
    return [
        PointerPattern(
            name="pointer1_exact",
            label=current_label,
            node_type=current_type,
            match_label=current_label,
            match_type=current_type,
        ),
        PointerPattern(
            name="pointer2_type_wildcard",
            label="$X",
            node_type=current_type,
            match_label=None,
            match_type=current_type,
        ),
        PointerPattern(
            name="pointer3_any_wildcard",
            label="$X",
            node_type="$X",
            match_label=None,
            match_type=None,
        ),
    ]


def vision_pattern_nodes(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    *,
    context_nodes: list[str] | tuple[str, ...],
) -> list[str]:
    """Return context nodes matched by a pointer pattern."""
    matches = []
    for node in sorted(context_nodes, key=lambda item: _node_order(graph, item)):
        data = graph.nodes[node]
        if not _is_memory_node(data):
            continue
        if pattern.match_type is not None and data.get("type") != pattern.match_type:
            continue
        if pattern.match_label is not None and str(data.get("label")) != pattern.match_label:
            continue
        matches.append(node)
    return matches


def glue_pointer_vision(
    graph: nx.MultiDiGraph,
    source_node: str,
    matched_nodes: list[str] | tuple[str, ...],
    *,
    window_nodes: int | None = None,
) -> PointerVisionStats:
    """Glue visible same nodes to one local pattern object.

    The ids intentionally match `joined_memory.glue_one_node_patterns`, so pointer
    vision can grow into the same Ep/Ea layer used by the rest of the run tools.
    """
    if source_node not in graph:
        raise ValueError(f"source node is not in graph: {source_node}")
    source_data = graph.nodes[source_node]
    pattern = PointerPattern(
        name="pointer1_exact",
        label=str(source_data.get("label")),
        node_type=str(source_data.get("type")),
        match_label=str(source_data.get("label")),
        match_type=str(source_data.get("type")),
    )
    return glue_pointer_pattern(graph, source_node, pattern, matched_nodes, window_nodes=window_nodes)


def glue_pointer_pattern(
    graph: nx.MultiDiGraph,
    source_node: str,
    pattern: PointerPattern,
    matched_nodes: list[str] | tuple[str, ...],
    *,
    window_nodes: int | None = None,
) -> PointerVisionStats:
    """Glue visible nodes to one pointer pattern object."""
    if source_node not in graph:
        raise ValueError(f"source node is not in graph: {source_node}")
    ep_node = _pattern_ep_id(pattern)
    pattern_node = _pointer_pattern_node_id(pattern)

    created_nodes = 0
    created_edges = 0
    if ep_node not in graph:
        graph.add_node(
            ep_node,
            label="$Ep",
            type="$Ep",
            pattern_type=pattern.name,
            pattern_label=pattern.label,
            pattern_node_type=pattern.node_type,
            match_label=pattern.match_label,
            match_type=pattern.match_type,
        )
        created_nodes += 1
    if pattern_node not in graph:
        graph.add_node(
            pattern_node,
            label=pattern.label,
            type=pattern.node_type,
            is_pattern=True,
            pattern_type=pattern.name,
            pattern_label=pattern.label,
            pattern_node_type=pattern.node_type,
            match_label=pattern.match_label,
            match_type=pattern.match_type,
        )
        created_nodes += 1
    if not _has_edge(graph, ep_node, pattern_node, edge_type="T", role="pattern"):
        graph.add_edge(ep_node, pattern_node, type="T", role="pattern")
        created_edges += 1

    ea_nodes = 0
    for memory_node in sorted(set(matched_nodes), key=lambda item: _node_order(graph, item)):
        if memory_node not in graph:
            raise ValueError(f"matched node is not in graph: {memory_node}")
        memory_data = graph.nodes[memory_node]
        if pattern.match_type is not None and memory_data.get("type") != pattern.match_type:
            raise ValueError(f"matched node does not match pointer type: {memory_node}")
        if pattern.match_label is not None and str(memory_data.get("label")) != pattern.match_label:
            raise ValueError(f"matched node does not match pointer label: {memory_node}")

        ea_node = _pattern_ea_id(pattern, memory_node)
        if ea_node not in graph:
            graph.add_node(
                ea_node,
                label="$Ea",
                type="$Ea",
                pattern_type=pattern.name,
                pattern_label=pattern.label,
                pattern_node_type=pattern.node_type,
                memory_node=memory_node,
                created_by="pointer_vision",
            )
            created_nodes += 1
        ea_nodes += 1

        if not _has_edge(graph, memory_node, ea_node, edge_type="T", role="Ea"):
            graph.add_edge(memory_node, ea_node, type="T", role="Ea", created_by="pointer_vision")
            created_edges += 1
        if not _has_edge(graph, ea_node, ep_node, edge_type="T", role="Ep"):
            graph.add_edge(ea_node, ep_node, type="T", role="Ep", created_by="pointer_vision")
            created_edges += 1
        if not _has_edge(graph, ea_node, pattern_node, edge_type="T", role="vision_pattern"):
            graph.add_edge(ea_node, pattern_node, type="T", role="vision_pattern", created_by="pointer_vision")
            created_edges += 1
        if not _has_edge(graph, memory_node, pattern_node, edge_type="M", role="match"):
            graph.add_edge(memory_node, pattern_node, type="M", role="match", created_by="pointer_vision")
            created_edges += 1

    return PointerVisionStats(
        pointer_name=pattern.name,
        pointer_node=source_node,
        state_node=source_node,
        pattern_node=pattern_node,
        ep_node=ep_node,
        matched_nodes=len(set(matched_nodes)),
        window_nodes=len(matched_nodes) if window_nodes is None else window_nodes,
        ea_nodes=ea_nodes,
        created_nodes=created_nodes,
        created_edges=created_edges,
    )


def pointer_trajectory_summary(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    *,
    context_nodes: list[str] | tuple[str, ...],
    source_node: str,
    step_cost: float = -0.001,
    max_moves: int | None = None,
) -> PointerTrajectorySummary:
    """Return trajectory counts without mutating the graph."""
    agent = PointerAgent.from_pattern(
        graph,
        pattern,
        source_node=source_node,
        context_nodes=context_nodes,
        step_cost=step_cost,
        max_moves=max_moves,
    )
    return agent.summary(graph)


def pointer_trajectories(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    *,
    context_nodes: list[str] | tuple[str, ...],
    step_cost: float = -0.001,
    max_moves: int | None = None,
) -> list[PointerTrajectory]:
    """Move one seed from every matched memory node, splitting on outgoing edges."""
    agent = PointerAgent.from_pattern(
        graph,
        pattern,
        source_node="",
        context_nodes=context_nodes,
        step_cost=step_cost,
        max_moves=max_moves,
    )
    return agent.move(graph)


def _move_pointer_agent(graph: nx.MultiDiGraph, agent: PointerAgent) -> list[PointerTrajectory]:
    """Internal motion engine for one self-contained pointer agent."""
    context = set(agent.context_nodes)
    seeds = set(agent.start_nodes)
    max_moves = agent.max_moves if agent.max_moves is not None else max(len(context), 1)
    trajectories: list[PointerTrajectory] = []
    for seed in sorted(seeds, key=lambda item: _node_order(graph, item)):
        stack: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [(seed, (seed,), (), ())]
        while stack:
            current, path, edge_roles, edge_types = stack.pop()
            successors = _memory_successor_edges(graph, current, context)
            if not successors:
                if edge_roles:
                    trajectories.append(
                        _make_trajectory(
                            graph,
                            agent.pattern,
                            seeds,
                            path,
                            edge_roles,
                            edge_types,
                            "dead_end",
                            agent.step_cost,
                        )
                    )
                continue

            for target, edge_data in reversed(successors):
                role = str(edge_data.get("role", ""))
                edge_type = str(edge_data.get("type", ""))
                next_roles = edge_roles + (role,)
                next_types = edge_types + (edge_type,)
                next_path = path + (target,)
                if target in path:
                    trajectories.append(
                        _make_trajectory(
                            graph,
                            agent.pattern,
                            seeds,
                            next_path,
                            next_roles,
                            next_types,
                            "cycle",
                            agent.step_cost,
                        )
                    )
                    continue
                if target in seeds and target != path[0]:
                    trajectories.append(
                        _make_trajectory(
                            graph,
                            agent.pattern,
                            seeds,
                            next_path,
                            next_roles,
                            next_types,
                            "hit_pointer",
                            agent.step_cost,
                        )
                    )
                    continue
                if len(next_roles) >= max_moves:
                    trajectories.append(
                        _make_trajectory(
                            graph,
                            agent.pattern,
                            seeds,
                            next_path,
                            next_roles,
                            next_types,
                            "max_moves",
                            agent.step_cost,
                        )
                    )
                    continue
                stack.append((target, next_path, next_roles, next_types))

    return sorted(
        trajectories,
        key=lambda item: (
            item.pointer_name,
            -item.length,
            tuple(_node_order(graph, node) for node in item.path),
            item.edge_roles,
        ),
    )


def glue_pointer_trajectories(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    *,
    context_nodes: list[str] | tuple[str, ...],
    source_node: str,
    step_cost: float = -0.001,
    max_moves: int | None = None,
) -> PointerTrajectorySummary:
    """Group equal trajectories and write Ep/Ea/pattern glue."""
    agent = PointerAgent.from_pattern(
        graph,
        pattern,
        source_node=source_node,
        context_nodes=context_nodes,
        step_cost=step_cost,
        max_moves=max_moves,
    )
    return agent.glue_trajectories(graph)


def _glue_trajectory_groups(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    trajectories: list[PointerTrajectory],
) -> tuple[int, int]:
    """Write grouped trajectory glue and return created node/edge counts."""
    groups = _group_trajectories(trajectories)
    created_nodes = 0
    created_edges = 0

    for signature, group in sorted(groups.items(), key=lambda item: (_signature_text(item[0]), len(item[1]))):
        signature_id = _signature_id(signature)
        ep_node = f"Ep:trajectory:{pattern.name}:{signature_id}"
        if ep_node not in graph:
            graph.add_node(
                ep_node,
                label="$Ep",
                type="$Ep",
                pattern_type="pointer_trajectory",
                pointer_name=pattern.name,
                trajectory_signature=_signature_text(signature),
                support=len(group),
                length=group[0].length,
            )
            created_nodes += 1
        else:
            graph.nodes[ep_node]["support"] = len(group)
            graph.nodes[ep_node]["length"] = group[0].length

        pattern_nodes = _ensure_trajectory_pattern(graph, ep_node, pattern.name, signature_id, signature)
        created_nodes += pattern_nodes[0]
        created_edges += pattern_nodes[1]

        for index, trajectory in enumerate(group):
            ea_node = f"Ea:trajectory:{pattern.name}:{signature_id}:{index}"
            if ea_node not in graph:
                graph.add_node(
                    ea_node,
                    label="$Ea",
                    type="$Ea",
                    pattern_type="pointer_trajectory",
                    pointer_name=pattern.name,
                    trajectory_signature=_signature_text(signature),
                    memory_path=list(trajectory.path),
                    edge_roles=list(trajectory.edge_roles),
                    length=trajectory.length,
                    cost=trajectory.cost,
                    stop_reason=trajectory.stop_reason,
                    created_by="pointer_trajectory",
                )
                created_nodes += 1
            if not _has_edge(graph, ea_node, ep_node, edge_type="T", role="Ep"):
                graph.add_edge(ea_node, ep_node, type="T", role="Ep", created_by="pointer_trajectory")
                created_edges += 1

            for position, memory_node in enumerate(trajectory.path):
                pattern_node = f"PatternTrajectory:{pattern.name}:{signature_id}:n{position}"
                if not _has_edge(graph, memory_node, ea_node, edge_type="T", role="trajectory_member"):
                    graph.add_edge(
                        memory_node,
                        ea_node,
                        type="T",
                        role="trajectory_member",
                        position=position,
                        created_by="pointer_trajectory",
                    )
                    created_edges += 1
                if not _has_edge(graph, memory_node, pattern_node, edge_type="M", role="trajectory_match"):
                    graph.add_edge(
                        memory_node,
                        pattern_node,
                        type="M",
                        role="trajectory_match",
                        position=position,
                        created_by="pointer_trajectory",
                    )
                    created_edges += 1

    return created_nodes, created_edges


def goal_matches_node(graph: nx.MultiDiGraph, node: str, goal: PointerGoal) -> bool:
    """Tiny goal predicate used before a real policy/value model exists."""
    if node not in graph:
        return False
    data = graph.nodes[node]
    if goal.kind == "get_obs":
        return data.get("type") == "obs" and str(data.get("label")) == str(goal.target_label)
    if goal.kind == "get_reward":
        return data.get("type") == "rew" and str(data.get("label")) == str(goal.target_label)
    if goal.target_type is not None and goal.target_label is not None:
        return data.get("type") == goal.target_type and str(data.get("label")) == str(goal.target_label)
    return False


def _memory_neighbors(graph: nx.MultiDiGraph, node: str, *, edge_type: str) -> list[str]:
    neighbors: set[str] = set()
    for _, target, data in graph.out_edges(node, data=True):
        if data.get("type") == edge_type and _is_memory_node(graph.nodes[target]):
            neighbors.add(target)
    for source, _, data in graph.in_edges(node, data=True):
        if data.get("type") == edge_type and _is_memory_node(graph.nodes[source]):
            neighbors.add(source)
    return sorted(neighbors, key=lambda item: _node_order(graph, item))


def _memory_successor_edges(
    graph: nx.MultiDiGraph,
    node: str,
    context: set[str],
    *,
    edge_type: str = "N",
) -> list[tuple[str, dict[str, Any]]]:
    successors: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
    for _, target, data in graph.out_edges(node, data=True):
        if target not in context or data.get("type") != edge_type or not _is_memory_node(graph.nodes[target]):
            continue
        key = (target, str(data.get("type", "")), str(data.get("role", "")))
        successors[key] = (target, data)
    return sorted(successors.values(), key=lambda item: (_node_order(graph, item[0]), str(item[1].get("role", ""))))


def _incoming_by_role(graph: nx.MultiDiGraph, node: str | None, role: str) -> str | None:
    if node is None:
        return None
    sources = [
        source
        for source, _, data in graph.in_edges(node, data=True)
        if data.get("type") == "N" and data.get("role") == role and _is_memory_node(graph.nodes[source])
    ]
    return min(sources, key=lambda item: _node_order(graph, item)) if sources else None


def _first_successor_by_role(graph: nx.MultiDiGraph, node: str, role: str) -> str | None:
    targets = [
        target
        for _, target, data in graph.out_edges(node, data=True)
        if data.get("type") == "N" and data.get("role") == role and _is_memory_node(graph.nodes[target])
    ]
    return min(targets, key=lambda item: _node_order(graph, item)) if targets else None


def _is_memory_node(data: dict[str, Any]) -> bool:
    return data.get("type") in MEMORY_TYPES and not data.get("is_pattern")


def _node_order(graph: nx.MultiDiGraph, node: str) -> tuple[Any, ...]:
    data = graph.nodes[node]
    return (
        str(data.get("run_id", "")),
        int(data.get("game", -1)) if str(data.get("game", "")).lstrip("-").isdigit() else -1,
        int(data.get("step", -1)) if str(data.get("step", "")).lstrip("-").isdigit() else _node_suffix(node),
        TYPE_ORDER.get(str(data.get("type")), 99),
        _node_suffix(node),
        str(node),
    )


def _node_suffix(node: str) -> int:
    tail = str(node).rsplit(":", 1)[-1]
    return int(tail) if tail.lstrip("-").isdigit() else -1


def _ep_id(node_type: str, label: str) -> str:
    return f"Ep:{node_type}:{label}"


def _pattern_node_id(node_type: str, label: str) -> str:
    return f"Pattern:{node_type}:{label}"


def _ea_id(memory_node: str) -> str:
    return f"Ea:{memory_node}"


def _pattern_ep_id(pattern: PointerPattern) -> str:
    if pattern.name == "pointer1_exact":
        return _ep_id(pattern.node_type, pattern.label)
    return f"Ep:{pattern.name}:type:{_id_part(pattern.node_type)}:label:{_id_part(pattern.label)}"


def _pointer_pattern_node_id(pattern: PointerPattern) -> str:
    if pattern.name == "pointer1_exact":
        return _pattern_node_id(pattern.node_type, pattern.label)
    return f"Pattern:{pattern.name}:type:{_id_part(pattern.node_type)}:label:{_id_part(pattern.label)}"


def _pattern_ea_id(pattern: PointerPattern, memory_node: str) -> str:
    if pattern.name == "pointer1_exact":
        return _ea_id(memory_node)
    return f"Ea:{pattern.name}:{memory_node}"


def _id_part(value: Any) -> str:
    return str(value).replace(":", "|")


def _has_edge(graph: nx.MultiDiGraph, source: str, target: str, *, edge_type: str, role: str) -> bool:
    return any(
        data.get("type") == edge_type and data.get("role") == role
        for data in graph.get_edge_data(source, target, default={}).values()
    )


def _make_trajectory(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    seeds: set[str],
    path: tuple[str, ...],
    edge_roles: tuple[str, ...],
    edge_types: tuple[str, ...],
    stop_reason: str,
    step_cost: float,
) -> PointerTrajectory:
    return PointerTrajectory(
        pointer_name=pattern.name,
        path=path,
        edge_roles=edge_roles,
        edge_types=edge_types,
        signature=_trajectory_signature(graph, pattern, seeds, path, edge_roles, edge_types),
        stop_reason=stop_reason,
        cost=round(step_cost * len(edge_roles), 12),
    )


def _trajectory_signature(
    graph: nx.MultiDiGraph,
    pattern: PointerPattern,
    seeds: set[str],
    path: tuple[str, ...],
    edge_roles: tuple[str, ...],
    edge_types: tuple[str, ...],
) -> tuple[tuple[str, str, str], ...]:
    signature = []
    for index, node in enumerate(path):
        data = graph.nodes[node]
        if node in seeds:
            signature.append(("N", pattern.node_type, pattern.label))
        else:
            signature.append(("N", str(data.get("type")), str(data.get("label"))))
        if index < len(edge_roles):
            signature.append(("E", edge_types[index], edge_roles[index]))
    return tuple(signature)


def _group_trajectories(trajectories: list[PointerTrajectory]) -> dict[tuple[tuple[str, str, str], ...], list[PointerTrajectory]]:
    groups: dict[tuple[tuple[str, str, str], ...], list[PointerTrajectory]] = {}
    for trajectory in trajectories:
        groups.setdefault(trajectory.signature, []).append(trajectory)
    return groups


def _longest_trajectory(graph: nx.MultiDiGraph, trajectories: list[PointerTrajectory]) -> PointerTrajectory | None:
    if not trajectories:
        return None
    return max(
        trajectories,
        key=lambda item: (
            item.length,
            -len(item.path),
            tuple(_node_order(graph, node) for node in item.path),
        ),
    )


def _ensure_trajectory_pattern(
    graph: nx.MultiDiGraph,
    ep_node: str,
    pointer_name: str,
    signature_id: str,
    signature: tuple[tuple[str, str, str], ...],
) -> tuple[int, int]:
    created_nodes = 0
    created_edges = 0
    node_parts = [part for part in signature if part[0] == "N"]
    edge_parts = [part for part in signature if part[0] == "E"]

    for position, (_kind, node_type, label) in enumerate(node_parts):
        pattern_node = f"PatternTrajectory:{pointer_name}:{signature_id}:n{position}"
        if pattern_node not in graph:
            graph.add_node(
                pattern_node,
                label=label,
                type=node_type,
                is_pattern=True,
                pattern_type="pointer_trajectory",
                pointer_name=pointer_name,
                trajectory_signature=_signature_text(signature),
                position=position,
            )
            created_nodes += 1
        if not _has_edge(graph, ep_node, pattern_node, edge_type="T", role="pattern"):
            graph.add_edge(ep_node, pattern_node, type="T", role="pattern", position=position)
            created_edges += 1

    for position, (_kind, edge_type, role) in enumerate(edge_parts):
        source = f"PatternTrajectory:{pointer_name}:{signature_id}:n{position}"
        target = f"PatternTrajectory:{pointer_name}:{signature_id}:n{position + 1}"
        if not _has_edge(graph, source, target, edge_type=edge_type, role=role):
            graph.add_edge(
                source,
                target,
                type=edge_type,
                role=role,
                is_pattern_edge=True,
                pattern_type="pointer_trajectory",
                pointer_name=pointer_name,
            )
            created_edges += 1

    return created_nodes, created_edges


def _signature_id(signature: tuple[tuple[str, str, str], ...]) -> str:
    return hashlib.sha1(_signature_text(signature).encode("utf-8")).hexdigest()[:12]


def _signature_text(signature: tuple[tuple[str, str, str], ...]) -> str:
    return json.dumps(signature, ensure_ascii=True, separators=(",", ":"))
