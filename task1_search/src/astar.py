"""
A* Search Algorithm — Generic Implementation
=============================================
Finds the optimal (lowest-cost) path from a start node to a goal node
using f(n) = g(n) + h(n).

This module is graph-agnostic: it accepts a neighbor function and a
heuristic function so it can be reused on any weighted graph.
"""

import heapq
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple


@dataclass(order=True)
class _Node:
    """Priority-queue entry for A*."""
    f_cost: float
    node_id: str = field(compare=False)
    g_cost: float = field(compare=False)
    parent: Optional[str] = field(default=None, compare=False)


class AStarResult:
    """Container for A* search results, including the exploration history
    needed for step-by-step visualization."""

    def __init__(
        self,
        path: List[str],
        total_cost: float,
        explored_order: List[str],
        frontier_snapshots: List[Set[str]],
        parent_map: Dict[str, Optional[str]],
        g_costs: Dict[str, float],
    ):
        self.path = path
        self.total_cost = total_cost
        self.explored_order = explored_order
        self.frontier_snapshots = frontier_snapshots
        self.parent_map = parent_map
        self.g_costs = g_costs
        self.success = len(path) > 0

    def __repr__(self) -> str:
        if self.success:
            return (
                f"AStarResult(path={self.path}, cost={self.total_cost:.2f}, "
                f"nodes_explored={len(self.explored_order)})"
            )
        return "AStarResult(NO PATH FOUND)"


def astar_search(
    start: str,
    goal: str,
    get_neighbors: Callable[[str], List[Tuple[str, float]]],
    heuristic: Callable[[str, str], float],
) -> AStarResult:
    """
    Run A* search from `start` to `goal`.

    Parameters
    ----------
    start : str
        ID of the starting node.
    goal : str
        ID of the goal node.
    get_neighbors : callable
        Function(node_id) -> list of (neighbor_id, edge_cost).
    heuristic : callable
        Function(node_id, goal_id) -> estimated cost to goal.
        Must be admissible (never overestimates).

    Returns
    -------
    AStarResult
        Contains the optimal path, cost, and full exploration history.
    """
    open_set: List[_Node] = []
    g_costs: Dict[str, float] = {start: 0.0}
    parent_map: Dict[str, Optional[str]] = {start: None}
    closed_set: Set[str] = set()

    explored_order: List[str] = []
    frontier_snapshots: List[Set[str]] = []

    h_start = heuristic(start, goal)
    heapq.heappush(open_set, _Node(f_cost=h_start, node_id=start, g_cost=0.0))

    while open_set:
        current = heapq.heappop(open_set)

        if current.node_id in closed_set:
            continue

        closed_set.add(current.node_id)
        explored_order.append(current.node_id)

        # Snapshot the current frontier for visualization
        frontier_snapshots.append(
            {entry.node_id for entry in open_set if entry.node_id not in closed_set}
        )

        # Goal reached — reconstruct path
        if current.node_id == goal:
            path = _reconstruct_path(parent_map, goal)
            return AStarResult(
                path=path,
                total_cost=current.g_cost,
                explored_order=explored_order,
                frontier_snapshots=frontier_snapshots,
                parent_map=parent_map,
                g_costs=g_costs,
            )

        # Expand neighbors
        for neighbor_id, edge_cost in get_neighbors(current.node_id):
            if neighbor_id in closed_set:
                continue

            tentative_g = current.g_cost + edge_cost

            if tentative_g < g_costs.get(neighbor_id, float("inf")):
                g_costs[neighbor_id] = tentative_g
                parent_map[neighbor_id] = current.node_id
                f = tentative_g + heuristic(neighbor_id, goal)
                heapq.heappush(
                    open_set,
                    _Node(f_cost=f, node_id=neighbor_id, g_cost=tentative_g, parent=current.node_id),
                )

    # No path found
    return AStarResult(
        path=[],
        total_cost=float("inf"),
        explored_order=explored_order,
        frontier_snapshots=frontier_snapshots,
        parent_map=parent_map,
        g_costs=g_costs,
    )


def _reconstruct_path(parent_map: Dict[str, Optional[str]], goal: str) -> List[str]:
    """Walk backwards through parent_map to build the path."""
    path = []
    current: Optional[str] = goal
    while current is not None:
        path.append(current)
        current = parent_map.get(current)
    path.reverse()
    return path
