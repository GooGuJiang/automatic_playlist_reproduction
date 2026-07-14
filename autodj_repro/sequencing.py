from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class SequenceResult:
    order: list[int]
    cost: float
    method: str
    is_cycle: bool = False


def pairwise_distance_matrix(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must be a 2-D array")
    return cdist(features, features, metric="euclidean")


def path_cost(order: Sequence[int], distances: np.ndarray, close_cycle: bool = False) -> float:
    if len(order) < 2:
        return 0.0
    cost = sum(float(distances[a, b]) for a, b in zip(order[:-1], order[1:]))
    if close_cycle:
        cost += float(distances[order[-1], order[0]])
    return cost


def ham1(distances: np.ndarray, seed: int = 0) -> list[int]:
    """Nearest-neighbor Hamiltonian path (HAM-1 in the paper)."""
    n = distances.shape[0]
    if not 0 <= seed < n:
        raise ValueError("seed out of range")
    unvisited = set(range(n))
    unvisited.remove(seed)
    order = [seed]
    while unvisited:
        current = order[-1]
        nxt = min(unvisited, key=lambda j: (distances[current, j], j))
        order.append(nxt)
        unvisited.remove(nxt)
    return order


def ham2(distances: np.ndarray, seed: int = 0) -> list[int]:
    """Grow a Hamiltonian path from either end (HAM-2 in the paper)."""
    n = distances.shape[0]
    if not 0 <= seed < n:
        raise ValueError("seed out of range")
    unvisited = set(range(n))
    unvisited.remove(seed)
    order = [seed]
    while unvisited:
        head, tail = order[0], order[-1]
        choices = []
        for j in unvisited:
            choices.append((float(distances[head, j]), 0, j))  # prepend
            choices.append((float(distances[tail, j]), 1, j))  # append
        _, side, nxt = min(choices)
        if side == 0:
            order.insert(0, nxt)
        else:
            order.append(nxt)
        unvisited.remove(nxt)
    return order


def best_greedy_seed(distances: np.ndarray, method: Literal["ham1", "ham2"]) -> list[int]:
    fn = ham1 if method == "ham1" else ham2
    candidates = [fn(distances, seed=i) for i in range(distances.shape[0])]
    return min(candidates, key=lambda order: path_cost(order, distances))


def mst_tsp_cycle_2approx(distances: np.ndarray, seed: int = 0) -> list[int]:
    """Metric TSP 2-approximation by preorder traversal of an MST."""
    n = distances.shape[0]
    if n == 0:
        return []
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            graph.add_edge(i, j, weight=float(distances[i, j]))
    tree = nx.minimum_spanning_tree(graph, weight="weight")
    order = list(nx.dfs_preorder_nodes(tree, source=seed))
    return order


def cycle_to_best_path(cycle_order: Sequence[int], distances: np.ndarray) -> list[int]:
    """Break a cycle at its largest edge to obtain the cheapest induced path."""
    order = list(cycle_order)
    if len(order) < 2:
        return order
    edges = [
        float(distances[order[i], order[(i + 1) % len(order)]]) for i in range(len(order))
    ]
    break_after = int(np.argmax(edges))
    return order[break_after + 1 :] + order[: break_after + 1]


def order_playlist(
    features: np.ndarray,
    method: Literal["ham1", "ham2", "tsp_cycle", "tsp_path"] = "ham2",
    seed: int | Literal["best"] = 0,
) -> SequenceResult:
    distances = pairwise_distance_matrix(features)
    if method in {"ham1", "ham2"}:
        if seed == "best":
            order = best_greedy_seed(distances, method)
        else:
            order = ham1(distances, int(seed)) if method == "ham1" else ham2(distances, int(seed))
        return SequenceResult(order, path_cost(order, distances), method, False)
    cycle_seed = 0 if seed == "best" else int(seed)
    cycle = mst_tsp_cycle_2approx(distances, cycle_seed)
    if method == "tsp_cycle":
        return SequenceResult(cycle, path_cost(cycle, distances, close_cycle=True), method, True)
    path = cycle_to_best_path(cycle, distances)
    return SequenceResult(path, path_cost(path, distances), method, False)
