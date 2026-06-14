"""Perfect-information solver: weighted A* with a transposition table, plus a
DFS-with-memo fallback.

The plan is reconstructed via real parent-node pointers (not by canonical key),
so order-canonicalization in :meth:`GameState.key` is safe: keys only prune
expansion, while the returned move list is guaranteed self-consistent and
executable from the actual start board (each move is legal from the state the
previous move produced).
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

from .state import GameState
from .moves import Move, SupermoveRule, LIMITED, UNLIMITED, legal_moves, apply, auto_collect_closure

__all__ = [
    "SolveBudget", "SolveResult", "solve", "solve_best", "solve_dfs_memo",
    "heuristic", "verify_solution",
]


@dataclass(frozen=True, slots=True)
class SolveBudget:
    time_s: float = 5.0
    max_nodes: int = 300_000
    epsilon: float = 3.0      # heuristic overweight: >1 trades optimality for speed


@dataclass(slots=True)
class SolveResult:
    moves: list[Move] | None  # None => no solution within budget
    nodes: int
    elapsed_s: float
    reason: str               # "solved" | "timeout" | "node_budget" | "unsolvable"


def heuristic(state: GameState) -> int:
    """Cards still in play (not on a foundation / not locked / flower not placed).
    0 exactly at the goal."""
    return 40 - state.cards_off()


@dataclass(slots=True)
class _Node:
    state: GameState
    g: int
    parent: "_Node | None"
    move: Move | None


def _reconstruct(node: _Node) -> list[Move]:
    out: list[Move] = []
    while node.parent is not None:
        out.append(node.move)        # type: ignore[arg-type]
        node = node.parent
    out.reverse()
    return out


def solve(state: GameState, rule: SupermoveRule = LIMITED, budget: SolveBudget | None = None) -> SolveResult:
    budget = budget or SolveBudget()
    eps = budget.epsilon
    start = auto_collect_closure(state)        # normalize entry (collect aces, flower, ...)
    if start.is_win():
        return SolveResult([], 0, 0.0, "solved")

    t0 = time.monotonic()
    counter = 0
    start_node = _Node(start, 0, None, None)
    open_heap: list[tuple[int, int, _Node]] = [(eps * heuristic(start), counter, start_node)]
    best_g: dict = {start.key(): 0}
    closed: set = set()
    nodes = 0

    while open_heap:
        if nodes & 0x3FF == 0:                 # check the clock every ~1k expansions
            if time.monotonic() - t0 > budget.time_s:
                return SolveResult(None, nodes, time.monotonic() - t0, "timeout")
        if nodes > budget.max_nodes:
            return SolveResult(None, nodes, time.monotonic() - t0, "node_budget")

        _, _, node = heapq.heappop(open_heap)
        k = node.state.key()
        if k in closed:
            continue
        closed.add(k)
        nodes += 1

        if node.state.is_win():
            return SolveResult(_reconstruct(node), nodes, time.monotonic() - t0, "solved")

        ng = node.g + 1
        for mv in legal_moves(node.state, rule):
            nxt = apply(node.state, mv, rule)
            nk = nxt.key()
            if nk in closed:
                continue
            if nk in best_g and best_g[nk] <= ng:
                continue
            best_g[nk] = ng
            counter += 1
            child = _Node(nxt, ng, node, mv)
            heapq.heappush(open_heap, (ng + eps * heuristic(nxt), counter, child))

    return SolveResult(None, nodes, time.monotonic() - t0, "unsolvable")


def solve_dfs_memo(state: GameState, rule: SupermoveRule = LIMITED, budget: SolveBudget | None = None) -> SolveResult:
    """Depth-first fallback with a global visited set. Children are ordered by
    heuristic (greediest first). Used when A* times out and budget remains."""
    budget = budget or SolveBudget()
    start = auto_collect_closure(state)
    t0 = time.monotonic()
    visited: set = set()
    stats = {"nodes": 0}

    def dfs(s: GameState, path: list[Move]) -> list[Move] | None:
        if s.is_win():
            return list(path)
        if time.monotonic() - t0 > budget.time_s or stats["nodes"] > budget.max_nodes:
            return None
        k = s.key()
        if k in visited:
            return None
        visited.add(k)
        stats["nodes"] += 1
        children = []
        for mv in legal_moves(s, rule):
            nxt = apply(s, mv, rule)
            if nxt.key() in visited:
                continue
            children.append((heuristic(nxt), mv, nxt))
        children.sort(key=lambda t: t[0])
        for _, mv, nxt in children:
            path.append(mv)
            res = dfs(nxt, path)
            if res is not None:
                return res
            path.pop()
        return None

    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(10_000)
    try:
        moves = dfs(start, [])
    finally:
        sys.setrecursionlimit(old)
    elapsed = time.monotonic() - t0
    if moves is not None:
        return SolveResult(moves, stats["nodes"], elapsed, "solved")
    if elapsed > budget.time_s:
        reason = "timeout"
    elif stats["nodes"] > budget.max_nodes:
        reason = "node_budget"
    else:
        reason = "unsolvable"   # fully explored the reachable space
    return SolveResult(None, stats["nodes"], elapsed, reason)


def solve_best(state: GameState, rule: SupermoveRule = UNLIMITED, total_time_s: float = 8.0,
               max_moves: int = 60) -> SolveResult:
    """Escalating solve used by the bot: greedy A* first (clears the easy
    majority fast), then a less-greedy A*, then DFS for the stubborn tail. Stops
    at the first success whose plan is at most ``max_moves`` long -- a degenerate
    DFS plan of hundreds of moves is worse than rerolling (it just slogs while the
    game eventually auto-finishes), so reject it and let the orchestrator reroll.
    Returns the last failure if all passes fail (``unsolvable`` => provably so).
    """
    passes = [
        ("astar", 4.0, 0.45),
        ("astar", 2.0, 0.30),
        ("dfs", 0.0, 0.25),
    ]
    last = SolveResult(None, 0, 0.0, "unsolvable")
    total_nodes = 0
    for method, eps, frac in passes:
        b = SolveBudget(time_s=total_time_s * frac, max_nodes=2_000_000, epsilon=eps)
        res = solve(state, rule, b) if method == "astar" else solve_dfs_memo(state, rule, b)
        total_nodes += res.nodes
        if res.moves is not None and len(res.moves) <= max_moves:
            res.nodes = total_nodes
            return res
        last = res if res.moves is None else SolveResult(None, total_nodes, res.elapsed_s, "too_long")
        if res.reason == "unsolvable":
            break   # state space fully explored: unsolvable, no point escalating
    last.nodes = total_nodes
    return last


def verify_solution(state: GameState, moves: list[Move], rule: SupermoveRule = LIMITED) -> bool:
    """Replay ``moves`` from ``state``, asserting each is legal from the running
    state, and that the end state is a win. Used by tests and as a sanity gate."""
    s = auto_collect_closure(state)
    for mv in moves:
        if mv not in legal_moves(s, rule):
            return False
        s = apply(s, mv, rule)
    return s.is_win()
