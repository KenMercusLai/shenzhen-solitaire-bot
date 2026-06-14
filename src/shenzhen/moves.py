"""Move types, legal-move enumeration, the transition function, and the
auto-collect closure.

Correctness keystone. Two rules must match the real game exactly or the executor
will keep seeing divergence:

* **Auto-collect** runs as a fixpoint after every move. A number card ``(S, r)``
  is auto-sent to its foundation iff ``found[S] == r-1`` and
  ``r <= min(other two foundations) + 1`` (i.e. neither other-suit rank ``r-1``
  card can still need it as a tableau target). The flower auto-places whenever
  exposed. Foundation placements are therefore NOT enumerated as moves.

* **Supermove capacity** -- whether a long run can move as one unit -- is the one
  genuinely uncertain rule, so it is a configurable :class:`SupermoveRule`,
  defaulting to the conservative FreeCell-style limit. The executor's
  verify-recover loop corrects a wrong choice at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from . import cards
from .cards import Card, stacks_on, is_number, is_flower
from .state import GameState, is_locked, locked

__all__ = [
    "MoveKind", "Move", "SupermoveRule", "LIMITED", "UNLIMITED",
    "legal_moves", "apply", "auto_collect_closure", "maximal_run_length",
]


class MoveKind(Enum):
    TABLEAU = 1     # move a run of `length` from column `src` -> column `dst`
    TO_FREE = 2     # top of column `src` -> free slot `dst`
    FROM_FREE = 3   # free slot `src` -> column `dst`
    DRAGON = 4      # collect the 4 dragons of color `src` into a free cell


@dataclass(frozen=True, slots=True)
class Move:
    kind: MoveKind
    src: int            # column idx / free slot idx / suit (DRAGON)
    dst: int = -1       # column idx / free slot idx; unused for DRAGON
    length: int = 1     # run length (TABLEAU only)


@dataclass(frozen=True, slots=True)
class SupermoveRule:
    kind: str = "limited"   # "limited" (FreeCell-style) | "unlimited"


LIMITED = SupermoveRule("limited")
UNLIMITED = SupermoveRule("unlimited")


def maximal_run_length(col: tuple[Card, ...]) -> int:
    """Length of the descending, different-suit run at the top of ``col``.

    A lone top card (dragon, flower, or a number with nothing valid below it)
    yields 1.
    """
    n = len(col)
    if n == 0:
        return 0
    run = 1
    i = n - 1
    while i - 1 >= 0 and stacks_on(col[i], col[i - 1]):
        run += 1
        i -= 1
    return run


def supermove_capacity(state: GameState, dst_is_empty: bool, rule: SupermoveRule) -> int:
    if rule.kind == "unlimited":
        return 99
    empty_cols = state.empty_columns()
    if dst_is_empty:
        empty_cols = max(0, empty_cols - 1)
    return (state.free_empty_count() + 1) * (2 ** empty_cols)


# -- legal moves ----------------------------------------------------------

def legal_moves(state: GameState, rule: SupermoveRule = LIMITED) -> list[Move]:
    cols = state.columns
    moves: list[Move] = []

    # Canonical single destinations for symmetric targets (cuts the branching).
    first_empty_col = next((i for i, c in enumerate(cols) if not c), None)
    first_empty_free = next((i for i, s in enumerate(state.free) if s is None), None)

    cap_empty = supermove_capacity(state, True, rule)
    cap_onto = supermove_capacity(state, False, rule)

    # 1) TABLEAU run moves
    for c, col in enumerate(cols):
        n = len(col)
        if n == 0:
            continue
        run = maximal_run_length(col)
        for length in range(1, run + 1):
            run_bottom = col[n - length]   # card that lands on the destination
            # onto a non-empty column
            if length <= cap_onto:
                for d, dcol in enumerate(cols):
                    if d == c or not dcol:
                        continue
                    if stacks_on(run_bottom, dcol[-1]):
                        moves.append(Move(MoveKind.TABLEAU, c, d, length))
            # onto the (single canonical) empty column -- but never relocate a
            # whole column to an empty one (pure no-op of progress).
            if (
                first_empty_col is not None
                and length != n
                and length <= cap_empty
            ):
                moves.append(Move(MoveKind.TABLEAU, c, first_empty_col, length))

    # 2) TO_FREE: park any column top in the (single canonical) empty free cell
    if first_empty_free is not None:
        for c, col in enumerate(cols):
            if col:
                moves.append(Move(MoveKind.TO_FREE, c, first_empty_free, 1))

    # 3) FROM_FREE: a parked card back onto the tableau
    for f, s in enumerate(state.free):
        if s is None or is_locked(s):
            continue
        for d, dcol in enumerate(cols):
            if dcol:
                if is_number(s) and stacks_on(s, dcol[-1]):
                    moves.append(Move(MoveKind.FROM_FREE, f, d, 1))
        if first_empty_col is not None:
            moves.append(Move(MoveKind.FROM_FREE, f, first_empty_col, 1))

    # 4) DRAGON: collect when all 4 of a color are exposed and a slot can receive them
    for suit in range(3):
        face = cards.dragon(suit)
        exposed = sum(1 for col in cols if col and col[-1] == face)
        in_free = sum(1 for s in state.free if s == face)
        if exposed + in_free == 4 and (state.free_empty_count() > 0 or in_free > 0):
            moves.append(Move(MoveKind.DRAGON, suit))

    return moves


# -- transition -----------------------------------------------------------

def apply(state: GameState, mv: Move, rule: SupermoveRule = LIMITED) -> GameState:
    """Apply ``mv`` then run the auto-collect closure; return a new frozen state.

    Trusts ``mv`` to be legal (as produced by :func:`legal_moves`). Columns keep
    their positional indices.
    """
    columns = [list(col) for col in state.columns]
    free = list(state.free)

    if mv.kind is MoveKind.TABLEAU:
        src = columns[mv.src]
        cut = len(src) - mv.length
        moved = src[cut:]
        del src[cut:]
        columns[mv.dst].extend(moved)
    elif mv.kind is MoveKind.TO_FREE:
        free[mv.dst] = columns[mv.src].pop()
    elif mv.kind is MoveKind.FROM_FREE:
        columns[mv.dst].append(free[mv.src])
        free[mv.src] = None
    elif mv.kind is MoveKind.DRAGON:
        face = cards.dragon(mv.src)
        for col in columns:
            if col and col[-1] == face:
                col.pop()
        target = None
        for f, s in enumerate(free):
            if s == face:
                free[f] = None
                target = f
        if target is None:
            target = next(f for f, s in enumerate(free) if s is None)
        free[target] = locked(mv.src)
    else:  # pragma: no cover
        raise ValueError(mv.kind)

    return _auto_collect(columns, free, list(state.found), state.flower)


def auto_collect_closure(state: GameState) -> GameState:
    """Normalize a state by applying all safe auto-collections (used on entry)."""
    return _auto_collect(
        [list(col) for col in state.columns],
        list(state.free),
        list(state.found),
        state.flower,
    )


def _safe_to_foundation(card: Card, found: list[int]) -> bool:
    if not is_number(card):
        return False
    s = cards.suit_of(card)
    r = cards.rank_of(card)
    if found[s] != r - 1:
        return False
    # Game-matched rule (the documented SHENZHEN one): auto-collect (S,r) only
    # when BOTH other suits' foundations are at >= r-1, i.e. every other-suit card
    # that could stack on it (their rank r-1) is already up. Verified live: G3 is
    # NOT collected at found=(R1,G2,B1) -- R2/B2 still out -- and waiting doesn't
    # change it, so this is conservative, not delayed.
    others = min(found[i] for i in range(3) if i != s)
    return r <= others + 1


def _auto_collect(columns: list[list[Card]], free: list, found: list[int], flower: bool) -> GameState:
    """Mutating fixpoint: place the flower and all safe number cards, repeatedly,
    until nothing more moves. Operates only on *accessible* cards (column tops and
    single free-cell cards)."""
    progress = True
    while progress:
        progress = False
        # flower (no safety guard -- always auto-places when exposed)
        if not flower:
            for col in columns:
                if col and is_flower(col[-1]):
                    col.pop()
                    flower = True
                    progress = True
                    break
            if not flower:
                for f, s in enumerate(free):
                    if s is not None and not is_locked(s) and is_flower(s):
                        free[f] = None
                        flower = True
                        progress = True
                        break
        # safe number cards from column tops
        for col in columns:
            if col and _safe_to_foundation(col[-1], found):
                c = col.pop()
                found[cards.suit_of(c)] = cards.rank_of(c)
                progress = True
        # safe number cards parked in free cells
        for f, s in enumerate(free):
            if s is not None and not is_locked(s) and _safe_to_foundation(s, found):
                found[cards.suit_of(s)] = cards.rank_of(s)
                free[f] = None
                progress = True

    return GameState(
        tuple(tuple(col) for col in columns),
        tuple(free),  # type: ignore[arg-type]
        (found[0], found[1], found[2]),
        flower,
    )
