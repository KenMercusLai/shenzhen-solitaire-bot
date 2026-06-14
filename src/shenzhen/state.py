"""Immutable game state, canonical dedup key, win check, and deck validation.

The 8 tableau columns keep their *positional* order at all times (column index i
== screen column i) so a solved plan's column indices map straight to the board.
Only :meth:`GameState.key` sorts a copy, purely for transposition-table dedup --
it never reorders the live state.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

from . import cards
from .cards import Card

__all__ = [
    "GameState", "LOCKED_BASE", "locked", "is_locked", "locked_suit",
    "make_state", "random_deal",
]

LOCKED_BASE = 100  # a free-cell slot holding the 4 collected dragons of a color


def locked(suit: int) -> int:
    return LOCKED_BASE + suit


def is_locked(slot) -> bool:
    return slot is not None and slot >= LOCKED_BASE


def locked_suit(slot) -> int:
    return slot - LOCKED_BASE


# A free-cell slot is one of: None (empty) | Card int 0..30 | locked(suit) >=100
FreeSlot = Optional[int]


@dataclass(frozen=True, slots=True)
class GameState:
    columns: tuple[tuple[Card, ...], ...]   # 8 columns, bottom..top (top == last)
    free: tuple[FreeSlot, FreeSlot, FreeSlot]
    found: tuple[int, int, int]             # foundation rank per Suit (0 == empty)
    flower: bool                            # flower placed in its cell

    # -- canonicalization -------------------------------------------------
    def key(self):
        """Hashable, order-canonical key for the transposition table.

        Column order and free-cell order are both irrelevant to legal play, so we
        sort copies. Foundations stay suit-indexed. Used ONLY for dedup; the live
        ``columns``/``free`` retain positional order.
        """
        cols = tuple(sorted(self.columns))
        frs = tuple(sorted(-1 if s is None else s for s in self.free))
        return (cols, frs, self.found, self.flower)

    # -- queries ----------------------------------------------------------
    def free_empty_count(self) -> int:
        return sum(1 for s in self.free if s is None)

    def empty_columns(self) -> int:
        return sum(1 for col in self.columns if not col)

    def is_win(self) -> bool:
        # 27 numbers up + 12 dragons locked (3 cells) + flower placed == all 40 off.
        return (
            self.found == (9, 9, 9)
            and sum(1 for s in self.free if is_locked(s)) == 3
            and self.flower
        )

    def cards_off(self) -> int:
        """Cards no longer in play (on foundations / locked / flower cell)."""
        return sum(self.found) + 4 * sum(1 for s in self.free if is_locked(s)) + (1 if self.flower else 0)

    # -- validation -------------------------------------------------------
    def validate_deck(self) -> list[str]:
        """Return a list of deck-integrity problems (empty list == a valid 40-card
        deck). Used as a recognition guard before solving: catches CV misreads
        (wrong counts/multiplicities) before they corrupt a search."""
        cnt: Counter[Card] = Counter()
        for col in self.columns:
            cnt.update(col)
        for s in self.free:
            if s is None:
                continue
            if is_locked(s):
                cnt[cards.dragon(locked_suit(s))] += 4
            else:
                cnt[s] += 1
        for suit in range(3):
            for rank in range(1, self.found[suit] + 1):
                cnt[cards.num(suit, rank)] += 1
        if self.flower:
            cnt[cards.FLOWER] += 1

        problems: list[str] = []
        if len(self.columns) != 8:
            problems.append(f"expected 8 columns, got {len(self.columns)}")
        if len(self.free) != 3:
            problems.append(f"expected 3 free cells, got {len(self.free)}")
        if cnt[cards.FLOWER] != 1:
            problems.append(f"flower count {cnt[cards.FLOWER]} != 1")
        for suit in range(3):
            if cnt[cards.dragon(suit)] != 4:
                problems.append(f"{cards.SUIT_INITIALS[suit]} dragons {cnt[cards.dragon(suit)]} != 4")
            for rank in range(1, 10):
                c = cards.num(suit, rank)
                if cnt[c] != 1:
                    problems.append(f"{cards.card_label(c)} count {cnt[c]} != 1")
        total = sum(cnt.values())
        if total != 40:
            problems.append(f"total cards {total} != 40")
        return problems

    # -- debug ------------------------------------------------------------
    def render(self) -> str:
        def slot(s):
            if s is None:
                return "__"
            if is_locked(s):
                return cards.SUIT_INITIALS[locked_suit(s)] + "*"
            return cards.card_label(s)
        free = " ".join(slot(s) for s in self.free)
        found = " ".join(f"{cards.SUIT_INITIALS[i]}{self.found[i]}" for i in range(3))
        head = f"free[{free}]  flower[{'FL' if self.flower else '__'}]  found[{found}]"
        lines = [head]
        depth = max((len(c) for c in self.columns), default=0)
        for d in range(depth):
            row = []
            for col in self.columns:
                row.append(cards.card_label(col[d]) if d < len(col) else "  ")
            lines.append("  " + " ".join(f"{x:>3}" for x in row))
        return "\n".join(lines)


# -- construction helpers -------------------------------------------------

def make_state(
    columns: list[list[str]],
    free: list[Optional[str]] | None = None,
    found: tuple[int, int, int] = (0, 0, 0),
    flower: bool = False,
) -> GameState:
    """Build a state from human labels (see :func:`cards.parse_label`).

    ``free`` entries: a label, ``None`` (empty), or ``"R*"/"G*"/"B*"`` (locked).
    """
    cols = tuple(tuple(cards.parse_label(x) for x in col) for col in columns)
    free = free or [None, None, None]
    fr: list[FreeSlot] = []
    for s in free:
        if s is None:
            fr.append(None)
        elif len(s) == 2 and s[1] == "*":
            fr.append(locked(cards.SUIT_INITIALS.index(s[0])))
        else:
            fr.append(cards.parse_label(s))
    return GameState(cols, tuple(fr), tuple(found), flower)  # type: ignore[arg-type]


def random_deal(seed: int) -> GameState:
    """Deterministic random deal: 40 cards into 8 columns of 5, all face up."""
    import random
    deck: list[Card] = list(range(1, 28))          # 27 numbers
    for suit in range(3):
        deck += [cards.dragon(suit)] * 4            # 12 dragons
    deck.append(cards.FLOWER)                       # 1 flower
    random.Random(seed).shuffle(deck)
    columns = tuple(tuple(deck[i * 5:(i + 1) * 5]) for i in range(8))
    return GameState(columns, (None, None, None), (0, 0, 0), False)
