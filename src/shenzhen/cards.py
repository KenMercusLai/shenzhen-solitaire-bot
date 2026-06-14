"""Card vocabulary and the single stacking rule.

A card is encoded as a plain ``int`` (fast to hash/compare/canonicalize for the
~10^5 states a solve visits):

    0          FLOWER
    1..27      number cards:  num(suit, rank) = 1 + suit*9 + (rank-1)
    28..30     dragon faces:  dragon(suit) = 28 + suit

The three suits double as the three dragon colors. Dragons of the same color are
interchangeable for every rule, so a dragon collapses to its color *face* (4 of
each live in the deck; multiplicity lives in columns/free cells, never the id).
"""
from __future__ import annotations

from enum import IntEnum

__all__ = [
    "Suit", "Card", "FLOWER",
    "num", "dragon",
    "is_number", "is_dragon", "is_flower",
    "suit_of", "rank_of",
    "stacks_on", "card_label", "parse_label",
]


class Suit(IntEnum):
    RED = 0
    GREEN = 1
    BLACK = 2


Card = int  # see module docstring for the encoding

FLOWER: Card = 0
_NUM_BASE = 1
_DRAGON_BASE = 28
SUIT_INITIALS = "RGB"  # index == Suit value


def num(suit: int, rank: int) -> Card:
    """Number card. suit in 0..2, rank in 1..9."""
    if not (0 <= suit <= 2):
        raise ValueError(f"bad suit {suit}")
    if not (1 <= rank <= 9):
        raise ValueError(f"bad rank {rank}")
    return _NUM_BASE + suit * 9 + (rank - 1)


def dragon(suit: int) -> Card:
    if not (0 <= suit <= 2):
        raise ValueError(f"bad dragon suit {suit}")
    return _DRAGON_BASE + suit


def is_number(c: Card) -> bool:
    return _NUM_BASE <= c <= 27


def is_dragon(c: Card) -> bool:
    return _DRAGON_BASE <= c <= 30


def is_flower(c: Card) -> bool:
    return c == FLOWER


def suit_of(c: Card) -> int:
    """Suit/color of a number or dragon card."""
    if is_number(c):
        return (c - _NUM_BASE) // 9
    if is_dragon(c):
        return c - _DRAGON_BASE
    raise ValueError(f"card {c} has no suit")


def rank_of(c: Card) -> int:
    """Rank 1..9 of a number card."""
    if not is_number(c):
        raise ValueError(f"card {c} has no rank")
    return (c - _NUM_BASE) % 9 + 1


def stacks_on(lower: Card, higher: Card) -> bool:
    """True if ``lower`` may be placed onto ``higher`` in the tableau:
    both numbers, different suit, and exactly one rank lower."""
    return (
        is_number(lower)
        and is_number(higher)
        and suit_of(lower) != suit_of(higher)
        and rank_of(higher) == rank_of(lower) + 1
    )


def card_label(c: Card) -> str:
    """Canonical short label used as the value side of the recognition table.

    e.g. "R5", "G3", "B9" (numbers); "RD", "GD", "BD" (dragons); "FL" (flower).
    """
    if is_flower(c):
        return "FL"
    if is_dragon(c):
        return SUIT_INITIALS[suit_of(c)] + "D"
    return f"{SUIT_INITIALS[suit_of(c)]}{rank_of(c)}"


def parse_label(s: str) -> Card:
    s = s.strip().upper()
    if s == "FL":
        return FLOWER
    suit = SUIT_INITIALS.index(s[0])
    if s[1] == "D":
        return dragon(suit)
    return num(suit, int(s[1:]))
