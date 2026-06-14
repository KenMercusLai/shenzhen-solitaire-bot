"""Translate a high-level :class:`Move` into physical pointer actions, resolved
against the board state *before* the move (to know grab depths and drop targets).

A multi-card tableau move is performed as a single drag of the run's top card
(the highest-rank card of the run, which the cards above it follow). Foundation
placements are never issued here -- the game's auto-collect handles them, and the
solver's model already accounts for that.
"""
from __future__ import annotations

from .geometry import GameRect, Layout
from .moves import Move, MoveKind
from .state import GameState

__all__ = ["Action", "move_to_actions"]

# Action = ("drag", (mx0, my0), (mx1, my1)) | ("click", (mx, my))   -- LOGICAL points
Action = tuple


def _col_drop_point(gr: GameRect, layout: Layout, before: GameState, col: int) -> tuple[float, float]:
    return gr.ratio_to_mouse(*layout.column_drop_point(col, len(before.columns[col])))


def move_to_actions(mv: Move, gr: GameRect, layout: Layout, before: GameState) -> list[Action]:
    if mv.kind is MoveKind.TABLEAU:
        n = len(before.columns[mv.src])
        grab_depth = n - mv.length      # top card of the run that carries the rest
        src = gr.ratio_to_mouse(*layout.card_grab_point(mv.src, grab_depth))
        dst = _col_drop_point(gr, layout, before, mv.dst)
        return [("drag", src, dst)]

    if mv.kind is MoveKind.TO_FREE:
        n = len(before.columns[mv.src])
        src = gr.ratio_to_mouse(*layout.card_grab_point(mv.src, n - 1))
        dst = gr.ratio_to_mouse(*layout.free_center(mv.dst))
        return [("drag", src, dst)]

    if mv.kind is MoveKind.FROM_FREE:
        src = gr.ratio_to_mouse(*layout.free_center(mv.src))
        dst = _col_drop_point(gr, layout, before, mv.dst)
        return [("drag", src, dst)]

    if mv.kind is MoveKind.DRAGON:
        return [("click", gr.ratio_to_mouse(*layout.dragon_button(mv.src)))]

    raise ValueError(mv.kind)
