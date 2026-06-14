from shenzhen.state import make_state
from shenzhen.moves import (
    Move, MoveKind, legal_moves, apply, auto_collect_closure, maximal_run_length,
)
from shenzhen.cards import parse_label


def _col(labels):
    return tuple(parse_label(x) for x in labels)


def test_maximal_run_length():
    assert maximal_run_length(_col(["B7", "G6", "R5"])) == 3   # valid descending run
    assert maximal_run_length(_col(["B7", "G6", "G5"])) == 1   # same-suit break at top
    assert maximal_run_length(_col(["RD"])) == 1               # lone dragon
    assert maximal_run_length(()) == 0


def test_aces_auto_collect_in_order():
    s = make_state([["R1"], ["G1"], ["B1"]] + [[]] * 5)
    out = auto_collect_closure(s)
    assert out.found == (1, 1, 1)
    assert all(len(c) == 0 for c in out.columns)


def test_flower_auto_places_only_when_exposed():
    exposed = auto_collect_closure(make_state([["FL"]] + [[]] * 7))
    assert exposed.flower is True and len(exposed.columns[0]) == 0

    buried = auto_collect_closure(make_state([["FL", "R5"]] + [[]] * 7))
    assert buried.flower is False and len(buried.columns[0]) == 2


def test_safe_rule_matches_game():
    # Game rule (verified live): auto-collect (S,r) when found[S]==r-1 and BOTH
    # other suits are at >= r-1. Aces always collect.
    aces = auto_collect_closure(make_state([["R1"], ["G1"], ["B1"]] + [[]] * 5))
    assert aces.found == (1, 1, 1)
    # R2 collects only once both others reach 1 (not at (1,0,0)).
    assert auto_collect_closure(make_state([["R2"]] + [[]] * 7, found=(1, 0, 0))).found == (1, 0, 0)
    assert auto_collect_closure(make_state([["R2"]] + [[]] * 7, found=(1, 1, 1))).found == (2, 1, 1)
    # G3 must NOT collect at (R1,G2,B1) -- R2/B2 still out (the live divergence).
    g3 = auto_collect_closure(make_state([["G3"]] + [[]] * 7, found=(1, 2, 1)))
    assert g3.found == (1, 2, 1) and g3.columns[0] == (parse_label("G3"),)
    assert auto_collect_closure(make_state([["G3"]] + [[]] * 7, found=(2, 2, 2))).found == (2, 3, 2)


def test_tableau_move_enumerated_and_applied():
    s = make_state([["R5"], ["G6"]] + [[]] * 6)
    mv = Move(MoveKind.TABLEAU, 0, 1, 1)
    assert mv in legal_moves(s)
    out = apply(s, mv)
    assert out.columns[0] == ()                                    # source emptied
    assert out.columns[1] == (parse_label("G6"), parse_label("R5"))  # run landed, positions kept
    assert len(out.columns) == 8


def test_dragon_collection():
    # all four red dragons exposed (3 on column tops + 1 parked), one empty free cell
    s = make_state(
        [["RD"], ["RD"], ["RD"], [], [], [], [], []],
        free=["RD", None, None],
    )
    mv = Move(MoveKind.DRAGON, 0)
    assert mv in legal_moves(s)
    out = apply(s, mv)
    locked_cells = [x for x in out.free if x is not None and x >= 100]
    assert len(locked_cells) == 1
    assert all(len(c) == 0 for c in out.columns[:3])


def test_dragon_collection_requires_unstacking():
    # The "fail-out" case: 中(red) dragons dealt as a 2-stack plus two singletons.
    # All four are present, but the buried one in the stack is NOT exposed, so the
    # collect is illegal until the top one is moved off (the "move a card first,
    # then collect" case). The model must unstack, THEN collect.
    s = make_state(
        [["RD", "RD"], ["RD"], ["RD"], [], [], [], [], []],
        free=[None, "G*", "B*"], found=(9, 9, 9), flower=True,
    )
    assert s.validate_deck() == []
    assert Move(MoveKind.DRAGON, 0) not in legal_moves(s)   # two reds stacked -> only 3 exposed
    # the legal unstack moves are exactly "move the stack's top dragon off"
    unstack = next(m for m in legal_moves(s)
                   if m.src == 0 and m.kind in (MoveKind.TO_FREE, MoveKind.TABLEAU))
    after = apply(s, unstack)
    assert Move(MoveKind.DRAGON, 0) in legal_moves(after)   # now all four exposed
    won = apply(after, Move(MoveKind.DRAGON, 0))
    assert won.is_win()
