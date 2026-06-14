from shenzhen.state import make_state, random_deal, GameState, locked


def test_key_canonicalizes_column_and_free_order():
    a = make_state([["R5"], ["G6"], [], [], [], [], [], []], free=["B3", None, None])
    b = make_state([["G6"], ["R5"], [], [], [], [], [], []], free=[None, "B3", None])
    assert a.key() == b.key()          # column + free-cell order are irrelevant
    c = make_state([["R5"], ["G7"], [], [], [], [], [], []], free=["B3", None, None])
    assert a.key() != c.key()


def test_is_win():
    win = GameState(
        columns=tuple(() for _ in range(8)),
        free=(locked(0), locked(1), locked(2)),
        found=(9, 9, 9),
        flower=True,
    )
    assert win.is_win()
    assert not make_state([["R9"]] + [[]] * 7, free=["R*", "G*", "B*"],
                          found=(8, 9, 9), flower=True).is_win()


def test_validate_deck_on_full_deal():
    for seed in range(5):
        assert random_deal(seed).validate_deck() == []


def test_validate_deck_catches_misread():
    bad = random_deal(0)
    cols = [list(c) for c in bad.columns]
    cols[0][0] = cols[1][0]            # duplicate one card -> drops another
    broken = GameState(tuple(tuple(c) for c in cols), bad.free, bad.found, bad.flower)
    assert broken.validate_deck() != []
