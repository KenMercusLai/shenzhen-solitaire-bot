from shenzhen.state import make_state, random_deal
from shenzhen.solver import solve, solve_best, verify_solution, SolveBudget
from shenzhen.moves import UNLIMITED


def test_already_won_after_normalization():
    # nine of each on column tops with everything else done -> closure alone wins.
    s = make_state(
        [["R9"], ["G9"], ["B9"]] + [[]] * 5,
        free=["R*", "G*", "B*"], found=(8, 8, 8), flower=True,
    )
    res = solve(s)
    assert res.reason == "solved" and res.moves == []


def test_solver_wins_stacked_red_dragons():
    # The user's "easy case" that kept failing out: only the four 中(red) dragons
    # remain -- a 2-stack and two singletons -- everything else collected. The
    # model must unstack the buried dragon, then collect, to win. Rerolling this
    # winnable board (instead of playing it out) was throwing away wins.
    s = make_state(
        [["RD", "RD"], ["RD"], ["RD"], [], [], [], [], []],
        free=[None, "G*", "B*"], found=(9, 9, 9), flower=True,
    )
    assert s.validate_deck() == []
    res = solve_best(s, UNLIMITED, total_time_s=5.0)
    assert res.moves is not None and verify_solution(s, res.moves, UNLIMITED)
    assert len(res.moves) == 2   # unstack, then collect


def test_solver_finds_a_required_move():
    # R7 is buried under R8; all free cells are locked, so R8 must move onto G9.
    s = make_state(
        [["R7", "R8"], ["R9"], ["G8"], ["G9"], ["B8"], ["B9"], [], []],
        free=["R*", "G*", "B*"], found=(6, 7, 7), flower=True,
    )
    assert s.validate_deck() == []
    res = solve(s)
    assert res.reason == "solved"
    assert res.moves is not None and len(res.moves) >= 1
    assert verify_solution(s, res.moves)


def test_random_deals_solve_and_verify():
    # Ships with UNLIMITED group moves (matches the real game: ~98% solvable).
    solved = 0
    seeds = range(8)
    for seed in seeds:
        deal = random_deal(seed)
        assert deal.validate_deck() == []
        res = solve_best(deal, rule=UNLIMITED, total_time_s=6.0)
        if res.moves is not None:
            assert verify_solution(deal, res.moves, UNLIMITED), f"seed {seed} produced an illegal/non-winning plan"
            solved += 1
    assert solved >= 6, f"only solved {solved}/{len(list(seeds))}"
