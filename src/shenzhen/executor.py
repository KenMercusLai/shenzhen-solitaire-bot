"""Execute-verify-recover: the robustness keystone.

Replay the plan in lockstep with a ``predicted`` state. After each move (every K,
and always after dragon collects / column-emptying moves) re-read the board; if
it diverges from prediction -- a CV miss, a dropped drag, OR a mis-modeled rule
(e.g. a too-long run the game rejected) -- re-read and re-solve from the actual
state. Win is confirmed only by reading the board.
"""
from __future__ import annotations

import logging
import time
from enum import Enum

import numpy as np

from .actions import move_to_actions
from .moves import Move, MoveKind, apply
from .session import Session
from .solver import solve_best
from .state import is_locked

log = logging.getLogger("shenzhen.executor")


def _board_card_total(state) -> int:
    """Total cards a parsed board accounts for (a cleared victory board ~= 0)."""
    n = sum(len(c) for c in state.columns)
    n += sum(4 if is_locked(s) else 1 for s in state.free if s is not None)
    n += sum(state.found) + (1 if state.flower else 0)
    return n


class Outcome(Enum):
    WIN = "win"
    STUCK = "stuck"          # re-solve gave up / thrash cap hit -> orchestrator rerolls
    NOT_WIN = "not_win"      # plan finished but board isn't a win -> reroll


class Executor:
    def __init__(self, session: Session):
        self.s = session
        self.rule = session.settings.supermove_rule

    def _do_move(self, mv, before):
        for act in move_to_actions(mv, self.s.gr, self.s.layout, before):
            if act[0] == "drag":
                self.s.mouse.drag(act[1], act[2])
            else:
                self.s.mouse.click(act[1])
            time.sleep(0.02)

    def _won(self, obs) -> bool:
        """True if the board is won. Beyond the model's own ``is_win`` (which needs
        the 3 locked free cells to read correctly), accept the definitive signal
        that the end-state read keeps missing: all 27 numbers up + flower placed +
        an EMPTY tableau means the 12 dragons can only be in the 3 locked cells
        (12 can't fit 3 cells any other way), so it's a win even when those cells
        read as garbage. Guarded against a blank/dark capture, which also parses to
        found=999 + empty columns (no bright pixels -> 0 cards -> inferred 9s)."""
        if obs.is_win():
            return True
        if (obs.found == (9, 9, 9) and obs.flower
                and sum(len(c) for c in obs.columns) == 0):
            return float(self.s.felt_fast().mean()) > 20    # reject blank frames
        return False

    def _settle_to_valid(self, max_rounds: int = 12):
        """Patiently re-read until the board parses to a valid (or already near-won)
        state, so a transient misread doesn't cost a winnable game.

        A misread mid-execution is almost always temporary -- the game is still
        animating an auto-collect cascade or a multi-card move, and the settled
        board reads clean a beat later (verified: dumps captured right after a
        reroll re-read as VALID). So wait LONGER than a normal post-move read here
        (a full settle per round, several rounds) before giving up. Near the end,
        also press the three dragon-collect buttons each round: harmless when no
        set is ready, and exactly the nudge a stalled "collect the dragons" finish
        needs (the user's "just press the button" case). Returns ``(state, ok)``
        with ``ok`` == the board is deck-valid or near-cleared."""
        obs = self.s.read_state_stable(min_wait_s=1.2, need_stable=6)
        for _ in range(max_rounds):
            if _board_card_total(obs) < 6 or obs.validate_deck() == []:
                return obs, True
            if _board_card_total(obs) <= 16:        # endgame -> nudge a ready dragon set
                for suit in range(3):
                    self.s.click_ratio(*self.s.layout.dragon_button(suit))
                    time.sleep(0.25)
            obs = self.s.read_state_stable(min_wait_s=1.5, need_stable=6)
        return obs, (_board_card_total(obs) < 6 or obs.validate_deck() == [])

    def _try_dragon_finish(self) -> bool:
        """Last resort before rerolling: a near-win can stall when the final dragon
        set just needs its collect button pressed and our read of that sparse
        end-state failed. Pressing a non-ready dragon button is harmless, so press
        all three, wait, and report whether the board then shows a win."""
        log.info("pressing dragon-collect buttons before rerolling")
        for suit in range(3):
            self.s.click_ratio(*self.s.layout.dragon_button(suit))
            time.sleep(0.3)
        # the final collect + any remaining auto-finish can take a few seconds
        for _ in range(5):
            obs = self.s.read_state_stable(min_wait_s=0.8, need_stable=4)
            if _board_card_total(obs) < 6 or (obs.validate_deck() == [] and obs.is_win()):
                return True
            time.sleep(1.2)
        return False

    def _press_all_dragons(self) -> None:
        for suit in range(3):
            self.s.click_ratio(*self.s.layout.dragon_button(suit))
            time.sleep(0.3)

    def _spread_and_collect(self, max_rounds: int = 8) -> bool:
        """User-requested brute-force endgame fallback: never leave a board with
        stacked dragons unfinished while there's open space. Each round, LAY EVERY
        STACKED COLUMN OUT -- move the top card of every multi-card column (tallest
        first) into an empty column (preferred, so free cells stay open for the
        collect to land in) or a free cell -- then press all three collect buttons.
        Repeat until the four-of-a-color sets all collect and the board clears.

        Uses STRUCTURAL column lengths (reliable) to decide what to lay out, not
        card-face reads (which misread in the dragon-only endgame), and re-reads
        each round so a wrong move self-corrects. Logs each round. Wins on clear."""
        stuck = 0
        for r in range(max_rounds):
            self._press_all_dragons()
            obs = self.s.read_state_stable(min_wait_s=0.7, need_stable=5)
            if self._won(obs) or _board_card_total(obs) < 6:
                return True
            empty_cols = [j for j, c in enumerate(obs.columns) if not c]
            empty_free = [j for j, s in enumerate(obs.free) if s is None]
            multi = sorted((ci for ci, c in enumerate(obs.columns) if len(c) >= 2),
                           key=lambda ci: -len(obs.columns[ci]))
            log.info("spread round %d: tableau=%d multi-cols=%s empty-cols=%s empty-free=%s",
                     r, sum(len(c) for c in obs.columns), multi, empty_cols, empty_free)
            dests = [("col", j) for j in empty_cols] + [("free", j) for j in empty_free]
            if not multi or not dests:
                stuck += 1                   # nothing to lay out / nowhere to put it
                if stuck >= 2:               # and pressing isn't clearing -> give up
                    break
                continue
            stuck = 0
            for ci in multi:                 # lay out as many stacks as fit this round
                if not dests:
                    break
                kind, dj = dests.pop(0)
                mv = (Move(MoveKind.TABLEAU, ci, dj, 1) if kind == "col"
                      else Move(MoveKind.TO_FREE, ci, dj, 1))
                self._do_move(mv, obs)
                time.sleep(0.35)
        self._press_all_dragons()
        obs = self.s.read_state_stable(min_wait_s=0.8, need_stable=5)
        return self._won(obs) or _board_card_total(obs) < 6

    def dragon_finish_win(self) -> bool:
        """Last-chance dragon finish before a deal is thrown away. A board is very
        often one dragon-collect from victory but our dragon read/exec missed it.
        First press all three collect buttons (harmless when no set is ready); if
        that doesn't finish it AND the board is a near-won endgame with stacked
        dragons and open space, brute-force lay the cards out and collect (the
        user's stacked-中 case our solve/exec keeps missing). Called by the
        orchestrator on EVERY non-win outcome -- no reroll path may skip it.
        Returns True on a win."""
        before = self.s.felt_fast()
        obs = self.s.read_state_stable(min_wait_s=0.6, need_stable=4)
        if self._won(obs):                               # already won; cells misread
            log.info("board won (all numbers up + empty tableau) -> WIN")
            self._wait_for_victory(before)
            return True
        if self._try_dragon_finish():
            self._wait_for_victory(before)
            return True
        obs = self.s.read_state_stable(min_wait_s=0.6, need_stable=4)
        if self._won(obs):                               # pressing completed it
            self._wait_for_victory(before)
            return True
        tableau = sum(len(c) for c in obs.columns)       # structural -> reliable
        has_space = obs.free_empty_count() > 0 or obs.empty_columns() > 0
        # Endgame == few cards left on the tableau. Gate on the STRUCTURAL count
        # only (a misread foundation could otherwise fire spread on a full board).
        near_won = has_space and tableau <= 12
        log.info("dragon_finish: tableau=%d found=%s space=%s -> spread=%s",
                 tableau, obs.found, has_space, near_won)
        if near_won and self._spread_and_collect():
            log.info("spread-and-collect finished the game -> WIN")
            self._wait_for_victory(before)
            return True
        return False

    def _wait_for_victory(self, before_small, max_wait_s: float = 14.0, settle_s: float = 2.0) -> None:
        """The model reaches a win before the GAME finishes playing it out (final
        cards fly to the foundations, then a victory flourish). If we deal a NEW
        GAME during that, the win never registers toward the achievement. So wait
        until the felt has CHANGED from the pre-win board AND held still for
        ``settle_s``, then a buffer for the game to record the win."""
        t0 = time.monotonic()
        prev = None
        stable_since = None
        while time.monotonic() - t0 < max_wait_s:
            cur = self.s.felt_fast()
            changed = float(np.abs(cur - before_small).mean()) > 1.2
            if prev is not None and float(np.abs(cur - prev).mean()) < 0.8:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif changed and time.monotonic() - stable_since >= settle_s:
                    break
            else:
                stable_since = None
            prev = cur
            time.sleep(0.1)
        time.sleep(self.s.settings.win_anim_ms / 1000.0)   # registration buffer

    def _read_valid(self, min_wait_s: float = 0.12, need_stable: int = 2,
                    gap_ms: int = 70, retries: int = 3):
        """Read the board (locked cells detected by CV) once it settles, retrying
        through transient misreads. Timing is set by the caller per move so quiet
        moves (no auto-collect) read fast."""
        for _ in range(retries):
            obs = self.s.read_state_stable(min_wait_s=min_wait_s, need_stable=need_stable, gap_ms=gap_ms)
            if obs.validate_deck() == []:
                return obs
            time.sleep(0.1)
        return obs  # last (possibly invalid) read; caller decides

    def _read_settled(self, before_small, n_auto: int):
        """``read_after_move`` with the settle window scaled to the expected
        auto-collect cascade. A move that sends several cards cascading to the
        foundations keeps the board sliding for a while; demand more sustained
        stillness (and allow more time) so we don't read -- or issue the next
        drag -- while cards are still auto-sorting."""
        extra = min(max(n_auto, 0), 8)
        return self.s.read_after_move(
            before_small,
            need_stable=2 + extra,
            min_wait_s=0.05 + 0.18 * extra,
            max_wait_s=4.0 + 0.9 * extra,
        )

    def execute_plan(self, plan, start) -> Outcome:
        st = self.s.settings
        predicted = start
        i = 0
        resolves = 0
        while i < len(plan):
            mv = plan[i]
            before = predicted
            before_small = self.s.felt_fast()
            self._do_move(mv, before)
            predicted = apply(predicted, mv, self.rule)
            i += 1

            # The model is kept in sync by verify-recover, so once it reaches a win
            # the game is won -- but wait for the game to actually play the victory
            # out (and register it) before returning, or the next deal cancels it.
            if predicted.is_win():
                self._wait_for_victory(before_small)
                return Outcome.WIN

            # Read once the board has actually CHANGED from before the move and
            # settled. Scale the wait by how many cards this move auto-collects so
            # the next drag never fires while the board is still auto-sorting.
            n_auto = (sum(predicted.found) - sum(before.found)
                      + (1 if predicted.flower and not before.flower else 0))
            obs, changed = self._read_settled(before_small, n_auto)
            # A move that left the felt UNCHANGED never landed (missed grab, or the
            # target card auto-moved out from under the pointer). Re-issue the same
            # drag a few times before trusting the read -- one missed click
            # otherwise corrupts the model and dooms the whole deal.
            tries = 0
            while not changed and tries < 3:
                tries += 1
                self._do_move(mv, before)
                obs, changed = self._read_settled(before_small, n_auto)

            if obs.validate_deck() != []:
                # Don't throw a winnable board away on a transient misread: settle
                # patiently (nudging a stalled dragon endgame with the collect
                # buttons), then re-solve from whatever valid board we recover and
                # play it out. A won board clears to ~empty. Only reroll if it
                # never settles to a readable state.
                obs, ok = self._settle_to_valid()
                if _board_card_total(obs) < 6 or self._won(obs):
                    log.info("board cleared/won after move %d -> WIN", i)
                    self._wait_for_victory(before_small)
                    return Outcome.WIN
                if not ok:
                    log.warning("board read invalid (%d issues) after move %d; rerolling",
                                len(obs.validate_deck()), i)
                    if st.screenshot_on_failure:
                        self._dump(obs)
                    return Outcome.STUCK
                # recovered a valid board (possibly nudged by dragon collects) ->
                # fall through; the divergence check below re-solves from it.
            if self._won(obs):
                self._wait_for_victory(before_small)
                return Outcome.WIN

            diverged = obs.key() != predicted.key()
            # A DRAGON collect is the one move whose destination cell the GAME
            # chooses, so realign the plan's free-cell indices to the actual board
            # even when the canonical key matches.
            if diverged or mv.kind is MoveKind.DRAGON:
                if diverged:
                    log.warning("divergence after move %d (%s); re-solving from board", i, mv.kind.name)
                    self._dump(obs) if st.screenshot_on_failure else None
                else:
                    log.info("dragon collect at move %d; realigning free-cell indices from CV", i)
                res = solve_best(obs, self.rule, st.solve_time_s)
                if res.moves is None:
                    if self._try_dragon_finish():
                        log.info("dragon-collect finished the game -> WIN")
                        self._wait_for_victory(before_small)
                        return Outcome.WIN
                    log.warning("no solution from recovered state (%s); rerolling", res.reason)
                    return Outcome.STUCK
                plan, predicted, i = res.moves, obs, 0
                if diverged:
                    resolves += 1
                    if resolves > st.max_resolves:
                        log.warning("re-solve cap reached; rerolling")
                        return Outcome.STUCK

        final = self._read_valid(min_wait_s=0.3)
        if predicted.is_win() and _board_card_total(final) < 6:
            return Outcome.WIN
        return Outcome.WIN if (final.validate_deck() == [] and final.is_win()) else Outcome.NOT_WIN

    def _dump(self, state) -> None:
        from pathlib import Path
        import cv2
        from .config import repo_config_dir
        d = repo_config_dir().parent / "assets" / "debug"
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        cv2.imwrite(str(d / f"divergence-{stamp}.png"), self.s.image())
        (d / f"divergence-{stamp}.txt").write_text(state.render() + "\n\n" + "\n".join(state.validate_deck()))
