"""Top-level loop: new game -> read -> solve -> execute -> detect win -> count,
until ``target_wins`` is reached. Unsolvable/timeout deals and non-wins reroll
for free (a fresh deal costs nothing).
"""
from __future__ import annotations

import logging
import time

from . import abort
from .config import Settings, GeometryConfig
from .executor import Executor, Outcome
from .session import Session
from .solver import solve_best

log = logging.getLogger("shenzhen.orchestrator")


class Bot:
    def __init__(self, settings: Settings, geom: GeometryConfig):
        self.settings = settings
        self.session = Session.create(settings, geom)
        self.executor = Executor(self.session)

    def new_game(self) -> None:
        s = self.session
        s.click_ratio(*s.layout.new_game())
        time.sleep(self.settings.deal_settle_ms / 1000.0)

    def run(self, target_wins: int | None = None) -> int:
        target = target_wins if target_wins is not None else self.settings.target_wins
        s = self.session
        s.raise_window()
        time.sleep(0.3)
        wins = deals = 0
        t0 = time.monotonic()
        try:
            while wins < target:
                abort.check()
                self.new_game()
                board = s.read_state_stable()
                if board.validate_deck() != []:
                    log.warning("fresh-deal misread (%d issues); recapturing", len(board.validate_deck()))
                    time.sleep(0.4)
                    board = s.read_state_stable()
                    if board.validate_deck() != []:
                        log.warning("still misread; rerolling")
                        continue
                deals += 1
                res = solve_best(board, self.settings.supermove_rule, self.settings.solve_time_s)
                if res.moves is None:
                    log.info("deal %d %s (%d nodes) -> reroll", deals, res.reason, res.nodes)
                    continue
                log.info("deal %d solved in %.2fs (%d moves, %d nodes); executing",
                         deals, res.elapsed_s, len(res.moves), res.nodes)
                outcome = self.executor.execute_plan(res.moves, board)
                if outcome is not Outcome.WIN and self.executor.dragon_finish_win():
                    # A near-won board is often one exposed-dragon-collect from
                    # victory; never reset without trying the three collect buttons.
                    log.info("deal %d finished by last-chance dragon collect", deals)
                    outcome = Outcome.WIN
                if outcome is Outcome.WIN:
                    wins += 1
                    rate = 100 * wins / deals
                    log.info("WIN %d/%d  (deal %d, %.0f%% win/deal, %.1f min elapsed)",
                             wins, target, deals, rate, (time.monotonic() - t0) / 60)
                    # (the executor already waited out the victory + registration)
                else:
                    log.warning("deal %d not won (%s) -> reroll", deals, outcome.value)
        except abort.AbortRequested as e:
            log.warning("aborted: %s", e)
        except KeyboardInterrupt:
            log.warning("interrupted")
        log.info("DONE: %d wins over %d deals in %.1f min", wins, deals, (time.monotonic() - t0) / 60)
        return wins
