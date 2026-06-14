# CLAUDE.md — working notes for this repo

A CV + synthetic-mouse bot that auto-wins the **SHENZHEN I/O** solitaire minigame
to farm its win-count achievement. macOS / Apple Silicon only (Quartz capture +
CGEvent input). It reads the board from a screenshot, solves it (perfect
information search), and plays it with mouse drags; after every move it re-reads
and re-solves on any divergence, so CV misreads, dropped drags, and a mis-modeled
rule all degrade to a self-correcting slowdown instead of a hard failure.

## Run / test

```bash
CLI="PYTHONPATH=src .venv/bin/python -m shenzhen.cli"
$CLI doctor                 # checks Screen Recording + Accessibility permissions
$CLI read-once              # print the parsed board from a live capture
$CLI run --target 100       # play until 100 wins (Ctrl-C / mouse-to-top-left aborts)
.venv/bin/python -m pytest -q   # pure-logic + solver + geometry tests (no game)
$CLI solve-seed --seed 3    # solve a synthetic deal offline (no game)
```

Game must be on the solitaire screen, **windowed**; grant the terminal Screen
Recording + Accessibility and **relaunch it**. See `README.md` for one-time
calibration.

## Architecture (also the build/test order)

```
cards -> state -> moves -> solver     pure logic, no macOS dep, fully unit-tested
geometry -> capture -> recognize       screen READ  (Retina-correct)
io_mouse -> actions                    screen WRITE (multi-segment Quartz drags)
executor -> orchestrator               execute-verify-recover loop + win counting
calibrate / cli                        one-time setup, entrypoints
```

The read/write layers sit behind clean interfaces, so a memory-hook backend could
replace `capture`/`recognize` + `io_mouse`/`actions` without touching the solver
or game model. CV is the chosen approach (all 40 cards are dealt face-up =
perfect information; rendering is deterministic pixel art).

## Game model (must match the real game exactly or the executor sees endless divergence)

- **Deck (40):** 3 number suits R/G/B × ranks 1–9 (27); 4 dragons each of R/G/B
  (12); 1 flower. `cards.py`: number = `1+suit*9+(rank-1)`, dragon = `28+suit`,
  flower = `0`. 中=red(R), 發=green(G), ▯/white=black(B).
- **Auto-collect (fixpoint after every move):** a number `(S,r)` collects iff
  `found[S]==r-1` AND both other suits' foundations `>= r-1`. The flower
  auto-places when exposed. Foundation placements are NOT enumerated as moves.
  (An earlier `r-2` guess diverged every move; r-1 is the documented rule.)
- **Supermove = UNLIMITED group moves** (`settings.yaml: supermove: unlimited`):
  only under unlimited is ~98% of deals solvable (matches Zachtronics).
- **Dragon collect:** all 4 of a colour must be EXPOSED (column top or alone in a
  free cell) AND a free cell available → they stack into one free cell, which
  locks permanently. The GAME picks the destination cell, so the executor
  re-solves from CV after every dragon collect to realign free-cell indices.
- **Win:** `found==(9,9,9)` + 12 dragons locked (3 cells) + flower placed.

## Hard-won facts (the "why"; code has the "how"). These took live debugging.

- **Recognition** (`recognize.py`): crop each card's top-left glyph and isolate
  ONLY the digit (the ink component above the gap to the suit mark) — including
  the suit mark shifted the bbox and made the same '9' land 97k apart. Suit comes
  from colour. Multi-template k-NN(=1) bank, harvested live; it's display-specific
  and **gitignored** (`config/templates.npz`, `config/recognizer.json`).
- **Column length must be STRUCTURAL** (cream-stack bottom vs felt), not per-glyph
  — this count is the reliable signal; card faces misread in the dragon endgame.
- **Foundation rank = HYBRID read:** trust the corner glyph when it matches
  confidently, else fall back to deck conservation `found[s] = 9 - (visible
  numbers of suit s)`. At rank 8–9 the big central suit graphic intrudes into the
  corner crop → garbage match → old code left `found=0` → near-won boards failed
  `validate_deck` and rerolled ("reset while winning"). Do NOT infer
  unconditionally: a confident glyph is independent of the tableau read, so it
  lets `validate_deck` still catch a structural column miscount; blanket inference
  hides the miscount and passes a corrupt board. Tell: `found[R7 G0 B4]` is
  impossible (red can't reach 7 unless green ≥ 6) ⇒ a foundation misread.
- **The dragon endgame is where deals were lost — never in the solver** (the solver
  handles stacked dragons fine: `tests/test_solver.py::test_solver_wins_stacked_red_dragons`).
  Three executor safeguards, all in `executor.py`:
  1. `_won(obs)`: all numbers up + flower + EMPTY tableau ⟹ win, even when the
     locked-cell read is garbage (12 dragons can only be in 3 locked cells).
     Guard against a blank/dark capture (which also parses to found=999+empty) via
     `felt_fast().mean() > 20`. This was the biggest win-loser: rerolling already-won boards.
  2. `dragon_finish_win()` (called by the orchestrator on EVERY non-win outcome):
     press all 3 collect buttons; if still stuck and it's a near-won endgame
     (`tableau <= 12`, structural) with open space, `_spread_and_collect()` lays
     every stacked column out into empty columns/cells and presses again.
  3. `_read_settled()` + retry: scale the post-move settle wait by how many cards
     a move auto-collects, and re-issue a drag up to 3× if the felt didn't change
     (a click that missed because cards were still auto-sorting otherwise corrupts
     the model for the whole deal).
- **Read only after the felt CHANGED from before the move AND settled**
  (`session.read_after_move`) — reading the brief stable window before a card
  snaps caused false divergences and re-drag thrash.
- **Confirm a win by reading the board, never by "plan finished."** Wait out the
  victory animation before counting (`_wait_for_victory`) or the next deal cancels
  the registration.

## Gotchas

- Retina: screenshots are physical px (2×), window/mouse are logical pts. All board
  anchors are RATIOS within the letterboxed game area; `geometry.GameRect`
  centralizes ratio↔pixel↔mouse. Round-trip tested at scale 1 and 2.
- Drags MUST be multi-segment with sleeps (`io_mouse.DragTuning`) or cards snap back.
- Solver plans are capped at 60 moves (`solve_best`); a degenerate long DFS plan is
  worse than rerolling.
- Failure screenshots + the parsed board dump land in `assets/debug/` (gitignored)
  on divergence — primary debugging artifact. `run` logs at INFO.

## Calibration artifacts (gitignored, regenerate per machine)

`config/templates.npz`, `config/recognizer.json` (recognition bank);
`config/geometry.yaml`, `config/settings.yaml` are tracked. Rebuild the bank via
`calibrate-window` → tune `geometry.yaml` with `overlay` → `skeleton` → fill
`labels.json` → `build-table`.
