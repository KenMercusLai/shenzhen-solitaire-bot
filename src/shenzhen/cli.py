"""Command-line entrypoint.

  shenzhen-bot windows                 list on-screen windows
  shenzhen-bot doctor                  check Screen Recording + Accessibility
  shenzhen-bot capture [--name N]      save a window screenshot to assets/debug
  shenzhen-bot calibrate-window [--owner S]
  shenzhen-bot overlay                 draw layout anchors over a live capture
  shenzhen-bot felt [--rx --ry]        sample the tableau background color
  shenzhen-bot skeleton                write a blank labels.json to fill in
  shenzhen-bot build-table --labels P  build the recognition table from labels
  shenzhen-bot read-once               read & print the current board
  shenzhen-bot solve-seed --seed N     solve a synthetic deal (no game needed)
  shenzhen-bot run [--target N]        play until N wins
"""
from __future__ import annotations

import argparse
import logging
import sys


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_windows(args) -> int:
    from .capture import list_windows
    for w in sorted(list_windows(), key=lambda w: -w.bounds[2] * w.bounds[3]):
        print(f"{w.owner!r:30s} title={w.title!r:24s} id={w.window_id:<7d} "
              f"bounds={tuple(round(x) for x in w.bounds)}")
    return 0


def cmd_doctor(args) -> int:
    ok = True
    # Screen Recording: a real capture is non-black
    try:
        from .config import Settings
        from .capture import find_game_window, grab_window_image
        w = find_game_window(Settings.load().owner_substr)
        img = grab_window_image(w.window_id)
        bright = float(img.mean())
        if bright < 8:
            print("FAIL Screen Recording: capture is black. Grant it to your terminal in "
                  "System Settings > Privacy & Security > Screen Recording, then relaunch.")
            ok = False
        else:
            print(f"OK   Screen Recording (captured {img.shape[1]}x{img.shape[0]}, mean {bright:.0f})")
    except Exception as e:
        print(f"WARN could not capture game window ({e}). Is the game open?")
    # Accessibility: prefer the authoritative AXIsProcessTrusted() if reachable,
    # else post a harmless event (soft check -- can't detect a silent drop).
    ax = None
    for mod in ("ApplicationServices", "HIServices", "Quartz"):
        try:
            m = __import__(mod, fromlist=["AXIsProcessTrusted"])
            ax = m.AXIsProcessTrusted
            break
        except Exception:
            continue
    if ax is not None:
        if ax():
            print("OK   Accessibility (this process is trusted for synthetic input)")
        else:
            print("FAIL Accessibility: not trusted. Grant it to your terminal in System "
                  "Settings > Privacy & Security > Accessibility, then relaunch.")
            ok = False
    else:
        try:
            from .io_mouse import move_to
            import Quartz
            loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            move_to(loc.x, loc.y)
            print("WARN Accessibility unverifiable here; posted a test event. If in-game "
                  "clicks do nothing, grant Accessibility to your terminal and relaunch.")
        except Exception as e:
            print(f"FAIL Accessibility: {e}")
            ok = False
    return 0 if ok else 1


def cmd_capture(args) -> int:
    from .calibrate import capture_screenshot
    capture_screenshot(name=args.name)
    return 0


def cmd_calibrate_window(args) -> int:
    from .calibrate import calibrate_window
    calibrate_window(args.owner)
    return 0


def cmd_overlay(args) -> int:
    from .calibrate import draw_overlay
    draw_overlay()
    return 0


def cmd_felt(args) -> int:
    from .calibrate import sample_felt
    sample_felt(rx=args.rx, ry=args.ry)
    return 0


def cmd_skeleton(args) -> int:
    from .calibrate import dump_label_skeleton
    dump_label_skeleton(max_depth=args.max_depth)
    return 0


def cmd_build_table(args) -> int:
    from .calibrate import build_table
    build_table(args.labels)
    return 0


def cmd_read_once(args) -> int:
    from .config import Settings, GeometryConfig
    from .recognize import Recognizer
    from .config import repo_config_dir
    from .session import Session
    s = Session.create(Settings.load(), GeometryConfig.load(), Recognizer.load(repo_config_dir()))
    state = s.read_state_stable()
    print(state.render())
    problems = state.validate_deck()
    print("\nvalidate_deck:", "OK" if not problems else f"{len(problems)} problems")
    for p in problems[:20]:
        print("  -", p)
    return 0 if not problems else 1


def cmd_solve_seed(args) -> int:
    from .state import random_deal
    from .solver import solve_best, verify_solution
    from .moves import UNLIMITED
    d = random_deal(args.seed)
    print(d.render(), "\n")
    res = solve_best(d, UNLIMITED, total_time_s=args.time)
    if res.moves is None:
        print(f"no solution ({res.reason}, {res.nodes} nodes, {res.elapsed_s:.2f}s)")
        return 1
    print(f"solved: {len(res.moves)} moves, {res.nodes} nodes, {res.elapsed_s:.2f}s, "
          f"verified={verify_solution(d, res.moves, UNLIMITED)}")
    return 0


def cmd_run(args) -> int:
    from .config import Settings, GeometryConfig
    from .orchestrator import Bot
    settings = Settings.load()
    bot = Bot(settings, GeometryConfig.load())
    bot.run(args.target)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="shenzhen-bot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("windows").set_defaults(func=cmd_windows)
    sub.add_parser("doctor").set_defaults(func=cmd_doctor)

    sp = sub.add_parser("capture"); sp.add_argument("--name", default="capture"); sp.set_defaults(func=cmd_capture)
    sp = sub.add_parser("calibrate-window"); sp.add_argument("--owner", default=None); sp.set_defaults(func=cmd_calibrate_window)
    sub.add_parser("overlay").set_defaults(func=cmd_overlay)
    sp = sub.add_parser("felt"); sp.add_argument("--rx", type=float, default=0.012); sp.add_argument("--ry", type=float, default=0.5); sp.set_defaults(func=cmd_felt)
    sp = sub.add_parser("skeleton"); sp.add_argument("--max-depth", type=int, default=6); sp.set_defaults(func=cmd_skeleton)
    sp = sub.add_parser("build-table"); sp.add_argument("--labels", required=True); sp.set_defaults(func=cmd_build_table)
    sub.add_parser("read-once").set_defaults(func=cmd_read_once)
    sp = sub.add_parser("solve-seed"); sp.add_argument("--seed", type=int, default=0); sp.add_argument("--time", type=float, default=8.0); sp.set_defaults(func=cmd_solve_seed)
    sp = sub.add_parser("run"); sp.add_argument("--target", type=int, default=None); sp.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
