"""Calibration tooling (run via the CLI). Produces the data files the live IO
needs, all derived from real screenshots:

  * ``settings.yaml``   -- window owner + scale (``calibrate window``)
  * ``geometry.yaml``   -- letterbox + layout ratios (hand-tuned via ``overlay``)
  * ``hashes.json`` / ``refs.npz`` -- recognition table (``build-table``)

A single fresh deal exposes all 31 distinct faces (every number 1-9 x3 appears
once somewhere -- tableau or foundation -- plus the 3 dragon faces and flower),
so one labeled deal builds the whole table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import cards
from .capture import find_game_window, grab_window_image
from .config import Settings, GeometryConfig, repo_config_dir
from .geometry import GameRect, Layout, detect_scale
from .recognize import Recognizer, normalize_glyph, _crop_ratio_box, read_board

DEBUG_DIR = repo_config_dir().parent / "assets" / "debug"


def _gr(settings: Settings, geom: GeometryConfig):
    window = find_game_window(settings.owner_substr)
    scale = detect_scale(window.bounds)
    return window, GameRect.from_window(window.bounds, geom.letterbox, scale)


def calibrate_window(owner_substr: str | None = None) -> Settings:
    settings = Settings.load()
    if owner_substr:
        settings.owner_substr = owner_substr
    window = find_game_window(settings.owner_substr)
    scale = detect_scale(window.bounds)
    print(f"window: owner={window.owner!r} id={window.window_id} pid={window.pid}")
    print(f"bounds(logical)={tuple(round(x) for x in window.bounds)}  scale={scale}")
    settings.save()
    print(f"saved owner_substr={settings.owner_substr!r} to settings.yaml")
    return settings


def capture_screenshot(settings: Settings | None = None, name: str = "capture") -> Path:
    settings = settings or Settings.load()
    window = find_game_window(settings.owner_substr)
    img = grab_window_image(window.window_id)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    import cv2
    out = DEBUG_DIR / f"{name}.png"
    cv2.imwrite(str(out), img)
    print(f"saved {out}  ({img.shape[1]}x{img.shape[0]})  mean={img.mean():.1f}")
    return out


def draw_overlay(settings: Settings | None = None, geom: GeometryConfig | None = None,
                 max_depth: int = 6) -> Path:
    """Draw every anchor (card centers, glyph boxes, cells, buttons) onto a live
    capture so layout ratios can be eyeballed and tuned in geometry.yaml."""
    import cv2
    settings = settings or Settings.load()
    geom = geom or GeometryConfig.load()
    _, gr = _gr(settings, geom)
    lo = geom.layout
    img = grab_window_image(find_game_window(settings.owner_substr).window_id)

    def dot(rx, ry, color, r=6):
        x, y = gr.ratio_to_image_px(rx, ry)
        cv2.circle(img, (x, y), r, color, -1)

    def box(b, color):
        x0, y0 = gr.ratio_to_image_px(b[0], b[1])
        x1, y1 = gr.ratio_to_image_px(b[2], b[3])
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)

    # game-rect border
    box((0, 0, 1, 1), (255, 255, 0))
    for c in range(8):
        for d in range(max_depth):
            dot(*lo.card_grab_point(c, d), (0, 0, 255), 4)
            box(lo.glyph_box(c, d), (0, 255, 0))
    for i in range(3):
        dot(*lo.free_center(i), (255, 0, 0), 7)
        box(lo.cell_glyph_box(*lo.free_center(i)), (0, 255, 0))
        dot(*lo.found_center(i), (255, 0, 255), 7)
        box(lo.cell_glyph_box(*lo.found_center(i)), (0, 255, 0))
        dot(*lo.dragon_button(i), (0, 255, 255), 7)
    dot(*lo.flower_center(), (200, 200, 255), 7)
    box(lo.cell_glyph_box(*lo.flower_center()), (0, 255, 0))
    dot(*lo.new_game(), (255, 255, 255), 9)

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out = DEBUG_DIR / "overlay.png"
    cv2.imwrite(str(out), img)
    half = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
    cv2.imwrite(str(DEBUG_DIR / "overlay_half.png"), half)
    print(f"saved {out}")
    return out


def sample_felt(settings: Settings | None = None, geom: GeometryConfig | None = None,
                rx: float = 0.012, ry: float = 0.5) -> tuple[int, int, int]:
    settings = settings or Settings.load()
    geom = geom or GeometryConfig.load()
    _, gr = _gr(settings, geom)
    img = grab_window_image(find_game_window(settings.owner_substr).window_id)
    px, py = gr.ratio_to_image_px(rx, ry)
    patch = img[py - 4:py + 5, px - 4:px + 5].reshape(-1, 3).mean(axis=0)
    bgr = tuple(int(v) for v in patch)
    print(f"felt color at ({rx},{ry}) = BGR{bgr}")
    return bgr


def _box_for_pos(lo: Layout, pos: str):
    """Map a label-position key to its glyph ratio box."""
    if pos.startswith("c") and "d" in pos:
        c, d = pos[1:].split("d")
        return lo.glyph_box(int(c), int(d))
    if pos.startswith("free"):
        return lo.cell_glyph_box(*lo.free_center(int(pos[4:])))
    if pos.startswith("found"):
        return lo.cell_glyph_box(*lo.found_center(int(pos[5:])))
    if pos == "flower":
        return lo.cell_glyph_box(*lo.flower_center())
    raise ValueError(f"unknown position key {pos!r}")


def build_table(labels_path: str | Path, settings: Settings | None = None,
                geom: GeometryConfig | None = None, felt: tuple[int, int, int] | None = None) -> Recognizer:
    """Build the recognition table from ``{position_key: card_label}`` labels.

    Position keys: ``c<col>d<depth>`` (tableau), ``free<i>``, ``found<i>``,
    ``flower``. Label ``"__"`` (or empty) means skip.
    """
    import cv2
    settings = settings or Settings.load()
    geom = geom or GeometryConfig.load()
    _, gr = _gr(settings, geom)
    img = grab_window_image(find_game_window(settings.owner_substr).window_id)
    labels = json.loads(Path(labels_path).read_text())

    felt = felt or sample_felt(settings, geom)
    rec = Recognizer(felt_bgr=tuple(felt))
    crops_dir = DEBUG_DIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for pos, label in labels.items():
        if not label or label == "__":
            continue
        crop = _crop_ratio_box(img, gr, _box_for_pos(geom.layout, pos))
        rec.add_sample(label, crop)
        cv2.imwrite(str(crops_dir / f"{pos}_{label}.png"), crop)
        n += 1
    rec._rebuild()
    rec.save(repo_config_dir())
    distinct = sorted(rec.distinct)
    print(f"built bank from {n} labels; {len(distinct)} distinct faces: {distinct}")
    missing = _missing_faces(distinct)
    if missing:
        print(f"NOTE: faces not yet captured: {missing}")
    return rec


def augment(rounds: int = 40, max_per_label: int = 24, max_dist: float = 14000.0,
            min_margin: float = 0.0, settings: Settings | None = None,
            geom: GeometryConfig | None = None, report_every: int = 10) -> Recognizer:
    """Grow the template bank self-supervised. Deal fresh games and, PER CARD,
    harvest only the confidently-matched glyphs (low nearest-template distance,
    large margin over the runner-up). No need for the whole board to validate --
    the one ambiguous card per deal is simply skipped while its ~39 confident
    neighbours are banked. As coverage grows the ambiguous cases get templates of
    their own and become confident, so accuracy climbs each round."""
    import time
    from collections import Counter
    settings = settings or Settings.load()
    geom = geom or GeometryConfig.load()
    from .session import Session
    rec = Recognizer.load(repo_config_dir())
    sess = Session.create(settings, geom, rec)
    sess.raise_window(); time.sleep(0.4)
    added = valid = 0
    for r in range(rounds):
        sess.click_ratio(*geom.layout.new_game())
        img = sess.wait_until_stable()           # the deal animation runs 5-10s
        st = read_board(img, sess.gr, geom.layout, rec)
        if not st.validate_deck():
            valid += 1
        cnt = Counter(rec.labels)
        for c in range(8):
            for d in range(len(st.columns[c])):
                crop = _crop_ratio_box(img, sess.gr, geom.layout.glyph_box(c, d))
                lab, dist, margin = rec.classify_scored(crop)
                if (lab and dist is not None and dist <= max_dist
                        and margin is not None and margin >= min_margin
                        and cnt[lab] < max_per_label):
                    rec.add_sample(lab, crop); cnt[lab] += 1; added += 1
        rec._rebuild()
        if (r + 1) % report_every == 0:
            print(f"  round {r+1}: {len(rec.labels)} templates, {valid}/{r+1} deals fully valid", flush=True)
    rec.save(repo_config_dir())
    print(f"augment: +{added} templates -> {len(rec.labels)} total; {valid}/{rounds} deals fully valid at read-time")
    return rec


def harvest_play(deals: int = 12, moves_per: int = 16, cap: int = 15,
                 ceiling: float = 58000.0, margin: float = 12000.0,
                 settings: Settings | None = None, geom: GeometryConfig | None = None) -> Recognizer:
    """Extend the template bank to MID-GAME states. Fresh-deal templates miss the
    higher-distance renderings cards take once moved/stacked or parked in free
    cells, which is what makes mid-game reads occasionally misfire. This plays
    solver moves (trusting the model just to generate states) and, from every
    board that still validates, harvests the confidently-matched glyphs across
    columns, foundations, and (number-only) free cells. Saves after each deal."""
    import time
    from collections import Counter
    from .session import Session
    from .solver import solve_best
    from .moves import apply
    from .actions import move_to_actions
    from .recognize import _cell_filled
    settings = settings or Settings.load()
    geom = geom or GeometryConfig.load()
    lo = geom.layout
    rec = Recognizer.load(repo_config_dir())
    sess = Session.create(settings, geom, rec)
    sess.raise_window(); time.sleep(0.4)

    def harvest(im, st):
        cnt = Counter(rec.labels)
        def maybe(crop, numbers_only=False):
            lab, dist, m = rec.classify_scored(crop)
            if lab is None or dist is None or m is None:
                return
            if numbers_only and not (lab[0] in "RGB" and lab[1:].isdigit()):
                return            # a dragon in a free cell may be a locked stack -> skip
            if dist < ceiling and m >= margin and cnt[lab] < cap:
                rec.add_sample(lab, crop); cnt[lab] += 1
        for c in range(8):
            for d in range(len(st.columns[c])):
                maybe(_crop_ratio_box(im, sess.gr, lo.glyph_box(c, d)))
        for i in range(3):
            if _cell_filled(im, sess.gr, rec, *lo.free_center(i)):
                maybe(_crop_ratio_box(im, sess.gr, lo.cell_glyph_box(*lo.free_center(i))), numbers_only=True)
            if _cell_filled(im, sess.gr, rec, *lo.found_center(i)):
                maybe(_crop_ratio_box(im, sess.gr, lo.cell_glyph_box(*lo.found_center(i))))
        rec._rebuild()

    for deal in range(deals):
        sess.click_ratio(*lo.new_game()); im = sess.wait_until_stable()
        st = read_board(im, sess.gr, lo, rec)
        if st.validate_deck():
            continue
        harvest(im, st)
        res = solve_best(st, settings.supermove_rule, 6.0)
        if not res.moves:
            continue
        predicted = st
        for mv in res.moves[:moves_per]:
            try:
                for act in move_to_actions(mv, sess.gr, lo, predicted):
                    sess.mouse.drag(act[1], act[2]) if act[0] == "drag" else sess.mouse.click(act[1])
                    time.sleep(0.03)
            except Exception:
                break
            time.sleep(0.55)
            im = sess.image()
            st2 = read_board(im, sess.gr, lo, rec)
            if st2.validate_deck() == []:
                harvest(im, st2)
            predicted = apply(predicted, mv, settings.supermove_rule)
        rec.save(repo_config_dir())
        print(f"deal {deal+1}: bank {len(rec.labels)}", flush=True)
    rec.save(repo_config_dir())
    print(f"harvest_play DONE: bank {len(rec.labels)}")
    return rec


def _missing_faces(distinct: list[str]) -> list[str]:
    want = {f"{s}{r}" for s in "RGB" for r in range(1, 10)} | {f"{s}D" for s in "RGB"} | {"FL"}
    return sorted(want - {d.rstrip("*") for d in distinct})


def dump_label_skeleton(max_depth: int = 6) -> Path:
    """Write a labels.json skeleton (all positions blank) to fill in by reading
    the screenshot. Foundations/free/flower included."""
    skel = {}
    for c in range(8):
        for d in range(max_depth):
            skel[f"c{c}d{d}"] = ""
    for i in range(3):
        skel[f"free{i}"] = ""
        skel[f"found{i}"] = ""
    skel["flower"] = ""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out = DEBUG_DIR / "labels.json"
    out.write_text(json.dumps(skel, indent=2))
    print(f"wrote skeleton {out}")
    return out
