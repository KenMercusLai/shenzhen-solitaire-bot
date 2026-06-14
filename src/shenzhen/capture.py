"""Window discovery + screen capture (macOS / Quartz).

Primary read path is :func:`grab_window_image` -- ``CGWindowListCreateImage`` for
a specific window id. It returns the window's backing store at physical
resolution, works even when the window is partially occluded or not frontmost,
and sidesteps mss's Retina region ambiguity. mss is offered as a faster region
grab for hot loops if ever needed.

Requires the **Screen Recording** permission (otherwise captures come back as the
desktop only / black).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["WindowInfo", "list_windows", "find_game_window", "grab_window_image", "grab_region"]


@dataclass(frozen=True, slots=True)
class WindowInfo:
    window_id: int
    owner: str
    title: str
    pid: int
    bounds: tuple[float, float, float, float]   # logical points (x, y, w, h)


def list_windows() -> list[WindowInfo]:
    import Quartz
    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    raw = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID)
    out: list[WindowInfo] = []
    for w in raw:
        b = w.get("kCGWindowBounds", {})
        out.append(WindowInfo(
            window_id=int(w.get("kCGWindowNumber", 0)),
            owner=str(w.get("kCGWindowOwnerName", "") or ""),
            title=str(w.get("kCGWindowName", "") or ""),
            pid=int(w.get("kCGWindowOwnerPID", 0)),
            bounds=(float(b.get("X", 0)), float(b.get("Y", 0)),
                    float(b.get("Width", 0)), float(b.get("Height", 0))),
        ))
    return out


def find_game_window(owner_substr: str, min_area: float = 200_000) -> WindowInfo:
    """Largest on-screen window whose owner (or title) contains ``owner_substr``
    (case-insensitive). ``min_area`` filters out tiny helper windows."""
    needle = owner_substr.lower()
    cands = [
        w for w in list_windows()
        if (needle in w.owner.lower() or needle in w.title.lower())
        and w.bounds[2] * w.bounds[3] >= min_area
    ]
    if not cands:
        raise LookupError(
            f"no window matching {owner_substr!r}; run `shenzhen-bot calibrate` "
            f"and confirm the game is open. Seen owners: "
            f"{sorted({w.owner for w in list_windows() if w.owner})}"
        )
    return max(cands, key=lambda w: w.bounds[2] * w.bounds[3])


def grab_window_image(window_id: int) -> np.ndarray:
    """BGR image (H, W, 3) of the window's content at physical resolution."""
    import Quartz
    # Default flags capture at physical (Retina) resolution; IgnoreFraming drops
    # the window shadow so image (0,0) == window content top-left.
    img = Quartz.CGWindowListCreateImage(
        Quartz.CGRectNull,
        Quartz.kCGWindowListOptionIncludingWindow,
        window_id,
        Quartz.kCGWindowImageBoundsIgnoreFraming,
    )
    if img is None:
        raise RuntimeError(
            "CGWindowListCreateImage returned None -- is Screen Recording "
            "permission granted to this terminal? (System Settings > Privacy & "
            "Security > Screen Recording, then relaunch the terminal.)"
        )
    w = Quartz.CGImageGetWidth(img)
    h = Quartz.CGImageGetHeight(img)
    bpr = Quartz.CGImageGetBytesPerRow(img)
    provider = Quartz.CGImageGetDataProvider(img)
    data = Quartz.CGDataProviderCopyData(provider)
    buf = np.frombuffer(data, dtype=np.uint8)
    arr = buf.reshape((h, bpr // 4, 4))[:, :w, :]   # BGRA (alpha-first, little-endian)
    return np.ascontiguousarray(arr[:, :, :3])      # -> BGR


def grab_window_lowres(window_id: int) -> np.ndarray:
    """1x (nominal-resolution) BGR image of the window -- a quarter the pixels of
    :func:`grab_window_image`, for fast change/stability polling (not recognition)."""
    import Quartz
    img = Quartz.CGWindowListCreateImage(
        Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, window_id,
        Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution,
    )
    if img is None:
        raise RuntimeError("CGWindowListCreateImage returned None (Screen Recording permission?)")
    w = Quartz.CGImageGetWidth(img)
    h = Quartz.CGImageGetHeight(img)
    bpr = Quartz.CGImageGetBytesPerRow(img)
    data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img))
    arr = np.frombuffer(data, dtype=np.uint8).reshape((h, bpr // 4, 4))[:, :w, :3]
    return arr


def grab_region(region: dict) -> np.ndarray:
    """mss fast path. ``region`` is physical-pixel ``{left, top, width, height}``.
    Returns BGR. (Grabs whatever is on screen at that region -- not occlusion
    immune; prefer :func:`grab_window_image` for reads.)"""
    import mss
    with mss.mss() as sct:
        shot = sct.grab(region)
    arr = np.asarray(shot)               # BGRA
    return np.ascontiguousarray(arr[:, :, :3])
