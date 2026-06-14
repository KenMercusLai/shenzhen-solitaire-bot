"""Synthetic mouse via Quartz CGEvents (macOS). All coordinates are LOGICAL
points (the space pyautogui / Quartz mouse events use).

Drags MUST be multi-segment with small sleeps: a single fast drag is the #1
reason a MonoGame card snaps back. Requires the **Accessibility** permission
(events are silently dropped without it). Raise the game window before acting.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

__all__ = ["Mouse", "raise_app", "move_to", "DragTuning"]


@dataclass(frozen=True, slots=True)
class DragTuning:
    segments: int = 9
    down_ms: int = 24       # hold after grab so the game registers the pick-up
    seg_ms: int = 6
    hold_ms: int = 38       # hold at the destination before releasing (registers the drop)
    up_ms: int = 26


def _post(event_type, x: float, y: float) -> None:
    import Quartz
    ev = Quartz.CGEventCreateMouseEvent(None, event_type, (float(x), float(y)), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def move_to(x: float, y: float) -> None:
    import Quartz
    _post(Quartz.kCGEventMouseMoved, x, y)


def raise_app(pid: int) -> None:
    """Bring the app with ``pid`` to the front so synthetic clicks reach it."""
    try:
        from AppKit import NSRunningApplication, NSApplicationActivateIgnoringOtherApps
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is not None:
            app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
    except Exception:
        pass


class Mouse:
    def __init__(self, tuning: DragTuning | None = None):
        self.t = tuning or DragTuning()

    def click(self, xy: tuple[float, float]) -> None:
        import Quartz
        x, y = xy
        _post(Quartz.kCGEventMouseMoved, x, y)
        time.sleep(0.02)
        _post(Quartz.kCGEventLeftMouseDown, x, y)
        time.sleep(self.t.down_ms / 1000.0)
        _post(Quartz.kCGEventLeftMouseUp, x, y)
        time.sleep(self.t.up_ms / 1000.0)

    def drag(self, src: tuple[float, float], dst: tuple[float, float]) -> None:
        import Quartz
        sx, sy = src
        dx, dy = dst
        n = max(2, self.t.segments)
        _post(Quartz.kCGEventMouseMoved, sx, sy)
        time.sleep(0.02)
        _post(Quartz.kCGEventLeftMouseDown, sx, sy)
        time.sleep(self.t.down_ms / 1000.0)
        for i in range(1, n + 1):
            # ease-in-out keeps the path smooth so the game tracks the grab
            f = i / n
            f = 3 * f * f - 2 * f * f * f
            x = sx + (dx - sx) * f
            y = sy + (dy - sy) * f
            _post(Quartz.kCGEventLeftMouseDragged, x, y)
            time.sleep(self.t.seg_ms / 1000.0)
        _post(Quartz.kCGEventLeftMouseDragged, dx, dy)   # settle exactly on the target
        time.sleep(self.t.hold_ms / 1000.0)
        _post(Quartz.kCGEventLeftMouseUp, dx, dy)
        time.sleep(self.t.up_ms / 1000.0)
