"""Safe abort: move the mouse to the very top-left corner to stop the bot
(checked between deals/moves), or just press Ctrl-C."""
from __future__ import annotations


class AbortRequested(Exception):
    pass


def mouse_in_corner(threshold: float = 6.0) -> bool:
    try:
        import Quartz
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return loc.x <= threshold and loc.y <= threshold
    except Exception:
        return False


def check() -> None:
    if mouse_in_corner():
        raise AbortRequested("mouse moved to top-left corner")
