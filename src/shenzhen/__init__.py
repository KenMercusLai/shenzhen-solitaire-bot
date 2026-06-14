"""Auto-win bot for the SHENZHEN I/O solitaire minigame.

Layered, IO-agnostic:
  cards -> state -> moves -> solver        (pure logic, no macOS dependency)
  geometry -> capture -> recognize          (screen read)
  io_mouse -> actions                        (screen write)
  executor -> orchestrator                   (control loop)
  calibrate                                  (one-time setup tooling)
"""

__version__ = "0.1.0"
