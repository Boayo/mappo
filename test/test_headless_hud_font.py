"""HUD construction must work without system monospace fonts or CARLA."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("fonts,expected", [
    ([], None),
    (["arial"], None),
    (["dejavusansmono"], "dejavusansmono"),
    (["dejavusansmono", "ubuntumono"], "ubuntumono"),
])
def test_hud_font_selection(monkeypatch, fonts, expected):
    matches = []
    def match_font(name):
        matches.append(name)
        return "/fonts/" + name + ".ttf"
    pygame = SimpleNamespace(
        font=SimpleNamespace(get_fonts=lambda: fonts, match_font=match_font,
                             Font=lambda path, size: (path, size)),
        time=SimpleNamespace(Clock=lambda: object()),
    )
    monkeypatch.setitem(sys.modules, "pygame", pygame)
    path = Path(__file__).resolve().parents[1] / "src/cleanrl_mappo/runtime/core/sensors/hud.py"
    hud = runpy.run_path(str(path))["HUD"](800, 600)
    assert matches == ([expected] if expected else [])
    assert hud._font_mono == (("/fonts/" + expected + ".ttf") if expected else None, 14)
