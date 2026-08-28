from __future__ import annotations

import sys

import pytest

import scripts.train_shared_waypoint_ppo as entry


def test_explicit_cli_is_preserved():
    argv = ["train_shared_waypoint_ppo.py", "--help"]
    resolved, output = entry.build_right_click_argv(argv)
    assert resolved == argv
    assert output is None


def test_right_click_pilot_arguments(monkeypatch, tmp_path):
    route = tmp_path / "route.json"
    dynamics = tmp_path / "dynamics.json"
    split = tmp_path / "split.json"
    for path in (route, dynamics, split):
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(entry, "SCRIPT_SCENARIO_BANK", route)
    monkeypatch.setattr(entry, "SCRIPT_DYNAMICS_MANIFEST", dynamics)
    monkeypatch.setattr(entry, "SCRIPT_SPLIT_MANIFEST", split)
    monkeypatch.setattr(entry, "SCRIPT_PILOT_OUTPUT_DIR", tmp_path / "pilot")
    monkeypatch.setattr(entry, "SCRIPT_MODE", "pilot")
    monkeypatch.setattr(entry, "SCRIPT_VARIANT", "conditioned")
    monkeypatch.setattr(entry, "_run_timestamp", lambda: "20260720_183045")
    resolved, output = entry.build_right_click_argv(["train.py"])
    assert "--pilot" in resolved
    assert "--no-dynamics-conditioning" not in resolved
    assert "--device" in resolved and resolved[resolved.index("--device") + 1] == "cuda"
    assert "--carla-no-rendering" in resolved
    assert output == tmp_path / "pilot_20260720_183045"


def test_right_click_formal_no_dynamics_arguments(monkeypatch, tmp_path):
    route = tmp_path / "route.json"
    dynamics = tmp_path / "dynamics.json"
    split = tmp_path / "split.json"
    for path in (route, dynamics, split):
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(entry, "SCRIPT_SCENARIO_BANK", route)
    monkeypatch.setattr(entry, "SCRIPT_DYNAMICS_MANIFEST", dynamics)
    monkeypatch.setattr(entry, "SCRIPT_SPLIT_MANIFEST", split)
    monkeypatch.setattr(
        entry,
        "SCRIPT_NO_DYNAMICS_FORMAL_OUTPUT_DIR",
        tmp_path / "formal_no_dynamics",
    )
    monkeypatch.setattr(entry, "SCRIPT_MODE", "formal")
    monkeypatch.setattr(entry, "SCRIPT_VARIANT", "no_dynamics")
    monkeypatch.setattr(entry, "_run_timestamp", lambda: "20260727_120000")

    resolved, output = entry.build_right_click_argv(["train.py"])

    assert "--pilot" not in resolved
    assert "--no-dynamics-conditioning" in resolved
    assert resolved[resolved.index("--seed") + 1] == "1"
    assert resolved[resolved.index("--device") + 1] == "cuda"
    assert output == tmp_path / "formal_no_dynamics_20260727_120000"
