from __future__ import annotations

import json

import pytest

import scripts.collect_shared_ppo_behavior_validation as entry


def _manifest(path, *, dynamics_conditioned):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "dynamics_conditioned": dynamics_conditioned,
                "critic_weights": "shared_ppo_step_2000000.pt",
                "calibration": {
                    "calibrated_with_formal_executor": False,
                    "calibrated_with_behavior_agent": False,
                },
            }
        ),
        encoding="utf-8",
    )
    (path.parent / "shared_ppo_step_2000000.pt").write_bytes(b"weights")
    return path


def test_resolves_configured_no_dynamics_manifest(monkeypatch, tmp_path):
    manifest = _manifest(
        tmp_path / "no_dynamics" / "shared_ppo_manifest.json",
        dynamics_conditioned=False,
    )
    monkeypatch.setattr(entry, "SCRIPT_VARIANT", "no_dynamics")
    monkeypatch.setattr(entry, "SCRIPT_CRITIC_MANIFEST", None)
    monkeypatch.setattr(
        entry, "SCRIPT_NO_DYNAMICS_CRITIC_MANIFEST", manifest
    )

    assert entry._resolve_critic_manifest() == manifest.resolve()


def test_rejects_manifest_from_wrong_variant(monkeypatch, tmp_path):
    manifest = _manifest(
        tmp_path / "conditioned" / "shared_ppo_manifest.json",
        dynamics_conditioned=True,
    )
    monkeypatch.setattr(entry, "SCRIPT_VARIANT", "no_dynamics")
    monkeypatch.setattr(entry, "SCRIPT_CRITIC_MANIFEST", str(manifest))

    with pytest.raises(ValueError, match="dynamics_conditioned=True"):
        entry._resolve_critic_manifest()
