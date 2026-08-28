"""Right-click calibration for metric-augmented no-dynamics v8 validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from research.offline_critic_pretrain.calibrate_shared_ppo_critic import (
    main as calibration_main,
)


SCRIPT_MANIFEST = (
    _REPO_ROOT
    / "artifacts/shared_ppo_v1"
    / "shared_ppo_no_dynamics_formal_v2_seed1_20260727_220526"
    / "shared_ppo_manifest.json"
)
SCRIPT_VALIDATION_CSV = (
    _REPO_ROOT
    / "artifacts/shared_ppo_v1/calibration"
    / "behavior_route_only_validation_no_dynamics_formal_executor_v8.csv"
)
SCRIPT_OUTPUT = (
    _REPO_ROOT
    / "artifacts/shared_ppo_v1/calibration"
    / "shared_ppo_no_dynamics_manifest_formal_executor_v8_calibrated.json"
)


def _weights_path(manifest_path: Path, payload: dict) -> Path:
    value = payload.get("critic_weights") or payload.get("weights")
    if not value:
        raise ValueError("no-dynamics manifest does not declare Critic weights")
    weights = Path(str(value)).expanduser()
    if not weights.is_absolute():
        weights = manifest_path.parent / weights
    return weights.resolve()


def _valid_manifest(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        weights = _weights_path(path, payload)
        return (
            not bool(payload.get("dynamics_conditioned", True))
            and weights.is_file()
            and "2000000" in weights.name
        )
    except (OSError, TypeError, ValueError):
        return False


def _resolve_manifest(configured: Path) -> Path:
    configured = configured.expanduser().resolve()
    if _valid_manifest(configured):
        return configured
    root = _REPO_ROOT / "artifacts/shared_ppo_v1"
    candidates = [
        value.resolve()
        for value in root.glob(
            "shared_ppo_no_dynamics_formal*/shared_ppo_manifest.json"
        )
        if _valid_manifest(value)
    ]
    if not candidates:
        raise FileNotFoundError(
            "Could not find a completed 2M no-dynamics shared-PPO manifest; "
            "configured path: {0}".format(configured)
        )
    return max(candidates, key=lambda value: value.stat().st_mtime)


def _argument_value(argv: List[str], name: str) -> Optional[str]:
    if name not in argv:
        return None
    index = argv.index(name)
    if index + 1 >= len(argv):
        raise ValueError("missing value after {0}".format(name))
    return str(argv[index + 1])


def _patch_provenance(output: Path) -> None:
    payload = json.loads(output.read_text(encoding="utf-8"))
    if bool(payload.get("dynamics_conditioned", True)):
        raise ValueError("calibrated output is not a no-dynamics model")
    calibration = payload.setdefault("calibration", {})
    calibration["validation_protocol_version"] = (
        "formal_executor_v8+no_dynamics_zeroed_features_v7+waypoint_hit_metrics_v1"
    )
    calibration["no_dynamics_input_ablation"] = {
        "normalized_feature_indices": [84, 85, 86, 87, 88, 89],
        "operation": "set_to_zero_before_raw_value_forward",
        "critic_input_sha256_semantics": "actual_zeroed_model_input",
    }
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(output)
    report = output.with_name(output.stem + "_report.json")
    if report.is_file():
        report_payload = json.loads(report.read_text(encoding="utf-8"))
        report_payload["validation_protocol_version"] = calibration[
            "validation_protocol_version"
        ]
        report_payload["no_dynamics_input_ablation"] = calibration[
            "no_dynamics_input_ablation"
        ]
        report.write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        manifest = _resolve_manifest(Path(SCRIPT_MANIFEST))
        validation = Path(SCRIPT_VALIDATION_CSV).expanduser().resolve()
        if not validation.is_file():
            raise FileNotFoundError(
                "Metric-augmented no-dynamics validation CSV does not exist: {0}. "
                "Run scripts/collect_shared_ppo_behavior_validation.py first."
                .format(validation)
            )
        sys.argv.extend(
            [
                "--manifest",
                str(manifest),
                "--validation-csv",
                str(validation),
                "--output",
                str(Path(SCRIPT_OUTPUT)),
            ]
        )
    output_value = _argument_value(list(sys.argv), "--output")
    if output_value is None:
        raise ValueError("calibration requires --output")
    calibration_main()
    output = Path(output_value).expanduser().resolve()
    _patch_provenance(output)
    print(
        json.dumps(
            {
                "corrected_no_dynamics_calibration": str(output),
                "validation_protocol_version": (
                    "formal_executor_v8+no_dynamics_zeroed_features_v7+waypoint_hit_metrics_v1"
                ),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
