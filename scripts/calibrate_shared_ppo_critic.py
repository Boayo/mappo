from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Optional override. When None, right-click mode matches the validation CSV's
# checkpoint SHA-256 to the corresponding formal shared-PPO manifest.
SCRIPT_MANIFEST: str | None = None
SCRIPT_VALIDATION_CSV = str(
    _REPO_ROOT
    / "artifacts"
    / "shared_ppo_v1"
    / "calibration"
    / "behavior_route_only_validation_formal_executor_v8.csv"
)
SCRIPT_OUTPUT = str(
    _REPO_ROOT
    / "artifacts"
    / "shared_ppo_v1"
    / "calibration"
    / "shared_ppo_manifest_formal_executor_v8_calibrated.json"
)

from research.offline_critic_pretrain.calibrate_shared_ppo_critic import main


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validation_checkpoint_sha256(validation_csv: Path) -> str:
    if not validation_csv.is_file():
        raise FileNotFoundError(
            "Behavior validation CSV does not exist: {0}. Run "
            "scripts/collect_shared_ppo_behavior_validation.py first.".format(validation_csv)
        )
    observed: set[str] = set()
    with validation_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = str(row.get("checkpoint_sha256", "")).strip()
            if value:
                observed.add(value)
            if len(observed) > 1:
                break
    if len(observed) != 1:
        raise ValueError(
            "Validation CSV must contain exactly one non-empty checkpoint_sha256; "
            "observed {0}".format(sorted(observed))
        )
    return next(iter(observed))


def _resolve_manifest(validation_csv: Path) -> Path:
    if SCRIPT_MANIFEST:
        explicit = Path(SCRIPT_MANIFEST).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError("Configured shared-PPO manifest does not exist: {0}".format(explicit))
        return explicit

    expected_checkpoint_hash = _validation_checkpoint_sha256(validation_csv)
    artifacts_root = _REPO_ROOT / "artifacts" / "shared_ppo_v1"
    matching: list[Path] = []
    rejected: list[str] = []
    for candidate in artifacts_root.glob("shared_ppo_formal*/shared_ppo_manifest.json"):
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            weights_value = payload.get("critic_weights") or payload.get("weights")
            if not weights_value:
                rejected.append("{0} (critic weights missing)".format(candidate))
                continue
            weights_path = Path(str(weights_value)).expanduser()
            if not weights_path.is_absolute():
                weights_path = candidate.parent / weights_path
            if not weights_path.is_file():
                rejected.append("{0} (weights file missing: {1})".format(candidate, weights_path))
                continue
            actual_hash = _sha256_file(weights_path)
            if actual_hash == expected_checkpoint_hash:
                matching.append(candidate.resolve())
            else:
                rejected.append("{0} (checkpoint SHA-256 mismatch)".format(candidate))
        except (OSError, ValueError, TypeError) as exc:
            rejected.append("{0} ({1})".format(candidate, exc))

    if not matching:
        detail = "\n  - ".join(rejected) if rejected else "no formal training manifests found"
        raise FileNotFoundError(
            "Could not find a formal shared-PPO manifest whose critic checkpoint matches "
            "the validation CSV SHA-256 {0}. Set SCRIPT_MANIFEST only if the matching "
            "training run is stored elsewhere. Checked:\n  - {1}".format(
                expected_checkpoint_hash, detail
            )
        )
    selected = max(matching, key=lambda path: path.stat().st_mtime)
    print("Auto-selected checkpoint-matched shared-PPO manifest: {0}".format(selected))
    return selected


if __name__ == "__main__":
    if len(sys.argv) == 1:
        validation_csv = Path(SCRIPT_VALIDATION_CSV).expanduser().resolve()
        manifest = _resolve_manifest(validation_csv)
        sys.argv.extend(
            [
                "--manifest", str(manifest),
                "--validation-csv", str(validation_csv),
                "--output", SCRIPT_OUTPUT,
            ]
        )
    main()
