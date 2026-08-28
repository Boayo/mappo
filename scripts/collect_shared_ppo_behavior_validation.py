from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Right-click validation target.  Keep the two variants isolated so a
# no-dynamics ablation can never resume from or overwrite the conditioned CSV.
SCRIPT_VARIANT = "no_dynamics"  # "conditioned" or "no_dynamics"

# Optional override.  When None, right-click mode selects the configured
# variant below, then falls back to the newest complete matching formal run.
SCRIPT_CRITIC_MANIFEST: str | None = None
SCRIPT_NO_DYNAMICS_CRITIC_MANIFEST = (
    _REPO_ROOT
    / "artifacts"
    / "shared_ppo_v1"
    / "shared_ppo_no_dynamics_formal_v2_seed1_20260727_220526"
    / "shared_ppo_manifest.json"
)
SCRIPT_CONDITIONED_OUTPUT = (
    _REPO_ROOT
    / "artifacts"
    / "shared_ppo_v1"
    / "calibration"
    / "behavior_route_only_validation_formal_executor_v8.csv"
)
SCRIPT_NO_DYNAMICS_OUTPUT = (
    _REPO_ROOT
    / "artifacts"
    / "shared_ppo_v1"
    / "calibration"
    / "behavior_route_only_validation_no_dynamics_formal_executor_v8.csv"
)

from research.offline_critic_pretrain.behavior_route_only_validation import main
from scripts.carla_autostart import launch_or_reuse_carla
from research.offline_critic_pretrain.build_town03_route_bank import connect_town03_world

SCRIPT_AUTO_LAUNCH_CARLA = True
SCRIPT_CARLA_SERVER_PATH: str | None = None
SCRIPT_HOST = "127.0.0.1"
SCRIPT_PREFERRED_PORT = 0
SCRIPT_READY_TIMEOUT_SECONDS = 180.0
SCRIPT_MAP_READY_TIMEOUT_SECONDS = 240.0
SCRIPT_RENDER_OFFSCREEN = False


def _cli_value(argv: list[str], flag: str) -> str:
    if flag not in argv:
        raise ValueError("missing required generated argument {0}".format(flag))
    index = argv.index(flag)
    if index + 1 >= len(argv):
        raise ValueError("missing value after {0}".format(flag))
    return str(argv[index + 1])


def _resolve_critic_manifest() -> Path:
    """Resolve an explicit manifest or the selected formal PPO variant."""
    variant = str(SCRIPT_VARIANT).strip().lower()
    if variant not in {"conditioned", "no_dynamics"}:
        raise ValueError(
            "SCRIPT_VARIANT must be 'conditioned' or 'no_dynamics'"
        )

    def validate_variant(path: Path) -> Path:
        payload = json.loads(path.read_text(encoding="utf-8"))
        conditioned = bool(payload.get("dynamics_conditioned", True))
        expected = variant == "conditioned"
        if conditioned != expected:
            raise ValueError(
                "Configured shared-PPO manifest dynamics_conditioned={0}, "
                "but SCRIPT_VARIANT={1!r}".format(conditioned, variant)
            )
        return path.resolve()

    if SCRIPT_CRITIC_MANIFEST:
        explicit = Path(SCRIPT_CRITIC_MANIFEST).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError("Configured shared-PPO manifest does not exist: {0}".format(explicit))
        return validate_variant(explicit)

    if variant == "no_dynamics":
        configured = Path(
            SCRIPT_NO_DYNAMICS_CRITIC_MANIFEST
        ).expanduser().resolve()
        if configured.is_file():
            selected = validate_variant(configured)
            print(
                "Selected configured no-dynamics shared-PPO manifest: "
                "{0}".format(selected)
            )
            return selected

    artifacts_root = _REPO_ROOT / "artifacts" / "shared_ppo_v1"
    valid_candidates: list[Path] = []
    rejected: list[str] = []
    pattern = (
        "shared_ppo_formal*/shared_ppo_manifest.json"
        if variant == "conditioned"
        else "shared_ppo_no_dynamics_formal*/shared_ppo_manifest.json"
    )
    for candidate in artifacts_root.glob(pattern):
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            conditioned = bool(payload.get("dynamics_conditioned", True))
            if conditioned != (variant == "conditioned"):
                rejected.append(
                    "{0} (dynamics variant mismatch)".format(candidate)
                )
                continue
            calibration = payload.get("calibration", {})
            if bool(
                calibration.get("calibrated_with_formal_executor", False)
                or calibration.get("calibrated_with_behavior_agent", False)
            ):
                rejected.append("{0} (already calibrated)".format(candidate))
                continue
            weights_value = payload.get("critic_weights") or payload.get("weights")
            if not weights_value:
                rejected.append("{0} (critic weights missing from manifest)".format(candidate))
                continue
            weights_path = Path(str(weights_value)).expanduser()
            if not weights_path.is_absolute():
                weights_path = candidate.parent / weights_path
            if not weights_path.is_file():
                rejected.append("{0} (weights file not found: {1})".format(candidate, weights_path))
                continue
            valid_candidates.append(candidate.resolve())
        except (OSError, ValueError, TypeError) as exc:
            rejected.append("{0} ({1})".format(candidate, exc))

    if not valid_candidates:
        detail = "\n  - ".join(rejected) if rejected else "no matching run directories"
        raise FileNotFoundError(
            "Could not auto-detect a complete uncalibrated shared-PPO manifest under {0}. "
            "Set SCRIPT_CRITIC_MANIFEST explicitly. Checked:\n  - {1}".format(
                artifacts_root, detail
            )
        )
    selected = max(valid_candidates, key=lambda path: path.stat().st_mtime)
    print(
        "Auto-selected latest {0} shared-PPO manifest: {1}".format(
            variant, selected
        )
    )
    return selected


if __name__ == "__main__":
    original_argv = list(sys.argv)
    managed_server = None
    try:
        if len(original_argv) == 1:
            critic_manifest = _resolve_critic_manifest()
            variant = str(SCRIPT_VARIANT).strip().lower()
            output = (
                Path(SCRIPT_CONDITIONED_OUTPUT)
                if variant == "conditioned"
                else Path(SCRIPT_NO_DYNAMICS_OUTPUT)
            )
            sys.argv.extend(
                [
                    "--critic-manifest",
                    str(critic_manifest),
                    "--output",
                    str(output),
                    "--no-rendering",
                ]
            )
            print(
                "Right-click Behavior validation variant={0}, output={1}, "
                "no-dynamics input indices 84:90 are zeroed before forward".format(
                    variant, output
                )
            )
            if SCRIPT_AUTO_LAUNCH_CARLA:
                managed_server, resolved_argv = launch_or_reuse_carla(
                    sys.argv,
                    repo_root=_REPO_ROOT,
                    log_dir=_REPO_ROOT / "artifacts" / "shared_ppo_v1" / "logs",
                    explicit_server_path=SCRIPT_CARLA_SERVER_PATH,
                    host=SCRIPT_HOST,
                    preferred_port=SCRIPT_PREFERRED_PORT,
                    reuse_preferred_server=False,
                    ready_timeout_s=SCRIPT_READY_TIMEOUT_SECONDS,
                    render_offscreen=SCRIPT_RENDER_OFFSCREEN,
                    quality_level=None,
                    startup_map=None,
                )
                sys.argv[:] = resolved_argv
                import carla

                # Match the shared-PPO training entry point: RPC readiness is
                # not enough on slower hosts.  Reconnect until Town03 plus its
                # spawn points and topology are fully queryable before the
                # collector creates its own CARLA client.
                connect_town03_world(
                    carla,
                    host=_cli_value(resolved_argv, "--host"),
                    port=int(_cli_value(resolved_argv, "--port")),
                    rpc_timeout_s=60.0,
                    map_ready_timeout_s=SCRIPT_MAP_READY_TIMEOUT_SECONDS,
                )
        main()
    finally:
        if managed_server is not None:
            managed_server.close()
