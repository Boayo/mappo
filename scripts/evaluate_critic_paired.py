from __future__ import annotations

"""Paired Full versus no-trajectory-value-Critic CARLA evaluation.

The script reuses the formal route-aware evaluator without modifying it.  Both
conditions load the same MAPPO checkpoint and use the same episode-specific
random seeds and start jitter.  The no-Critic condition removes only the
normalized shared-PPO value from candidate selection; every other Router term,
mask, temperature, model, generator, and executor remains unchanged.

Run this file directly after checking the constants below.  Start with five
paired cases.  After inspecting the pairing report, raise PAIRED_EPISODES to
100 for the diagnostic run and to 500 only for paper-level reporting.
"""

import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT), str(_THIS_FILE.parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import evaluate_mappo_routeaware as formal_launcher
from cleanrl_mappo.cli import evaluate_routeaware as evaluation_cli


# ---------------------------------------------------------------------------
# Right-click / Run File settings
# ---------------------------------------------------------------------------

MANUAL_CHECKPOINT = (
    "/home/simplexity/zxr/mappo/mappo/logs/cleanrl_mappo/"
    "intersection2npc_20260814_203825/checkpoints/mappo_step_655360.pt"
)

PAIRED_EPISODES = 5
PAIRED_DEVICE = "cuda"
PAIRED_SOURCE_PROFILE = "os_rs_comparison"
PAIRED_BASE_SEED = 20260921
PAIRED_BOOTSTRAP_RESAMPLES = 5000
PAIRED_MAX_AUTO_RESTARTS = 5
CR_NONINFERIORITY_MARGIN = 0.03
START_POSITION_TOLERANCE_M = 1e-3
START_YAW_TOLERANCE_DEG = 1e-3
PAIRED_EXTRA_ARGS: List[str] = []

_CONDITION_FULL = "full"
_CONDITION_NO_CRITIC = "no_critic"
_INTERNAL_CONDITION_FLAG = "--paired-condition"


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(str(temporary), str(path))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _option_value(command: Sequence[str], flag: str) -> str:
    command_list = list(command)
    try:
        index = command_list.index(flag)
    except ValueError:
        return ""
    if index + 1 >= len(command_list):
        return ""
    return str(command_list[index + 1])


def _condition_output_root() -> Path:
    checkpoint = Path(MANUAL_CHECKPOINT).expanduser()
    return (
        checkpoint.parent.parent
        / "evaluation"
        / "intersection2npc"
        / "critic_paired"
        / _timestamp()
    )


def _build_condition_argv(condition: str, output_dir: Path) -> List[str]:
    if condition not in {_CONDITION_FULL, _CONDITION_NO_CRITIC}:
        raise ValueError("Unknown paired condition: {!r}".format(condition))
    if PAIRED_SOURCE_PROFILE not in formal_launcher.EVAL_SCRIPT_PROFILES:
        raise ValueError(
            "Unknown PAIRED_SOURCE_PROFILE={!r}; available profiles: {}".format(
                PAIRED_SOURCE_PROFILE,
                ", ".join(sorted(formal_launcher.EVAL_SCRIPT_PROFILES)),
            )
        )

    profile_key = "critic_paired_{}".format(condition)
    profile = dict(formal_launcher.EVAL_SCRIPT_PROFILES[PAIRED_SOURCE_PROFILE])
    profile.update(
        {
            "episodes": int(PAIRED_EPISODES),
            "device": str(PAIRED_DEVICE),
            "output_dir": str(output_dir),
            "force_eval_center_candidate": False,
        }
    )
    formal_launcher.EVAL_SCRIPT_PROFILES[profile_key] = profile
    formal_launcher.SCRIPT_CHECKPOINT_PATH = str(MANUAL_CHECKPOINT)
    formal_launcher.SCRIPT_SCENE_KEY = "intersection2npc"
    formal_launcher.SCRIPT_EVAL_PROFILE_KEY = profile_key
    formal_launcher.SCRIPT_EVALUATION_POLICY = "mappo"
    formal_launcher.SCRIPT_DIAGNOSTIC_CONDITION_KEY = None
    formal_launcher.SCRIPT_EVAL_OVERRIDES = {}
    formal_launcher.SCRIPT_EXTRA_ARGS = list(PAIRED_EXTRA_ARGS)
    return formal_launcher.build_script_argv([str(_THIS_FILE)])


def _episode_seed(episode: int) -> int:
    # Keep seeds within the range accepted by NumPy and Torch while separating
    # adjacent cases by a large odd stride.
    return int((int(PAIRED_BASE_SEED) + int(episode) * 1000003) % (2**31 - 1))


def _seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _gather(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return torch.gather(values, -1, indices.unsqueeze(-1)).squeeze(-1)


def _no_critic_selection(
    result: Any,
    behavior_scores: torch.Tensor,
    *,
    sample: bool,
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    safe_mask = result.safe_mask.to(dtype=torch.bool)
    all_blocked = result.all_blocked.to(dtype=torch.bool)
    center_fallback = result.center_fallback.to(dtype=torch.bool)
    fallback_mask = all_blocked | center_fallback
    num_candidates = int(behavior_scores.shape[-1])
    mask_fill = torch.full_like(behavior_scores, -1e9)

    best_raw = behavior_scores.argmax(dim=-1)
    center_candidate = result.center_deviation.argmin(dim=-1)
    fallback_candidate = torch.where(
        center_fallback, center_candidate, best_raw
    )
    safe_scores = torch.where(safe_mask, behavior_scores, mask_fill)
    best_safe = safe_scores.argmax(dim=-1)
    best_candidate = torch.where(
        fallback_mask, fallback_candidate, best_safe
    )

    safe_logits = torch.where(
        safe_mask,
        behavior_scores / max(float(temperature), 1e-6),
        mask_fill,
    )
    safe_probabilities = torch.softmax(safe_logits, dim=-1)
    fallback_probabilities = F.one_hot(
        best_candidate, num_classes=num_candidates
    ).to(dtype=behavior_scores.dtype)
    probabilities = torch.where(
        fallback_mask.unsqueeze(-1),
        fallback_probabilities,
        safe_probabilities,
    )
    if sample:
        sampled = torch.distributions.Categorical(probs=probabilities).sample()
        selected = torch.where(fallback_mask, best_candidate, sampled)
    else:
        selected = best_candidate
    return best_candidate, selected, probabilities


def _replace_with_no_critic_selection(
    result: Any,
    router: Any,
    *,
    sample: bool,
    temperature: float,
) -> Any:
    if str(router.config.offline_critic_mode) != "shared_ppo":
        raise RuntimeError(
            "Paired critic evaluation requires offline_critic_mode='shared_ppo'; got {!r}".format(
                router.config.offline_critic_mode
            )
        )
    if bool(router.config.route_score_gate_enabled):
        raise RuntimeError(
            "Paired no-Critic evaluation requires route_score_gate_enabled=False "
            "so the candidate mask remains value-independent."
        )

    value_scores = result.normalized_shared_ppo_values.detach()
    full_scores = (
        result.augmented_route_scores.detach()
        - float(router.config.route_center_deviation_penalty_weight)
        * result.center_deviation.detach()
    )
    behavior_scores = full_scores - value_scores
    best_candidate, selected_candidate, probabilities = _no_critic_selection(
        result,
        behavior_scores,
        sample=bool(sample),
        temperature=float(temperature),
    )
    selected_probability = _gather(probabilities, selected_candidate).clamp_min(1e-8)
    clamped_probabilities = probabilities.clamp_min(1e-8)
    entropy = -(
        probabilities * clamped_probabilities.log()
    ).sum(dim=-1)
    return replace(
        result,
        best_candidate_idx=best_candidate,
        selected_candidate_idx=selected_candidate,
        selected_route_score=_gather(result.route_scores, selected_candidate),
        selected_risk_route_score=_gather(
            result.risk_route_scores, selected_candidate
        ),
        # In this condition the actual selection score is B_i.
        selected_augmented_route_score=_gather(
            behavior_scores, selected_candidate
        ),
        selected_goal_progress=_gather(
            result.goal_progress, selected_candidate
        ),
        selected_heading_alignment=_gather(
            result.heading_alignment, selected_candidate
        ),
        selection_probs=probabilities,
        selected_candidate_logprob=selected_probability.log(),
        selection_entropy=entropy,
        selected_candidate_prob=selected_probability,
    )


class _ConditionInstrumentation:
    def __init__(self, condition: str, output_dir: Path) -> None:
        self.condition = condition
        self.output_dir = output_dir.resolve()
        self.start_dir = self.output_dir / "paired_start_states"
        self.start_dir.mkdir(parents=True, exist_ok=True)
        self._next_episode: int | None = None
        self._current_episode: int | None = None
        self._original_reset = evaluation_cli.TJunctionAdapter.reset
        self._original_router_evaluate = (
            evaluation_cli.RouteAwareDynamicsRouter.evaluate
        )
        self._original_restore_torch_rng_state = (
            evaluation_cli._restore_torch_rng_state
        )

    def _load_completed_episode_count(self) -> int:
        path = self.output_dir / "eval_run_config.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        return int(payload.get("episodes_completed", 0) or 0)

    def _record_start_state(self, adapter: Any, episode: int, seed: int) -> None:
        raw_env = getattr(adapter, "env", None)
        actors = getattr(raw_env, "_actors", {}) if raw_env is not None else {}
        if not actors:
            raise RuntimeError(
                "Unable to record paired start state: environment actors are unavailable"
            )
        actor_payload: Dict[str, Any] = {}
        for actor_id, actor in sorted(actors.items()):
            transform = actor.get_transform()
            actor_payload[str(actor_id)] = {
                "blueprint": str(getattr(actor, "type_id", "")),
                "x": float(transform.location.x),
                "y": float(transform.location.y),
                "z": float(transform.location.z),
                "pitch": float(transform.rotation.pitch),
                "yaw": float(transform.rotation.yaw),
                "roll": float(transform.rotation.roll),
            }
        scenario_instance = getattr(raw_env, "_scenario_instance", {}) or {}
        world = getattr(raw_env, "world", None)
        world_map = world.get_map() if world is not None else None
        payload = {
            "case_id": int(episode),
            "condition": self.condition,
            "episode_seed": int(seed),
            "scenario_episode_index": int(
                scenario_instance.get("episode_index", episode)
            ),
            "map_name": str(getattr(world_map, "name", "")),
            "configured_start_pos": getattr(raw_env, "_start_pos", {}),
            "configured_end_pos": getattr(raw_env, "_end_pos", {}),
            "actors": actor_payload,
        }
        _write_json(
            self.start_dir / "case_{:06d}.json".format(int(episode)),
            payload,
        )

    def install(self) -> None:
        instrumentation = self
        original_reset = self._original_reset
        original_router_evaluate = self._original_router_evaluate
        original_restore_torch_rng_state = self._original_restore_torch_rng_state

        def paired_reset(adapter: Any, *args: Any, **kwargs: Any) -> Any:
            if instrumentation._next_episode is None:
                instrumentation._next_episode = (
                    instrumentation._load_completed_episode_count()
                )
            episode = int(instrumentation._next_episode)
            seed = _episode_seed(episode)
            _seed_all(seed)
            reset_result = original_reset(adapter, *args, **kwargs)
            # Environment initialization must not shift policy/Router sampling.
            _seed_all(seed)
            instrumentation._record_start_state(adapter, episode, seed)
            instrumentation._current_episode = episode
            instrumentation._next_episode += 1
            return reset_result

        def paired_restore_torch_rng_state(state: Dict[str, Any]) -> None:
            original_restore_torch_rng_state(state)
            if instrumentation._current_episode is not None:
                _seed_all(_episode_seed(instrumentation._current_episode))

        def paired_router_evaluate(
            router: Any, *args: Any, **kwargs: Any
        ) -> Any:
            if instrumentation.condition == _CONDITION_FULL:
                return original_router_evaluate(router, *args, **kwargs)

            cpu_rng_state = torch.get_rng_state()
            cuda_rng_states = (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            )
            result = original_router_evaluate(router, *args, **kwargs)
            # Discard the Full categorical draw and reuse the same random
            # position for the B-only distribution.  The condition therefore
            # consumes exactly one Router sample, just like Full.
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
            sample = kwargs.get("sample")
            if sample is None:
                sample = bool(router.config.router_resample)
            temperature = kwargs.get("temperature")
            if temperature is None:
                temperature = float(router.config.router_temperature)
            return _replace_with_no_critic_selection(
                result,
                router,
                sample=bool(sample),
                temperature=float(temperature),
            )

        evaluation_cli.TJunctionAdapter.reset = paired_reset
        evaluation_cli._restore_torch_rng_state = paired_restore_torch_rng_state
        evaluation_cli.RouteAwareDynamicsRouter.evaluate = paired_router_evaluate
        _write_json(
            self.output_dir / "paired_condition.json",
            {
                "condition": self.condition,
                "checkpoint": MANUAL_CHECKPOINT,
                "episodes": int(PAIRED_EPISODES),
                "base_seed": int(PAIRED_BASE_SEED),
                "score": (
                    "S_i=V_i+B_i"
                    if self.condition == _CONDITION_FULL
                    else "S_i=B_i (normalized shared-PPO value removed)"
                ),
                "common_random_numbers": True,
            },
        )

    def restore(self) -> None:
        evaluation_cli.TJunctionAdapter.reset = self._original_reset
        evaluation_cli.RouteAwareDynamicsRouter.evaluate = (
            self._original_router_evaluate
        )
        evaluation_cli._restore_torch_rng_state = (
            self._original_restore_torch_rng_state
        )


def _extract_internal_condition(argv: Sequence[str]) -> Tuple[str, List[str]]:
    resolved = list(argv)
    if _INTERNAL_CONDITION_FLAG not in resolved:
        raise ValueError(
            "Internal paired child process is missing {}".format(
                _INTERNAL_CONDITION_FLAG
            )
        )
    index = resolved.index(_INTERNAL_CONDITION_FLAG)
    if index + 1 >= len(resolved):
        raise ValueError("{} has no value".format(_INTERNAL_CONDITION_FLAG))
    condition = str(resolved[index + 1])
    del resolved[index : index + 2]
    return condition, resolved


def _run_condition_child(argv: Sequence[str]) -> None:
    condition, evaluator_argv = _extract_internal_condition(argv)
    if condition not in {_CONDITION_FULL, _CONDITION_NO_CRITIC}:
        raise ValueError("Unsupported paired condition: {!r}".format(condition))
    output_value = _option_value(evaluator_argv, "--output-dir")
    if not output_value:
        raise ValueError("Paired condition has no --output-dir")
    output_dir = Path(output_value).expanduser()
    if not output_dir.is_absolute():
        output_dir = (_REPO_ROOT / output_dir).resolve()

    instrumentation = _ConditionInstrumentation(condition, output_dir)
    instrumentation.install()
    try:
        sys.argv[:] = evaluator_argv
        evaluation_cli.main()
    finally:
        instrumentation.restore()


def _read_csv_by_episode(path: Path) -> Dict[int, Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: Dict[int, Dict[str, str]] = {}
    for row in rows:
        episode = int(float(row["episode"]))
        if episode in result:
            raise ValueError("Duplicate episode {} in {}".format(episode, path))
        result[episode] = row
    return result


def _read_start_states(condition_dir: Path) -> Dict[int, Dict[str, Any]]:
    result: Dict[int, Dict[str, Any]] = {}
    for path in sorted((condition_dir / "paired_start_states").glob("case_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        case_id = int(payload["case_id"])
        result[case_id] = payload
    return result


def _wrapped_yaw_difference_degrees(left: float, right: float) -> float:
    return abs((float(left) - float(right) + 180.0) % 360.0 - 180.0)


def _start_state_difference(
    full: Mapping[str, Any], no_critic: Mapping[str, Any]
) -> Tuple[bool, float, float, str]:
    if full.get("map_name") != no_critic.get("map_name"):
        return False, float("inf"), float("inf"), "map_mismatch"
    if full.get("configured_start_pos") != no_critic.get("configured_start_pos"):
        return False, float("inf"), float("inf"), "configured_start_mismatch"
    if full.get("configured_end_pos") != no_critic.get("configured_end_pos"):
        return False, float("inf"), float("inf"), "configured_end_mismatch"
    full_actors = full.get("actors", {})
    no_critic_actors = no_critic.get("actors", {})
    if set(full_actors) != set(no_critic_actors):
        return False, float("inf"), float("inf"), "actor_set_mismatch"
    max_position_difference = 0.0
    max_yaw_difference = 0.0
    for actor_id in sorted(full_actors):
        left = full_actors[actor_id]
        right = no_critic_actors[actor_id]
        if left.get("blueprint") != right.get("blueprint"):
            return False, float("inf"), float("inf"), "blueprint_mismatch:{}".format(actor_id)
        position_difference = math.sqrt(
            sum(
                (float(left[axis]) - float(right[axis])) ** 2
                for axis in ("x", "y", "z")
            )
        )
        yaw_difference = _wrapped_yaw_difference_degrees(
            float(left["yaw"]), float(right["yaw"])
        )
        max_position_difference = max(max_position_difference, position_difference)
        max_yaw_difference = max(max_yaw_difference, yaw_difference)
    valid = (
        int(full.get("episode_seed", -1))
        == int(no_critic.get("episode_seed", -2))
        and int(full.get("scenario_episode_index", -1))
        == int(no_critic.get("scenario_episode_index", -2))
        and max_position_difference <= float(START_POSITION_TOLERANCE_M)
        and max_yaw_difference <= float(START_YAW_TOLERANCE_DEG)
    )
    return (
        valid,
        max_position_difference,
        max_yaw_difference,
        "ok" if valid else "seed_scenario_or_transform_mismatch",
    )


def _as_float(row: Mapping[str, str], key: str) -> float:
    value = row.get(key, "")
    if value in (None, "", "NA", "nan"):
        return float("nan")
    return float(value)


def _npc_offlane_flag(row: Mapping[str, str]) -> float:
    return float(
        any(
            _as_float(row, key) > 0.0
            for key in ("car2_offlane_count", "car3_offlane_count")
        )
    )


def _quantile(values: Sequence[float], probability: float) -> float | None:
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not finite:
        return None
    if len(finite) == 1:
        return finite[0]
    position = (len(finite) - 1) * float(probability)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return finite[lower]
    weight = position - lower
    return finite[lower] * (1.0 - weight) + finite[upper] * weight


def _mean(values: Sequence[float]) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return None
    return sum(finite) / float(len(finite))


def _paired_metric_summary(
    full_values: Sequence[float],
    no_critic_values: Sequence[float],
    *,
    seed: int,
) -> Dict[str, Any]:
    pairs = [
        (float(full), float(no_critic))
        for full, no_critic in zip(full_values, no_critic_values)
        if math.isfinite(float(full)) and math.isfinite(float(no_critic))
    ]
    if not pairs:
        return {
            "n_pairs": 0,
            "full_mean": None,
            "no_critic_mean": None,
            "delta_full_minus_no_critic": None,
            "delta_ci95_low": None,
            "delta_ci95_high": None,
        }
    deltas = [full - no_critic for full, no_critic in pairs]
    rng = random.Random(int(seed))
    bootstrap: List[float] = []
    for _ in range(max(1, int(PAIRED_BOOTSTRAP_RESAMPLES))):
        sampled = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        bootstrap.append(sum(sampled) / float(len(sampled)))
    summary: Dict[str, Any] = {
        "n_pairs": len(pairs),
        "full_mean": _mean([full for full, _ in pairs]),
        "no_critic_mean": _mean([no_critic for _, no_critic in pairs]),
        "delta_full_minus_no_critic": _mean(deltas),
        "delta_ci95_low": _quantile(bootstrap, 0.025),
        "delta_ci95_high": _quantile(bootstrap, 0.975),
    }
    if all(value in {0.0, 1.0} for pair in pairs for value in pair):
        summary["both_positive"] = sum(
            full > 0.0 and no_critic > 0.0 for full, no_critic in pairs
        )
        summary["full_only_positive"] = sum(
            full > 0.0 and no_critic <= 0.0 for full, no_critic in pairs
        )
        summary["no_critic_only_positive"] = sum(
            full <= 0.0 and no_critic > 0.0 for full, no_critic in pairs
        )
        summary["both_negative"] = sum(
            full <= 0.0 and no_critic <= 0.0 for full, no_critic in pairs
        )
    return summary


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        _atomic_write_text(path, "")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def _protocol_signature(config: Mapping[str, Any]) -> Dict[str, Any]:
    keys = (
        "checkpoint",
        "episodes",
        "evaluation_policy",
        "evaluation_max_episode_steps",
        "mode",
        "eval_start_jitter",
        "terminate_on_collision_to_ego",
        "actual_vehicle_blueprints",
        "target_speed_executor",
        "vehicle_dynamics_manifest",
        "critic_dynamics_manifest",
    )
    return {key: config.get(key) for key in keys}


def analyze_pair(root: Path) -> Dict[str, Any]:
    full_dir = root / _CONDITION_FULL
    no_critic_dir = root / _CONDITION_NO_CRITIC
    full_config = json.loads(
        (full_dir / "eval_run_config.json").read_text(encoding="utf-8")
    )
    no_critic_config = json.loads(
        (no_critic_dir / "eval_run_config.json").read_text(encoding="utf-8")
    )
    protocol_match = _protocol_signature(full_config) == _protocol_signature(
        no_critic_config
    )
    if not protocol_match:
        raise RuntimeError(
            "Full and no-Critic evaluation protocols differ; refusing to pair results"
        )

    full_metrics = _read_csv_by_episode(full_dir / "paper_metrics.csv")
    no_critic_metrics = _read_csv_by_episode(no_critic_dir / "paper_metrics.csv")
    full_starts = _read_start_states(full_dir)
    no_critic_starts = _read_start_states(no_critic_dir)
    all_case_ids = sorted(set(full_metrics) | set(no_critic_metrics))
    pair_rows: List[Dict[str, Any]] = []
    valid_cases: List[int] = []

    metric_extractors = {
        "cr": lambda row: _as_float(row, "cr_flag"),
        "lde_m": lambda row: _as_float(row, "npc_lde_mean_m"),
        "ttfc_all_s": lambda row: _as_float(row, "ttfc_s"),
        "npc_npc_collision": lambda row: _as_float(
            row, "npc_internal_collision_flag"
        ),
        "npc_offlane": _npc_offlane_flag,
    }
    paired_values: Dict[str, Tuple[List[float], List[float]]] = {
        key: ([], []) for key in metric_extractors
    }
    full_on_hit: List[float] = []
    no_critic_on_hit: List[float] = []

    for case_id in all_case_ids:
        row: Dict[str, Any] = {
            "case_id": case_id,
            "episode_seed": _episode_seed(case_id),
            "full_completed": case_id in full_metrics,
            "no_critic_completed": case_id in no_critic_metrics,
        }
        if (
            case_id not in full_metrics
            or case_id not in no_critic_metrics
            or case_id not in full_starts
            or case_id not in no_critic_starts
        ):
            row.update(
                {
                    "pair_valid": False,
                    "pair_reason": "missing_metrics_or_start_state",
                }
            )
            pair_rows.append(row)
            continue
        start_valid, position_difference, yaw_difference, reason = (
            _start_state_difference(
                full_starts[case_id], no_critic_starts[case_id]
            )
        )
        row.update(
            {
                "pair_valid": bool(start_valid),
                "pair_reason": reason,
                "max_start_position_difference_m": position_difference,
                "max_start_yaw_difference_deg": yaw_difference,
            }
        )
        if not start_valid:
            pair_rows.append(row)
            continue

        valid_cases.append(case_id)
        full_row = full_metrics[case_id]
        no_critic_row = no_critic_metrics[case_id]
        for metric, extractor in metric_extractors.items():
            full_value = float(extractor(full_row))
            no_critic_value = float(extractor(no_critic_row))
            row["full_{}".format(metric)] = full_value
            row["no_critic_{}".format(metric)] = no_critic_value
            row["delta_{}_full_minus_no_critic".format(metric)] = (
                full_value - no_critic_value
            )
            paired_values[metric][0].append(full_value)
            paired_values[metric][1].append(no_critic_value)
        if row["full_cr"] > 0.0 and row["no_critic_cr"] > 0.0:
            full_on_hit.append(_as_float(full_row, "ttfc_on_hit_s"))
            no_critic_on_hit.append(
                _as_float(no_critic_row, "ttfc_on_hit_s")
            )
        pair_rows.append(row)

    _write_csv(root / "paired_episode_metrics.csv", pair_rows)
    _write_csv(
        root / "paired_case_manifest.csv",
        [
            {
                "case_id": row["case_id"],
                "episode_seed": row["episode_seed"],
                "pair_valid": row["pair_valid"],
                "pair_reason": row["pair_reason"],
                "max_start_position_difference_m": row.get(
                    "max_start_position_difference_m"
                ),
                "max_start_yaw_difference_deg": row.get(
                    "max_start_yaw_difference_deg"
                ),
            }
            for row in pair_rows
        ],
    )

    metrics_summary = {
        metric: _paired_metric_summary(
            values[0],
            values[1],
            seed=int(PAIRED_BASE_SEED) + index,
        )
        for index, (metric, values) in enumerate(paired_values.items())
    }
    metrics_summary["ttfc_on_hit_both_collided_s"] = _paired_metric_summary(
        full_on_hit,
        no_critic_on_hit,
        seed=int(PAIRED_BASE_SEED) + 100,
    )

    cr_summary = metrics_summary["cr"]
    execution_metrics = [
        metrics_summary["lde_m"],
        metrics_summary["npc_npc_collision"],
        metrics_summary["npc_offlane"],
    ]
    execution_improvement = any(
        metric.get("delta_ci95_high") is not None
        and float(metric["delta_ci95_high"]) < 0.0
        for metric in execution_metrics
    )
    cr_noninferior = (
        cr_summary.get("delta_ci95_low") is not None
        and float(cr_summary["delta_ci95_low"])
        >= -float(CR_NONINFERIORITY_MARGIN)
    )
    if len(valid_cases) < 100:
        verdict = "pilot_only"
    elif execution_improvement and cr_noninferior:
        verdict = "critic_execution_benefit_supported"
    elif execution_improvement:
        verdict = "execution_improves_but_cr_noninferiority_not_supported"
    else:
        verdict = "critic_execution_benefit_not_established"

    summary = {
        "status": "complete",
        "scope": (
            "Same-checkpoint paired inference diagnostic. This tests the "
            "deployed contribution of the trajectory-value Critic, not its "
            "training-time contribution."
        ),
        "checkpoint": MANUAL_CHECKPOINT,
        "protocol_match": protocol_match,
        "requested_pairs": int(PAIRED_EPISODES),
        "valid_pairs": len(valid_cases),
        "invalid_pairs": len(pair_rows) - len(valid_cases),
        "valid_case_ids": valid_cases,
        "common_random_numbers": {
            "base_seed": int(PAIRED_BASE_SEED),
            "episode_seed_formula": "(base_seed + case_id * 1000003) mod (2^31-1)",
            "router_draw_coupling": (
                "No-Critic restores the pre-Router Torch RNG state before "
                "sampling B-only probabilities"
            ),
        },
        "start_state_tolerances": {
            "position_m": float(START_POSITION_TOLERANCE_M),
            "yaw_deg": float(START_YAW_TOLERANCE_DEG),
        },
        "metrics": metrics_summary,
        "cr_noninferiority_margin": float(CR_NONINFERIORITY_MARGIN),
        "automatic_verdict": verdict,
        "interpretation": {
            "negative_delta_is_better": [
                "lde_m",
                "npc_npc_collision",
                "npc_offlane",
                "ttfc_all_s only when interpreted as faster collision",
            ],
            "positive_delta_is_better": ["cr"],
            "minimum_for_nonpilot_verdict": 100,
        },
    }
    _write_json(root / "paired_summary.json", summary)
    return summary


def _run_parent() -> None:
    paired_root = _condition_output_root()
    full_dir = paired_root / _CONDITION_FULL
    no_critic_dir = paired_root / _CONDITION_NO_CRITIC
    paired_root.mkdir(parents=True, exist_ok=True)
    _write_json(
        paired_root / "paired_protocol.json",
        {
            "checkpoint": MANUAL_CHECKPOINT,
            "episodes": int(PAIRED_EPISODES),
            "source_profile": PAIRED_SOURCE_PROFILE,
            "device": PAIRED_DEVICE,
            "base_seed": int(PAIRED_BASE_SEED),
            "conditions": {
                _CONDITION_FULL: "S_i=V_i+B_i",
                _CONDITION_NO_CRITIC: "S_i=B_i",
            },
        },
    )

    print("Paired critic evaluation root:", paired_root)
    for condition, condition_dir in (
        (_CONDITION_FULL, full_dir),
        (_CONDITION_NO_CRITIC, no_critic_dir),
    ):
        resolved_argv = _build_condition_argv(condition, condition_dir)
        command = (
            [
                sys.executable,
                str(_THIS_FILE),
                _INTERNAL_CONDITION_FLAG,
                condition,
            ]
            + resolved_argv[1:]
        )
        print("Starting paired condition:", condition)
        formal_launcher._run_supervised(
            command,
            max(0, int(PAIRED_MAX_AUTO_RESTARTS)),
        )

    summary = analyze_pair(paired_root)
    print("Paired evaluation complete:", paired_root / "paired_summary.json")
    print("Valid pairs:", summary["valid_pairs"])
    print("Automatic verdict:", summary["automatic_verdict"])


def main() -> None:
    if len(sys.argv) == 1:
        _run_parent()
        return
    _run_condition_child(list(sys.argv))


if __name__ == "__main__":
    main()
