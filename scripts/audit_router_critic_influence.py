from __future__ import annotations

"""Audit whether the frozen shared-PPO value changes Router decisions.

This script deliberately reuses the formal Intersection2NPC evaluation path.
The executed policy remains the unmodified Full system.  After every Router
call, the script computes a deterministic counterfactual that removes only the
normalized shared-PPO value from the candidate scores.  It never samples from
the counterfactual distribution, so the audit does not consume random numbers
or change the CARLA trajectory.

Run this file directly from an IDE after checking the constants below.  Normal
CLI arguments accepted by ``evaluate_routeaware.py`` are also supported.
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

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

# Set this to the Full MAPPO checkpoint whose Router uses offline_critic_mode
# "shared_ppo".  The default matches the current formal Ours checkpoint.
MANUAL_CHECKPOINT = (
    "/home/simplexity/zxr/mappo/mappo/logs/cleanrl_mappo/"
    "intersection2npc_20260814_203825/checkpoints/mappo_step_655360.pt"
)

# Five episodes are enough to validate the output format.  Twenty episodes are
# the recommended first influence audit; raise this to 50 only for a borderline
# result.
AUDIT_EPISODES = 20
AUDIT_DEVICE = "cuda"
AUDIT_SOURCE_PROFILE = "os_rs_comparison"
AUDIT_MAX_AUTO_RESTARTS = 5

# These extra arguments are appended to the formal evaluation command.  Leave
# empty unless the checkpoint's formal evaluation used an explicit override.
AUDIT_EXTRA_ARGS: List[str] = []


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _option_value(command: Sequence[str], flag: str) -> str:
    try:
        index = list(command).index(flag)
    except ValueError:
        return ""
    if index + 1 >= len(command):
        return ""
    return str(command[index + 1])


def _default_audit_output_dir(checkpoint_path: str) -> Path:
    checkpoint = Path(checkpoint_path).expanduser()
    return (
        checkpoint.parent.parent
        / "evaluation"
        / "intersection2npc"
        / "router_critic_influence"
        / _timestamp()
    )


def build_right_click_argv() -> List[str]:
    """Build the normal evaluator arguments without duplicating its protocol."""

    if AUDIT_SOURCE_PROFILE not in formal_launcher.EVAL_SCRIPT_PROFILES:
        raise ValueError(
            "Unknown AUDIT_SOURCE_PROFILE={!r}; available profiles: {}".format(
                AUDIT_SOURCE_PROFILE,
                ", ".join(sorted(formal_launcher.EVAL_SCRIPT_PROFILES)),
            )
        )

    audit_profile_key = "router_critic_influence_audit"
    audit_profile = dict(
        formal_launcher.EVAL_SCRIPT_PROFILES[AUDIT_SOURCE_PROFILE]
    )
    audit_profile.update(
        {
            "episodes": int(AUDIT_EPISODES),
            "device": str(AUDIT_DEVICE),
            "output_dir": str(_default_audit_output_dir(MANUAL_CHECKPOINT)),
            # The diagnostic must execute the real Router selection.
            "force_eval_center_candidate": False,
        }
    )

    # Reuse all other formal launcher settings, including the scene, start
    # jitter, vehicle manifests, evaluation horizon, and crash supervision.
    formal_launcher.EVAL_SCRIPT_PROFILES[audit_profile_key] = audit_profile
    formal_launcher.SCRIPT_CHECKPOINT_PATH = str(MANUAL_CHECKPOINT)
    formal_launcher.SCRIPT_SCENE_KEY = "intersection2npc"
    formal_launcher.SCRIPT_EVAL_PROFILE_KEY = audit_profile_key
    formal_launcher.SCRIPT_EVALUATION_POLICY = "mappo"
    formal_launcher.SCRIPT_DIAGNOSTIC_CONDITION_KEY = None
    formal_launcher.SCRIPT_EVAL_OVERRIDES = {}
    formal_launcher.SCRIPT_EXTRA_ARGS = list(AUDIT_EXTRA_ARGS)
    return formal_launcher.build_script_argv([str(_THIS_FILE)])


def _ensure_explicit_output_dir(argv: Sequence[str]) -> List[str]:
    resolved = list(argv)
    if _option_value(resolved, "--output-dir"):
        return resolved
    if len(resolved) < 2:
        raise ValueError("The audit requires a checkpoint path")
    resolved.extend(
        ["--output-dir", str(_default_audit_output_dir(resolved[1]))]
    )
    return resolved


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(str(temporary), str(path))


def _json_line(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"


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


def _rate(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    if not rows:
        return None
    return sum(float(bool(row[key])) for row in rows) / float(len(rows))


def _metric_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    score_dependent = [row for row in rows if not bool(row["center_fallback"])]
    tv_all = [float(row["tv_distance"]) for row in rows]
    tv_score_dependent = [float(row["tv_distance"]) for row in score_dependent]
    std_ratios = [float(row["value_to_behavior_std_ratio"]) for row in rows]
    range_ratios = [float(row["value_to_behavior_range_ratio"]) for row in rows]
    return {
        "n_decisions": len(rows),
        "n_score_dependent_decisions": len(score_dependent),
        "argmax_flip_rate_all": _rate(rows, "argmax_flipped"),
        "argmax_flip_rate_score_dependent": _rate(
            score_dependent, "argmax_flipped"
        ),
        "center_fallback_rate": _rate(rows, "center_fallback"),
        "all_blocked_rate": _rate(rows, "all_blocked"),
        "tv_distance_mean": _mean(tv_all),
        "tv_distance_median": _quantile(tv_all, 0.50),
        "tv_distance_p90": _quantile(tv_all, 0.90),
        "tv_distance_score_dependent_median": _quantile(
            tv_score_dependent, 0.50
        ),
        "value_range_median": _quantile(
            [float(row["value_range"]) for row in rows], 0.50
        ),
        "behavior_range_median": _quantile(
            [float(row["behavior_range"]) for row in rows], 0.50
        ),
        "value_to_behavior_std_ratio_median": _quantile(std_ratios, 0.50),
        "value_to_behavior_range_ratio_median": _quantile(
            range_ratios, 0.50
        ),
        "top1_probability_shift_abs_median": _quantile(
            [float(row["top1_probability_shift_abs"]) for row in rows], 0.50
        ),
        "route_score_value_identity_error_max": max(
            [float(row["route_score_value_identity_error"]) for row in rows]
            or [0.0]
        ),
    }


def _influence_label(metrics: Mapping[str, Any]) -> str:
    flip_rate = metrics.get("argmax_flip_rate_score_dependent")
    tv_median = metrics.get("tv_distance_score_dependent_median")
    if flip_rate is None or tv_median is None:
        return "insufficient_data"
    if float(flip_rate) < 0.05 and float(tv_median) < 0.05:
        return "weak_decision_influence"
    if float(flip_rate) > 0.15 or float(tv_median) > 0.10:
        return "strong_decision_influence"
    return "moderate_decision_influence"


class CriticInfluenceCollector:
    """Buffer one episode at a time and persist only completed episodes."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir.resolve()
        self.episode_dir = self.output_dir / "router_critic_influence_episodes"
        self.combined_path = self.output_dir / "router_critic_influence.jsonl"
        self.summary_path = self.output_dir / "router_critic_influence_summary.json"
        self.metadata_path = self.output_dir / "router_critic_influence_config.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episode_dir.mkdir(parents=True, exist_ok=True)

        self._next_episode: int | None = None
        self._current_episode: int | None = None
        self._current_step = 0
        self._episode_rows: List[Dict[str, Any]] = []
        self._config_written = False

    def _load_completed_episode_count(self) -> int:
        config_path = self.output_dir / "eval_run_config.json"
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        return int(payload.get("episodes_completed", 0) or 0)

    def before_environment_reset(self) -> None:
        # Episode data are committed by ``episode_completed`` immediately after
        # the evaluator atomically writes its recovery state.  Keeping reset as
        # a no-op prevents a failed reset from being mistaken for completion.
        return

    def after_successful_environment_reset(self) -> None:
        # The evaluator's first reset supplies the first real evaluation
        # episode; it is reused by the episode loop rather than discarded as a
        # bootstrap-only reset.
        if self._next_episode is None:
            self._next_episode = self._load_completed_episode_count()
        self._current_episode = int(self._next_episode)
        self._next_episode += 1
        self._current_step = 0
        self._episode_rows = []

    def episode_completed(self) -> None:
        """Commit the current audit rows after evaluator recovery is durable."""

        if self._current_episode is None:
            return
        self._flush_current_episode()
        self._current_episode = None
        self._current_step = 0
        self._episode_rows = []

    def _write_config_once(self, router: Any, temperature: float) -> None:
        if self._config_written:
            return
        config = router.config
        payload = {
            "scope": (
                "Candidate-level decision-influence audit only. This does not "
                "establish CARLA execution benefit or training contribution."
            ),
            "executed_system": "full_unmodified_router",
            "counterfactual": "same candidates and masks with normalized shared-PPO value removed",
            "counterfactual_sampling": False,
            "offline_critic_mode": str(config.offline_critic_mode),
            "route_score_gate_enabled": bool(config.route_score_gate_enabled),
            "route_center_deviation_penalty_weight": float(
                config.route_center_deviation_penalty_weight
            ),
            "temperature": float(temperature),
            "controlled_agents": list(config.controlled_agents),
            "score_definitions": {
                "V_i": "normalized_shared_ppo_values",
                "S_full_i": (
                    "augmented_route_scores - center_deviation_weight * center_deviation"
                ),
                "B_i": "S_full_i - V_i",
            },
        }
        _atomic_write_text(
            self.metadata_path,
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        self._config_written = True

    @staticmethod
    def _counterfactual_selection(
        result: Any,
        behavior_scores: torch.Tensor,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return best_candidate, probabilities

    @staticmethod
    def _finite_vector(tensor: torch.Tensor) -> List[float]:
        values = [float(value) for value in tensor.detach().cpu().reshape(-1).tolist()]
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("Router influence audit encountered a non-finite score")
        return values

    def record_router_result(
        self,
        router: Any,
        result: Any,
        temperature: float,
    ) -> None:
        # Calls outside the real episode loop, if any, are intentionally ignored.
        if self._current_episode is None:
            return
        if str(router.config.offline_critic_mode) != "shared_ppo":
            raise RuntimeError(
                "Critic influence audit requires offline_critic_mode='shared_ppo'; got {!r}".format(
                    router.config.offline_critic_mode
                )
            )
        if bool(router.config.route_score_gate_enabled):
            raise RuntimeError(
                "This audit requires route_score_gate_enabled=False so that the "
                "candidate mask is independent of the shared-PPO value."
            )

        self._write_config_once(router, temperature)
        value_scores = result.normalized_shared_ppo_values.detach()
        full_scores = (
            result.augmented_route_scores.detach()
            - float(router.config.route_center_deviation_penalty_weight)
            * result.center_deviation.detach()
        )
        behavior_scores = full_scores - value_scores
        best_behavior, behavior_probabilities = self._counterfactual_selection(
            result,
            behavior_scores,
            temperature,
        )
        full_probabilities = result.selection_probs.detach()
        best_full = result.best_candidate_idx.detach()

        route_value_identity_error = torch.abs(
            result.route_scores.detach() - value_scores
        )
        tv_distance = 0.5 * torch.abs(
            full_probabilities - behavior_probabilities
        ).sum(dim=-1)
        value_std = value_scores.std(dim=-1, unbiased=False)
        behavior_std = behavior_scores.std(dim=-1, unbiased=False)
        value_range = value_scores.max(dim=-1).values - value_scores.min(dim=-1).values
        behavior_range = (
            behavior_scores.max(dim=-1).values
            - behavior_scores.min(dim=-1).values
        )

        controlled_agents = list(router.config.controlled_agents)
        batch_size = int(full_scores.shape[0])
        num_agents = int(full_scores.shape[1])
        for batch_index in range(batch_size):
            for agent_index in range(num_agents):
                agent_id = (
                    controlled_agents[agent_index]
                    if agent_index < len(controlled_agents)
                    else "agent_{}".format(agent_index)
                )
                full_probs_vector = self._finite_vector(
                    full_probabilities[batch_index, agent_index]
                )
                behavior_probs_vector = self._finite_vector(
                    behavior_probabilities[batch_index, agent_index]
                )
                full_top1_probability = max(full_probs_vector)
                behavior_top1_probability = max(behavior_probs_vector)
                current_value_std = float(value_std[batch_index, agent_index].item())
                current_behavior_std = float(
                    behavior_std[batch_index, agent_index].item()
                )
                current_value_range = float(
                    value_range[batch_index, agent_index].item()
                )
                current_behavior_range = float(
                    behavior_range[batch_index, agent_index].item()
                )
                row: Dict[str, Any] = {
                    "episode": int(self._current_episode),
                    "joint_step": int(self._current_step),
                    "batch_index": int(batch_index),
                    "agent_id": str(agent_id),
                    "temperature": float(temperature),
                    "value_scores": self._finite_vector(
                        value_scores[batch_index, agent_index]
                    ),
                    "behavior_scores": self._finite_vector(
                        behavior_scores[batch_index, agent_index]
                    ),
                    "full_scores": self._finite_vector(
                        full_scores[batch_index, agent_index]
                    ),
                    "safe_mask": [
                        bool(value)
                        for value in result.safe_mask[
                            batch_index, agent_index
                        ].detach().cpu().tolist()
                    ],
                    "p_full": full_probs_vector,
                    "p_without_critic": behavior_probs_vector,
                    "argmax_full": int(best_full[batch_index, agent_index].item()),
                    "argmax_without_critic": int(
                        best_behavior[batch_index, agent_index].item()
                    ),
                    "argmax_flipped": bool(
                        best_full[batch_index, agent_index].item()
                        != best_behavior[batch_index, agent_index].item()
                    ),
                    "actual_selected_candidate": int(
                        result.selected_candidate_idx[
                            batch_index, agent_index
                        ].item()
                    ),
                    "center_fallback": bool(
                        result.center_fallback[batch_index, agent_index].item()
                    ),
                    "all_blocked": bool(
                        result.all_blocked[batch_index, agent_index].item()
                    ),
                    "tv_distance": float(
                        tv_distance[batch_index, agent_index].item()
                    ),
                    "value_range": current_value_range,
                    "behavior_range": current_behavior_range,
                    "value_std": current_value_std,
                    "behavior_std": current_behavior_std,
                    "value_to_behavior_std_ratio": current_value_std
                    / max(current_behavior_std, 1e-8),
                    "value_to_behavior_range_ratio": current_value_range
                    / max(current_behavior_range, 1e-8),
                    "full_top1_probability": full_top1_probability,
                    "without_critic_top1_probability": behavior_top1_probability,
                    "top1_probability_shift_abs": abs(
                        full_top1_probability - behavior_top1_probability
                    ),
                    "route_score_value_identity_error": float(
                        route_value_identity_error[
                            batch_index, agent_index
                        ].max().item()
                    ),
                }
                self._episode_rows.append(row)
        self._current_step += 1

    def _flush_current_episode(self) -> None:
        if self._current_episode is None or not self._episode_rows:
            return
        episode_path = self.episode_dir / "episode_{:06d}.jsonl".format(
            int(self._current_episode)
        )
        content = "".join(_json_line(row) for row in self._episode_rows)
        _atomic_write_text(episode_path, content)
        self._rebuild_outputs(status="running")

    def _read_all_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for episode_path in sorted(self.episode_dir.glob("episode_*.jsonl")):
            with episode_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows

    def _rebuild_outputs(self, status: str) -> None:
        rows = self._read_all_rows()
        _atomic_write_text(
            self.combined_path,
            "".join(_json_line(row) for row in rows),
        )
        by_agent: Dict[str, List[Mapping[str, Any]]] = {}
        for row in rows:
            by_agent.setdefault(str(row["agent_id"]), []).append(row)
        overall = _metric_summary(rows)
        summary = {
            "status": status,
            "scope": (
                "Decision influence only: the Full system was executed, while "
                "the no-Critic scores and probabilities were computed offline "
                "for the same candidates."
            ),
            "episodes_recorded": sorted(
                {int(row["episode"]) for row in rows}
            ),
            "n_episodes_recorded": len(
                {int(row["episode"]) for row in rows}
            ),
            "overall": overall,
            "decision_influence_label": _influence_label(overall),
            "by_agent": {
                agent_id: _metric_summary(agent_rows)
                for agent_id, agent_rows in sorted(by_agent.items())
            },
            "heuristic_thresholds": {
                "weak": "flip_rate < 0.05 and median_TV < 0.05",
                "strong": "flip_rate > 0.15 or median_TV > 0.10",
                "otherwise": "moderate",
            },
            "interpretation_limit": (
                "A strong label means the critic changes Router decisions. It "
                "does not by itself prove better real CARLA execution."
            ),
        }
        _atomic_write_text(
            self.summary_path,
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
        )

    def finish(self, success: bool) -> None:
        if success and self._current_episode is not None:
            self._flush_current_episode()
            self._current_episode = None
            self._episode_rows = []
        # On failure, deliberately discard the current partial episode.  The
        # formal evaluator will resume it from the last completed episode.
        self._rebuild_outputs(status="complete" if success else "partial")


class _AuditPatches:
    def __init__(self, collector: CriticInfluenceCollector) -> None:
        self.collector = collector
        self._original_reset = evaluation_cli.TJunctionAdapter.reset
        self._original_router_evaluate = (
            evaluation_cli.RouteAwareDynamicsRouter.evaluate
        )
        self._original_write_evaluation_state = (
            evaluation_cli._write_evaluation_state
        )

    def install(self) -> None:
        collector = self.collector
        original_reset = self._original_reset
        original_router_evaluate = self._original_router_evaluate
        original_write_evaluation_state = self._original_write_evaluation_state

        def audited_reset(adapter: Any, *args: Any, **kwargs: Any) -> Any:
            collector.before_environment_reset()
            result = original_reset(adapter, *args, **kwargs)
            collector.after_successful_environment_reset()
            return result

        def audited_router_evaluate(
            router: Any, *args: Any, **kwargs: Any
        ) -> Any:
            result = original_router_evaluate(router, *args, **kwargs)
            temperature = kwargs.get("temperature")
            if temperature is None:
                temperature = router.config.router_temperature
            collector.record_router_result(router, result, float(temperature))
            return result

        def audited_write_evaluation_state(
            path: Path, payload: Dict[str, Any]
        ) -> None:
            original_write_evaluation_state(path, payload)
            collector.episode_completed()

        evaluation_cli.TJunctionAdapter.reset = audited_reset
        evaluation_cli.RouteAwareDynamicsRouter.evaluate = audited_router_evaluate
        evaluation_cli._write_evaluation_state = audited_write_evaluation_state

    def restore(self) -> None:
        evaluation_cli.TJunctionAdapter.reset = self._original_reset
        evaluation_cli.RouteAwareDynamicsRouter.evaluate = (
            self._original_router_evaluate
        )
        evaluation_cli._write_evaluation_state = (
            self._original_write_evaluation_state
        )


def _run_instrumented_evaluation(argv: Sequence[str]) -> None:
    resolved_argv = _ensure_explicit_output_dir(argv)
    output_dir_value = _option_value(resolved_argv, "--output-dir")
    if not output_dir_value:
        raise ValueError("Resolved audit command has no --output-dir")
    output_dir = Path(output_dir_value).expanduser()
    if not output_dir.is_absolute():
        output_dir = (_REPO_ROOT / output_dir).resolve()

    collector = CriticInfluenceCollector(output_dir)
    patches = _AuditPatches(collector)
    patches.install()
    success = False
    try:
        sys.argv[:] = list(resolved_argv)
        evaluation_cli.main()
        success = True
    finally:
        patches.restore()
        collector.finish(success)


def main() -> None:
    original_argv = list(sys.argv)
    if len(original_argv) == 1:
        resolved_argv = build_right_click_argv()
        print("Router critic influence audit")
        print("Executed system: Full MAPPO Router")
        print("Counterfactual: same candidates with normalized critic value removed")
        print("Checkpoint:", resolved_argv[1])
        print("Episodes:", AUDIT_EPISODES)
        print("Output directory:", _option_value(resolved_argv, "--output-dir"))
        command = [sys.executable, str(_THIS_FILE)] + resolved_argv[1:]
        formal_launcher._run_supervised(
            command, max(0, int(AUDIT_MAX_AUTO_RESTARTS))
        )
        return

    _run_instrumented_evaluation(original_argv)


if __name__ == "__main__":
    main()
