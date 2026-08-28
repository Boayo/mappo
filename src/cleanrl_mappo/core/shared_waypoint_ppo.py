from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from research.offline_critic_pretrain.offline_dataset import load_manifest_critic_dynamics
from research.offline_critic_pretrain.phase2_common import DEFAULT_VEHICLE_DYNAMICS


STATE_ORDER = ("v_long", "v_lat", "gear", "current_steer")
TRAJECTORY_POINT_ORDER = ("dx", "dy", "yaw_error", "target_speed")
DYNAMICS_ORDER = (
    "wheelbase",
    "delta_max",
    "delta_dot_max",
    "a_max",
    "brake_max",
    "speed_max",
)
STATE_DIM = 4
TRAJECTORY_POINTS = 20
TRAJECTORY_POINT_DIM = 4
TRAJECTORY_DIM = TRAJECTORY_POINTS * TRAJECTORY_POINT_DIM
DYNAMICS_DIM = 6
INPUT_DIM = STATE_DIM + TRAJECTORY_DIM + DYNAMICS_DIM
CANDIDATE_SOURCE_POINTS = 80
CANDIDATE_SAMPLE_INDICES = tuple(range(3, CANDIDATE_SOURCE_POINTS, 4))
CANDIDATE_SPEED_PROFILE_SOURCE = "candidate_states[...,3]"

NORMALIZATION = {
    "v_long": 30.0,
    "v_lat": 30.0,
    "gear": 6.0,
    "current_steer": 1.0,
    "dx": 50.0,
    "dy": 50.0,
    "yaw_error": math.pi,
    "target_speed": 30.0,
    "wheelbase": 6.0,
    "delta_max": 1.2,
    "delta_dot_max": 2.0,
    "a_max": 8.0,
    "brake_max": 12.0,
    "speed_max": 30.0,
}


def _wrap_angle(value: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(value), torch.cos(value))


def _scale(values: torch.Tensor, keys: Sequence[str]) -> torch.Tensor:
    scales = values.new_tensor([NORMALIZATION[key] for key in keys])
    return values / scales


def normalize_state(state: torch.Tensor) -> torch.Tensor:
    if state.shape[-1] != STATE_DIM:
        raise ValueError("shared PPO state must end with four values")
    return _scale(state, STATE_ORDER)


def normalize_dynamics(dynamics: torch.Tensor) -> torch.Tensor:
    if dynamics.shape[-1] != DYNAMICS_DIM:
        raise ValueError("shared PPO dynamics must end with six values")
    return _scale(dynamics, DYNAMICS_ORDER)


def physical_dynamics_for_specs(
    specs: Sequence[Any],
    manifest_path: Optional[str] = None,
    *,
    strict_manifest: bool = False,
) -> torch.Tensor:
    """Resolve six physical parameters while keeping Actor dynamics unchanged."""
    rows = []
    for spec in specs:
        resolved = None
        if manifest_path:
            try:
                _, resolved = load_manifest_critic_dynamics(manifest_path, str(spec.blueprint))
            except KeyError:
                resolved = None
        if resolved is None and strict_manifest:
            raise ValueError(
                "shared_ppo formal mode requires all six critic dynamics for blueprint {0!r} "
                "in critic_dynamics_manifest; legacy fallback is disabled".format(spec.blueprint)
            )
        if resolved is None:
            legacy = DEFAULT_VEHICLE_DYNAMICS.get(str(spec.vehicle_type), {})
            delta_dot_max = legacy.get("delta_dot_max")
            if delta_dot_max is None:
                raise ValueError(
                    "shared_ppo needs critic_dynamics_manifest for blueprint {0!r} "
                    "because delta_dot_max has no legacy value".format(spec.blueprint)
                )
            resolved = {
                "wheelbase": float(spec.wheelbase),
                "delta_max": float(spec.delta_max),
                "delta_dot_max": float(delta_dot_max),
                "a_max": float(spec.a_max),
                "brake_max": float(spec.brake_max),
                "speed_max": float(spec.speed_max),
            }
        rows.append([float(resolved[key]) for key in DYNAMICS_ORDER])
    return torch.tensor(rows, dtype=torch.float32)


def _sample_target_speeds(
    target_speeds: torch.Tensor,
    candidate_prefix: Tuple[int, ...],
    horizon: int,
) -> torch.Tensor:
    if tuple(target_speeds.shape) == candidate_prefix:
        return target_speeds.unsqueeze(-1).expand(*candidate_prefix, TRAJECTORY_POINTS)
    if tuple(target_speeds.shape[:-1]) != candidate_prefix:
        raise ValueError(
            "candidate_target_speeds must be scalar per candidate or a sequence per candidate"
        )
    if target_speeds.shape[-1] == TRAJECTORY_POINTS:
        return target_speeds
    if target_speeds.shape[-1] < CANDIDATE_SOURCE_POINTS or horizon < CANDIDATE_SOURCE_POINTS:
        raise ValueError("target-speed sequence must contain at least 80 physics points")
    index = torch.as_tensor(CANDIDATE_SAMPLE_INDICES, device=target_speeds.device)
    return torch.index_select(target_speeds, -1, index)


def build_shared_ppo_features(
    current_pose: torch.Tensor,
    current_motion: torch.Tensor,
    candidate_waypoints: torch.Tensor,
    candidate_target_speeds: torch.Tensor,
    dynamics: torch.Tensor,
) -> torch.Tensor:
    """Build normalized ``[..., 90]`` inputs from real state and global candidates.

    ``current_pose`` is ``[B,A,4]`` in legacy MAPPO order ``x,y,yaw,speed``.
    ``current_motion`` is ``[B,A,4]`` in :data:`STATE_ORDER`.  Candidate
    waypoints are ``[B,A,K,H,3]`` and dynamics are physical ``[A,6]`` or
    ``[B,A,6]`` values.  The function deliberately does not consume
    ``candidate_obs4``.
    """
    if current_pose.ndim != 3 or current_pose.shape[-1] < 3:
        raise ValueError("current_pose must have shape [B,A,>=3]")
    if current_motion.shape != current_pose.shape[:-1] + (STATE_DIM,):
        raise ValueError("current_motion must have shape [B,A,4]")
    if candidate_waypoints.ndim != 5 or candidate_waypoints.shape[-1] < 3:
        raise ValueError("candidate_waypoints must have shape [B,A,K,H,>=3]")
    if tuple(candidate_waypoints.shape[:2]) != tuple(current_pose.shape[:2]):
        raise ValueError("candidate and current-state batch/agent dimensions differ")
    horizon = int(candidate_waypoints.shape[-2])
    if horizon < CANDIDATE_SOURCE_POINTS:
        raise ValueError("shared PPO critic requires at least 80 candidate points")

    sample_index = torch.as_tensor(CANDIDATE_SAMPLE_INDICES, device=candidate_waypoints.device)
    sampled = torch.index_select(candidate_waypoints[..., :3], -2, sample_index)
    current_xy = current_pose[..., :2].unsqueeze(2).unsqueeze(3)
    yaw = current_pose[..., 2].unsqueeze(2).unsqueeze(3)
    delta = sampled[..., :2] - current_xy
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    local_x = cosine * delta[..., 0] + sine * delta[..., 1]
    local_y = -sine * delta[..., 0] + cosine * delta[..., 1]
    # Keep both the candidate and trajectory-point broadcast dimensions.
    # ``sampled[..., 2]`` is [B,A,K,20], while ``yaw`` is [B,A,1,1].
    # Squeezing yaw to [B,A,1] makes PyTorch align the trailing dimensions
    # against A,K,20 and fails whenever A != K (the normal 2-agent/5-candidate
    # case).  Retaining [B,A,1,1] gives the intended per-agent broadcast.
    yaw_error = _wrap_angle(sampled[..., 2] - yaw)

    candidate_prefix = tuple(candidate_waypoints.shape[:3])
    sampled_speed = _sample_target_speeds(
        candidate_target_speeds.to(candidate_waypoints), candidate_prefix, horizon
    )
    trajectory = torch.stack(
        [
            local_x / NORMALIZATION["dx"],
            local_y / NORMALIZATION["dy"],
            yaw_error / NORMALIZATION["yaw_error"],
            sampled_speed / NORMALIZATION["target_speed"],
        ],
        dim=-1,
    ).reshape(*candidate_prefix, TRAJECTORY_DIM)

    state = normalize_state(current_motion.to(candidate_waypoints))
    state = state.unsqueeze(2).expand(*candidate_prefix, STATE_DIM)
    dynamics = dynamics.to(candidate_waypoints)
    if dynamics.ndim == 2:
        if tuple(dynamics.shape) != (candidate_prefix[1], DYNAMICS_DIM):
            raise ValueError("two-dimensional dynamics must have shape [A,6]")
        dynamics = dynamics.unsqueeze(0).expand(candidate_prefix[0], -1, -1)
    if tuple(dynamics.shape) != (candidate_prefix[0], candidate_prefix[1], DYNAMICS_DIM):
        raise ValueError("dynamics must have shape [A,6] or [B,A,6]")
    dynamics = normalize_dynamics(dynamics).unsqueeze(2).expand(*candidate_prefix, DYNAMICS_DIM)
    result = torch.cat([state, trajectory, dynamics], dim=-1)
    if result.shape[-1] != INPUT_DIM:
        raise RuntimeError("shared PPO feature construction produced a non-90D input")
    return result


def candidate_speed_profiles_from_states(
    candidate_states: torch.Tensor,
) -> torch.Tensor:
    """Return the per-tick predicted speed sequence for shared-PPO scoring."""
    if candidate_states.ndim != 5 or candidate_states.shape[-1] < 4:
        raise ValueError(
            "candidate_states must have shape [B,A,K,H,>=4]"
        )
    if candidate_states.shape[-2] < CANDIDATE_SOURCE_POINTS:
        raise ValueError(
            "shared PPO critic requires at least 80 candidate-state points"
        )
    speeds = candidate_states[..., 3]
    if not bool(torch.isfinite(speeds).all().item()):
        raise ValueError("candidate speed profiles must be finite")
    if bool((speeds < 0.0).any().item()):
        raise ValueError("candidate speed profiles must be non-negative")
    return speeds


def build_shared_ppo_candidate_features(
    current_pose: torch.Tensor,
    current_motion: torch.Tensor,
    candidate_states: torch.Tensor,
    candidate_waypoints: torch.Tensor,
    dynamics: torch.Tensor,
) -> torch.Tensor:
    """Build online/validation features from one canonical candidate batch.

    The scalar ``candidate_target_speeds`` remains an execution setpoint. The
    Critic consumes the time-aligned speed profile predicted in
    ``candidate_states[..., 3]``.
    """
    if tuple(candidate_states.shape[:4]) != tuple(
        candidate_waypoints.shape[:4]
    ):
        raise ValueError(
            "candidate states and waypoints must share [B,A,K,H]"
        )
    return build_shared_ppo_features(
        current_pose,
        current_motion,
        candidate_waypoints,
        candidate_speed_profiles_from_states(candidate_states),
        dynamics,
    )


class TriBranchEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(STATE_DIM, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh()
        )
        self.trajectory_encoder = nn.Sequential(
            nn.Linear(TRAJECTORY_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh()
        )
        self.dynamics_encoder = nn.Sequential(
            nn.Linear(DYNAMICS_DIM, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh()
        )
        self.trunk = nn.Sequential(
            nn.Linear(192, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh()
        )

    def encode_branches(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if features.shape[-1] != INPUT_DIM:
            raise ValueError("shared PPO model expects 90 input values")
        state = features[..., :STATE_DIM]
        trajectory = features[..., STATE_DIM : STATE_DIM + TRAJECTORY_DIM]
        dynamics = features[..., -DYNAMICS_DIM:]
        return (
            self.state_encoder(state),
            self.trajectory_encoder(trajectory),
            self.dynamics_encoder(dynamics),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        branches = self.encode_branches(features)
        return self.trunk(torch.cat(branches, dim=-1))


class SharedWaypointActor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TriBranchEncoder()
        self.mean = nn.Linear(256, 2)
        self.log_std = nn.Parameter(torch.zeros(2))

    def distribution_parameters(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(features)
        mean = self.mean(hidden)
        log_std = self.log_std.expand_as(mean).clamp(-20.0, 2.0)
        return mean, log_std

    def sample(self, features: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.distribution_parameters(features)
        normal = torch.distributions.Normal(mean, log_std.exp())
        pre_tanh = mean if deterministic else normal.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = normal.log_prob(pre_tanh) - torch.log(1.0 - action.square() + 1e-6)
        return action, log_prob.sum(dim=-1)

    def evaluate_actions(
        self, features: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.distribution_parameters(features)
        normal = torch.distributions.Normal(mean, log_std.exp())
        bounded = actions.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        pre_tanh = 0.5 * (torch.log1p(bounded) - torch.log1p(-bounded))
        log_prob = normal.log_prob(pre_tanh) - torch.log(1.0 - bounded.square() + 1e-6)
        return log_prob.sum(dim=-1), normal.entropy().sum(dim=-1)


class SharedWaypointValue(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TriBranchEncoder()
        self.value_head = nn.Linear(256, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.encoder(features)).squeeze(-1)


class SharedWaypointPPO(nn.Module):
    """Actor and value Critic with deliberately independent encoders."""

    def __init__(self) -> None:
        super().__init__()
        self.actor = SharedWaypointActor()
        self.critic = SharedWaypointValue()


class ExportedSharedWaypointValue(nn.Module):
    def __init__(self, manifest_path: str, device: torch.device) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.manifest: Dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._validate_manifest()
        self.model = SharedWaypointValue()
        weights_value = self.manifest.get("critic_weights") or self.manifest.get("weights")
        weights_path = Path(str(weights_value))
        if not weights_path.is_absolute():
            weights_path = self.manifest_path.parent / weights_path
        payload = torch.load(str(weights_path), map_location=device)
        if isinstance(payload, Mapping) and "critic_state_dict" in payload:
            payload = payload["critic_state_dict"]
        elif isinstance(payload, Mapping) and "model" in payload:
            payload = payload["model"]
        if not isinstance(payload, Mapping):
            raise ValueError("shared PPO critic weights must contain a state dictionary")
        critic_prefix = "critic."
        if payload and all(str(key).startswith(critic_prefix) for key in payload.keys()):
            payload = {str(key)[len(critic_prefix):]: value for key, value in payload.items()}
        self.model.load_state_dict(payload, strict=True)
        calibration = self.manifest.get("calibration", {})
        self.value_mean = float(calibration.get("value_mean", 0.0))
        self.value_std = max(float(calibration.get("value_std", 1.0)), 1e-6)
        self.behavior_temperature = max(float(calibration.get("T_B", 1.0)), 1e-6)
        self.value_temperature = max(float(calibration.get("T_V", 1.0)), 1e-6)
        self.value_min = float(calibration.get("V_min_normalized", calibration.get("V_min", -float("inf"))))
        self.dynamics_conditioned = bool(self.manifest.get("dynamics_conditioned", True))
        self.to(device)
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def _validate_manifest(self) -> None:
        if int(self.manifest.get("schema_version", 0)) != 1:
            raise ValueError("shared PPO manifest must declare schema_version=1")
        if int(self.manifest.get("input_dim", -1)) != INPUT_DIM:
            raise ValueError("shared PPO manifest must declare input_dim=90")
        groups = self.manifest.get("input_groups", {})
        if list(groups.get("state", [])) != list(STATE_ORDER):
            raise ValueError("shared PPO manifest state input order mismatch")
        if list(groups.get("trajectory_point", [])) != list(TRAJECTORY_POINT_ORDER):
            raise ValueError("shared PPO manifest trajectory input order mismatch")
        if list(groups.get("dynamics", [])) != list(DYNAMICS_ORDER):
            raise ValueError("shared PPO manifest dynamics input order mismatch")
        if list(self.manifest.get("candidate_sample_indices", [])) != list(CANDIDATE_SAMPLE_INDICES):
            raise ValueError("shared PPO manifest candidate sampling does not match 0.1..2.0 s")
        normalizers = self.manifest.get("normalization")
        if normalizers is not None:
            for key, expected in NORMALIZATION.items():
                if key not in normalizers or abs(float(normalizers[key]) - expected) > 1e-9:
                    raise ValueError("shared PPO manifest normalization mismatch for {0}".format(key))
        candidate_source = self.manifest.get("candidate_source")
        if candidate_source is not None and (
            int(candidate_source.get("points", -1)) != 96
            or int(candidate_source.get("used_prefix_points", -1)) != 80
            or abs(float(candidate_source.get("dt", -1.0)) - 0.025) > 1e-9
        ):
            raise ValueError("shared PPO manifest must describe the 96-point, 0.025-s candidate source")

    def normalized_value(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.dynamics_conditioned:
            features = features.clone()
            features[..., -DYNAMICS_DIM:] = 0.0
        raw = self.model(features)
        return raw, (raw - self.value_mean) / self.value_std
