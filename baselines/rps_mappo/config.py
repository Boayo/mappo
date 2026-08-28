from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from cleanrl_mappo.core.config import MAPPOConfig


ALGORITHM_NAME = "rps_mappo"
ARCHITECTURE_VERSION = "rps_mappo_recurrent_v1"


@dataclass
class RPSMAPPOConfig(MAPPOConfig):
    """Configuration for the isolated recurrent parameter-sharing baseline."""

    algorithm: str = ALGORITHM_NAME
    architecture_version: str = ARCHITECTURE_VERSION
    recurrent_hidden_dim: int = 256
    recurrent_num_layers: int = 1
    recurrent_sequence_length: int = 32
    rollout_storage_device: str = "cpu"
    max_auto_restarts: int = 5

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm = str(self.algorithm)
        self.architecture_version = str(self.architecture_version)
        if self.algorithm != ALGORITHM_NAME:
            raise ValueError(
                "RPSMAPPOConfig algorithm must be {!r}, got {!r}".format(
                    ALGORITHM_NAME, self.algorithm
                )
            )
        if self.architecture_version != ARCHITECTURE_VERSION:
            raise ValueError(
                "RPSMAPPOConfig architecture_version must be {!r}, got {!r}".format(
                    ARCHITECTURE_VERSION, self.architecture_version
                )
            )
        self.recurrent_hidden_dim = int(self.recurrent_hidden_dim)
        self.recurrent_num_layers = int(self.recurrent_num_layers)
        self.recurrent_sequence_length = int(self.recurrent_sequence_length)
        self.max_auto_restarts = int(self.max_auto_restarts)
        if self.recurrent_hidden_dim <= 0:
            raise ValueError("recurrent_hidden_dim must be positive")
        if self.recurrent_num_layers != 1:
            raise ValueError("rps_mappo_recurrent_v1 requires exactly one GRU layer")
        if self.recurrent_sequence_length <= 0:
            raise ValueError("recurrent_sequence_length must be positive")
        if self.rollout_length < self.recurrent_sequence_length:
            raise ValueError("rollout_length must be >= recurrent_sequence_length")
        if self.minibatch_size < self.recurrent_sequence_length:
            raise ValueError("minibatch_size must be >= recurrent_sequence_length")
        if self.minibatch_size % self.recurrent_sequence_length != 0:
            raise ValueError(
                "minibatch_size must be divisible by recurrent_sequence_length"
            )
        if self.max_auto_restarts < 0:
            raise ValueError("max_auto_restarts must be non-negative")
        self.rollout_storage_device = str(self.rollout_storage_device).lower()
        if self.rollout_storage_device != "cpu":
            raise ValueError("rps_mappo_v1 keeps rollout storage on CPU")
        if self.route_control_mode != "full_policy":
            raise ValueError("RPS-MAPPO baseline requires route_control_mode='full_policy'")
        if self.offline_critic_mode != "disabled":
            raise ValueError("RPS-MAPPO baseline requires offline_critic_mode='disabled'")
        if self.route_candidate_in_loop:
            raise ValueError("RPS-MAPPO baseline cannot enable route candidates")
        if self.lambda_router_follow != 0.0 or self.beta_router_logprob != 0.0:
            raise ValueError("RPS-MAPPO baseline cannot enable Router losses")
        if self.image_encoder_variant != "resnet18_frozen":
            raise ValueError("RPS-MAPPO baseline requires image_encoder_variant='resnet18_frozen'")
        if self.resnet_online_mode != "frozen":
            raise ValueError("RPS-MAPPO baseline requires a frozen ResNet")
        if not self.share_frozen_resnet_backbone or not self.frozen_resnet_feature_cache:
            raise ValueError("RPS-MAPPO baseline requires the shared frozen ResNet cache")
        if self.frame_stack_override != 3:
            raise ValueError("rps_mappo_v1 fixes frame_stack_override=3")

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RPSMAPPOConfig":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})


def default_intersection_config(
    repo_root: Path,
    *,
    run_name: Optional[str] = None,
    total_timesteps: int = 800_000,
    resume: Optional[str] = None,
    resnet_checkpoint: Optional[str] = None,
    dynamics_manifest: Optional[str] = None,
) -> RPSMAPPOConfig:
    """Return the decision-complete formal Intersection baseline config."""

    root = Path(repo_root).resolve()
    resolved_resnet = Path(resnet_checkpoint).expanduser() if resnet_checkpoint else (
        root
        / "artifacts"
        / "resnet_finetune"
        / "intersection2npc_resnet18_photoaug"
        / "best.pt"
    )
    resolved_dynamics = Path(dynamics_manifest).expanduser() if dynamics_manifest else (
        root
        / "logs"
        / "vehicle_dynamics"
        / "town03_default_calibration"
        / "calibrated_vehicle_dynamics.json"
    )
    if run_name is None:
        run_name = "intersection2npc_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    return RPSMAPPOConfig(
        env_id="Town03I4C2_measure_continuous-v0",
        controlled_agents=["car2", "car3"],
        num_envs=1,
        rollout_length=128,
        total_timesteps=int(total_timesteps),
        schedule_total_timesteps=int(total_timesteps),
        learning_rate=5e-5,
        final_learning_rate=1e-5,
        lr_schedule="hold_then_cosine",
        lr_hold_ratio=0.3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_coef=0.2,
        ent_coef=0.003,
        final_ent_coef=0.001,
        ent_schedule="hold_then_cosine",
        ent_hold_ratio=0.3,
        vf_coef=0.1,
        max_grad_norm=0.5,
        update_epochs=4,
        minibatch_size=64,
        clip_vloss=False,
        popart_enabled=True,
        popart_beta=0.999,
        popart_eps=1e-5,
        seed=1,
        cuda=True,
        checkpoint_interval_updates=20,
        log_dir=str(root / "logs" / "baselines" / "rps_mappo"),
        checkpoint_dir="checkpoints",
        run_name=str(run_name),
        actor_hidden_dim=256,
        critic_hidden_dim=256,
        agent_feature_dim=128,
        actor_init_logstd=-1.5,
        image_encoder_variant="resnet18_frozen",
        pretrained_image_feature_dim=256,
        freeze_image_backbone=True,
        resnet_pretrained_checkpoint=str(resolved_resnet.resolve()),
        resnet_online_mode="frozen",
        share_frozen_resnet_backbone=True,
        frozen_resnet_feature_cache=True,
        frame_stack=3,
        frame_stack_override=3,
        max_episode_steps=512,
        fixed_delta_seconds=0.025,
        dynamics_conditioning_enabled=True,
        include_vehicle_family_onehot=False,
        vehicle_dynamics_source="carla_calibrated",
        vehicle_dynamics_manifest=str(resolved_dynamics.resolve()),
        route_actor_obs_enabled=True,
        route_actor_obs_norm_distance=50.0,
        route_actor_obs_norm_speed=10.0,
        route_control_mode="full_policy",
        route_candidate_in_loop=False,
        route_feasibility_filter_enabled=False,
        route_score_gate_enabled=False,
        offline_critic_mode="disabled",
        beta_router_logprob=0.0,
        lambda_router_follow=0.0,
        npc_reward_version="advrs_residual_collision",
        global_step_unit="env_steps",
        critic_obs_schema="relative_v1",
        resume=resume,
        recurrent_hidden_dim=256,
        recurrent_num_layers=1,
        recurrent_sequence_length=32,
        rollout_storage_device="cpu",
        max_auto_restarts=5,
    )
