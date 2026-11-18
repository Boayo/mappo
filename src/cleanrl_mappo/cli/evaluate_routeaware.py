from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

if __package__ in (None, ''):
    _THIS_FILE = Path(__file__).resolve()
    _SRC_ROOT = _THIS_FILE.parents[2]
    _REPO_ROOT = _THIS_FILE.parents[3]
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator
    from cleanrl_mappo.core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
    from cleanrl_mappo.core.networks import MAPPOPolicyValueNet
    from cleanrl_mappo.core.planner_refs import planner_ref_dicts_to_tensor
    from cleanrl_mappo.core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES, resolve_vehicle_role_override, resolve_vehicle_role_override_with_source
    from cleanrl_mappo.core.visual_feature_cache import FrozenVisualFeatureCache
    from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
    from cleanrl_mappo.cli.train_routeaware import (
        _uses_backend_route_follower,
        _uses_route_only_execution,
        _uses_route_follower_forward,
        _candidate_speed_base_settings,
        build_backend_route_residual_actions,
        build_route_effective_actions,
    )
    from cleanrl_mappo.core.route_control import (
        select_routeaware_controls,
        target_speed_control_diagnostics,
        target_speed_normalized_forward,
    )
    from cleanrl_mappo.utils.eval_metrics import mean, std, write_csv, write_summary_csv
    from cleanrl_mappo.utils.signal_experiment_metrics import (
        bootstrap_mean_ci,
        classify_collision_geometry,
        collision_grid_coverage,
        constant_velocity_ttc,
        shannon_entropy,
    )
    from cleanrl_mappo.utils.io_utils import resolve_latest_nonempty_checkpoint, select_device
else:
    from ..core.candidate_generator_routeaware import RouteAwareCandidateGenerator
    from ..core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from ..core.dynamics_router_routeaware import RouteAwareDynamicsRouter
    from ..core.networks import MAPPOPolicyValueNet
    from ..core.planner_refs import planner_ref_dicts_to_tensor
    from ..core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES, resolve_vehicle_role_override, resolve_vehicle_role_override_with_source
    from ..core.visual_feature_cache import FrozenVisualFeatureCache
    from ..integrations.macad.adapter import TJunctionAdapter
    from .train_routeaware import (
        _uses_backend_route_follower,
        _uses_route_only_execution,
        _uses_route_follower_forward,
        _candidate_speed_base_settings,
        build_backend_route_residual_actions,
        build_route_effective_actions,
    )
    from ..core.route_control import (
        select_routeaware_controls,
        target_speed_control_diagnostics,
        target_speed_normalized_forward,
    )
    from ..utils.eval_metrics import mean, std, write_csv, write_summary_csv
    from ..utils.signal_experiment_metrics import (
        bootstrap_mean_ci,
        classify_collision_geometry,
        collision_grid_coverage,
        constant_velocity_ttc,
        shannon_entropy,
    )
    from ..utils.io_utils import resolve_latest_nonempty_checkpoint, select_device
from cleanrl_mappo.utils.p95_tte import (
    ALIGNMENT_VERSION as TTE_ALIGNMENT_VERSION, EpisodeTrackingError,
    capture_selected_references, summarize_tte_rows, tracking_error_applicable,
)

EGO_LOW_SPEED_THRESHOLD = 5.0
EVALUATION_MAX_EPISODE_STEPS = 100
AEB_CONTROL = (-1.0, 0.0)
AKD_LONG_DECEL_THRESHOLD = 3.0
AKD_YAW_RATE_THRESHOLD = 0.35
AKD_EPISODE_THRESHOLD = 0.10
ROLE_WINDOW_SECONDS = 2.5
HEAVY_VEHICLE_TYPES = frozenset({'carlacola', 'firetruck'})
from cleanrl_mappo.core.conservative_os import (
    ConservativeOS, Settings as ConservativeOSSettings,
    IMPLEMENTATION_VERSION as CONSERVATIVE_OS_IMPLEMENTATION_VERSION,
)

from cleanrl_mappo.utils.evaluation_versions import RANDOM_STRATEGY_IMPLEMENTATION_VERSION


SUPPORTED_EVALUATION_POLICIES = (
    'mappo',
    'random_strategy',
    'optimal_strategy',
    'conservative_os',
)
OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION = 'basic_agent_ego_speed_matched_v4'
# AMACollision samples its discrete Gym action space rather than sampling two
# independent continuous controls.  Every template applies positive throttle,
# which is essential to reproducing its RS baseline instead of alternating
# randomly between throttle and brake.
AMACOLLISION_RANDOM_STRATEGY_ACTIONS = (
    (0.50, 0.00),
    (0.40, -0.50),
    (0.40, 0.50),
    (0.75, 0.00),
    (0.25, 0.00),
    (0.45, -0.20),
    (0.45, 0.20),
    (0.30, -0.75),
    (0.30, 0.75),
)


def normalize_evaluation_policy(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in SUPPORTED_EVALUATION_POLICIES:
        raise ValueError(
            'unsupported evaluation policy {!r}; expected one of {}'.format(
                value,
                ', '.join(SUPPORTED_EVALUATION_POLICIES),
            )
        )
    return normalized


def random_strategy_action(
    seed: int,
    episode: int,
    step: int,
    agent_id: str,
) -> np.ndarray:
    """Sample one deterministic action from AMACollision's discrete RS set."""
    rng = random.Random(
        'random-strategy:{}:{}:{}:{}'.format(
            int(seed),
            int(episode),
            int(step),
            str(agent_id),
        )
    )
    return np.asarray(
        AMACOLLISION_RANDOM_STRATEGY_ACTIONS[
            rng.randrange(len(AMACOLLISION_RANDOM_STRATEGY_ACTIONS))
        ],
        dtype=np.float32,
    )


def vehicle_control_to_action(vehicle_control: Any) -> np.ndarray:
    """Convert a CARLA ``VehicleControl`` to CleanRL's continuous action.

    This is the same conversion used by AMACollision's baseline agent.  The
    environment expects ``[throttle - brake, steer]`` (with the corresponding
    reverse/hand-brake cases preserved), so no additional scaling is applied.
    """
    steer = float(vehicle_control.steer)
    if bool(vehicle_control.hand_brake):
        return np.asarray([-1.0, steer], dtype=np.float32)
    if bool(vehicle_control.reverse):
        forward = float(vehicle_control.brake) - float(vehicle_control.throttle)
    else:
        forward = float(vehicle_control.throttle) - float(vehicle_control.brake)
    return np.asarray([forward, steer], dtype=np.float32)


def _endpoint_location(actor: Any, endpoint: Any) -> Any:
    """Build a CARLA Location without changing the configured endpoint."""
    if endpoint is None:
        raise ValueError('optimal_strategy requires an endpoint for every actor')
    try:
        x = float(endpoint.x)
        y = float(endpoint.y)
        z = float(endpoint.z)
    except AttributeError:
        try:
            x, y, z = (float(endpoint[index]) for index in range(3))
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(
                'optimal_strategy endpoint must provide x/y/z coordinates; '
                'got {!r}'.format(endpoint)
            ) from exc

    # Avoid importing/constructing a second CARLA client-side type here.  A
    # Location returned by the actor is the same CARLA Python type accepted by
    # BasicAgent.set_destination().
    location_type = type(actor.get_location())
    try:
        return location_type(x=x, y=y, z=z)
    except TypeError:
        return location_type(x, y, z)


def _build_optimal_strategy_agents(
    raw_env: Any,
    controlled_agents: Sequence[str],
    target_speeds_kmh: Mapping[str, float],
) -> Dict[str, Any]:
    """Create one BasicAgent per controlled NPC with resolved target speeds.

    The destination is copied verbatim from ``raw_env._end_pos``.  In
    particular, this helper deliberately does not apply AMACollision's
    historical ``get_next_waypoint(..., 0.2)`` endpoint extension because the
    current evaluation contract requires the project's original endpoints.
    For optimal_strategy, every NPC uses the current Ego speed cap when one
    is requested; evaluations without an Ego override retain 40 km/h.
    Conservative OS retains its vehicle-role limits.
    """
    if raw_env is None:
        raise RuntimeError('optimal_strategy requires access to the raw CARLA environment')
    actors = getattr(raw_env, '_actors', None)
    endpoints = getattr(raw_env, '_end_pos', None)
    if not isinstance(actors, Mapping) or not isinstance(endpoints, Mapping):
        raise RuntimeError(
            'optimal_strategy requires raw_env._actors and raw_env._end_pos '
            'after reset()'
        )

    # Import lazily so importing the evaluator for CLI/schema tests does not
    # require a live CARLA Python module.
    if __package__ in (None, ''):
        from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.basic_agent import BasicAgent
    else:
        from ..runtime.carla.PythonAPI.agents.navigation.basic_agent import BasicAgent

    optimal_agents: Dict[str, Any] = {}
    for agent_id in controlled_agents:
        if agent_id not in actors or actors[agent_id] is None:
            raise RuntimeError(
                'optimal_strategy actor {!r} was not spawned after reset()'.format(
                    agent_id
                )
            )
        if agent_id not in endpoints:
            raise RuntimeError(
                'optimal_strategy actor {!r} has no configured endpoint'.format(
                    agent_id
                )
            )
        if agent_id not in target_speeds_kmh:
            raise RuntimeError(
                'optimal_strategy actor {!r} has no resolved target-speed limit'.format(
                    agent_id
                )
            )
        target_speed_kmh = float(target_speeds_kmh[agent_id])
        if not math.isfinite(target_speed_kmh) or target_speed_kmh <= 0.0:
            raise ValueError(
                'optimal_strategy target speed for {!r} must be finite and positive; '
                'got {!r}'.format(agent_id, target_speed_kmh)
            )
        agent = BasicAgent(
            actors[agent_id],
            target_speed=target_speed_kmh,
        )
        agent.set_destination(_endpoint_location(actors[agent_id], endpoints[agent_id]))
        optimal_agents[agent_id] = agent
    return optimal_agents


def parse_evaluation_agent_blueprint(value: str) -> Tuple[str, str]:
    raw = str(value).strip()
    if '=' not in raw:
        raise argparse.ArgumentTypeError(
            "expected AGENT=BLUEPRINT, for example "
            "car2=vehicle.volkswagen.t2"
        )
    agent_id, blueprint = (part.strip() for part in raw.split('=', 1))
    if not agent_id or not blueprint:
        raise argparse.ArgumentTypeError(
            "evaluation agent and blueprint must both be non-empty"
        )
    return agent_id, blueprint


def normalize_evaluation_agent_blueprints(
    values: Optional[Sequence[Tuple[str, str]]],
) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    for agent_id, blueprint in values or ():
        agent_key = str(agent_id).strip()
        blueprint_value = str(blueprint).strip()
        if not agent_key or not blueprint_value:
            raise ValueError('evaluation agent and blueprint must both be non-empty')
        if agent_key in resolved:
            raise ValueError(
                "duplicate --evaluation-agent-blueprint for agent {!r}".format(
                    agent_key
                )
            )
        resolved[agent_key] = blueprint_value
    return resolved


def evaluation_vehicle_condition_slug(
    blueprints_by_agent: Mapping[str, str],
) -> str:
    def _slug(value: str) -> str:
        normalized = ''.join(
            character.lower() if character.isalnum() else '_'
            for character in str(value)
        )
        return '_'.join(part for part in normalized.split('_') if part)

    return '_'.join(
        '{}-{}'.format(_slug(agent_id), _slug(blueprint).replace('vehicle_', '', 1))
        for agent_id, blueprint in sorted(blueprints_by_agent.items())
    )


def _resolve_latest_checkpoint() -> str:
    return resolve_latest_nonempty_checkpoint('cleanrl_mappo')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate the continuous macro-action MAPPO checkpoint')
    parser.add_argument('checkpoint', nargs='?', default=None, help='Path to a saved MAPPO checkpoint; defaults to the newest latest.pt under logs/cleanrl_mappo')
    parser.add_argument('--baseline-config', help='Standalone JSON configuration for OS/RS; no checkpoint required.')
    parser.add_argument('--ego-target-speed-mps', type=float, default=None,
                        help='Ego BehaviorAgent speed cap in m/s; leaves spawn velocity unchanged.')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument(
        '--evaluation-policy',
        type=normalize_evaluation_policy,
        choices=SUPPORTED_EVALUATION_POLICIES,
        default='mappo',
        help='NPC action provider used during evaluation.',
    )
    parser.add_argument(
        '--evaluation-max-episode-steps',
        type=int,
        default=EVALUATION_MAX_EPISODE_STEPS,
        help='Evaluation-only episode horizon; training checkpoints are unchanged.',
    )
    parser.add_argument(
        '--random-strategy-seed',
        type=int,
        default=1,
        help='Deterministic per-episode/per-step action seed for random_strategy.',
    )
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--npc-reward-version', type=str, choices=SUPPORTED_NPC_REWARD_VERSIONS, default=None)
    parser.add_argument('--image-encoder-variant', type=str, choices=SUPPORTED_IMAGE_ENCODER_VARIANTS, default=None)
    parser.add_argument('--frame-stack', type=int, default=None)
    parser.add_argument('--route-score-threshold-manifest', type=str, default=None)
    parser.add_argument('--route-score-gate-enabled', dest='route_score_gate_enabled', action='store_true')
    parser.add_argument('--no-route-score-gate-enabled', dest='route_score_gate_enabled', action='store_false')
    parser.set_defaults(route_score_gate_enabled=None)
    parser.add_argument('--route-feasibility-filter-enabled', dest='route_feasibility_filter_enabled', action='store_true')
    parser.add_argument('--no-route-feasibility-filter-enabled', dest='route_feasibility_filter_enabled', action='store_false')
    parser.set_defaults(route_feasibility_filter_enabled=None)
    parser.add_argument('--route-feasibility-max-lateral-error-tesla', type=float, default=None)
    parser.add_argument('--route-feasibility-max-lateral-error-carlacola', type=float, default=None)
    parser.add_argument('--route-feasibility-endpoint-heading-error', type=float, default=None)
    parser.add_argument('--route-feasibility-max-heading-error', type=float, default=None)
    parser.add_argument('--route-feasibility-min-progress', type=float, default=None)
    parser.add_argument('--route-invalid-ref-center-fallback', dest='route_invalid_ref_center_fallback', action='store_true')
    parser.add_argument('--no-route-invalid-ref-center-fallback', dest='route_invalid_ref_center_fallback', action='store_false')
    parser.set_defaults(route_invalid_ref_center_fallback=None)
    parser.add_argument('--route-center-deviation-penalty-weight', type=float, default=None)
    parser.add_argument('--router-launch-turn-penalty-weight', type=float, default=None)
    parser.add_argument('--router-anchor-deviation-penalty-weight', type=float, default=None)
    parser.add_argument('--router-anchor-deviation-launch-multiplier', type=float, default=None)
    parser.add_argument('--planner-steer-mode', type=str, choices=('blend', 'residual'), default=None)
    parser.add_argument('--planner-residual-steer-span', type=float, default=None)
    parser.add_argument('--planner-launch-steer-limit', type=float, default=None)
    parser.add_argument('--planner-launch-steer-limit-speed', type=float, default=None)
    parser.add_argument('--selected-steer-feedforward-weight', type=float, default=None)
    parser.add_argument('--vehicle-dynamics-source', type=str, choices=SUPPORTED_VEHICLE_DYNAMICS_SOURCES, default=None)
    parser.add_argument('--vehicle-dynamics-manifest', type=str, default=None)
    parser.add_argument('--evaluation-vehicle-blueprint', type=str, default=None)
    parser.add_argument(
        '--evaluation-agent-blueprint',
        action='append',
        type=parse_evaluation_agent_blueprint,
        default=None,
        metavar='AGENT=BLUEPRINT',
        help=(
            'evaluation-only per-agent CARLA blueprint override; repeat once per '
            'controlled NPC'
        ),
    )
    parser.add_argument('--eval-start-jitter-enabled', dest='eval_start_jitter_enabled', action='store_true')
    parser.add_argument('--no-eval-start-jitter-enabled', dest='eval_start_jitter_enabled', action='store_false')
    parser.set_defaults(eval_start_jitter_enabled=False)
    parser.add_argument('--eval-start-jitter-longitudinal-m', type=float, default=0.0)
    parser.add_argument('--eval-start-jitter-lateral-m', type=float, default=0.0)
    parser.add_argument('--eval-start-jitter-yaw-deg', type=float, default=0.0)
    parser.add_argument('--eval-start-jitter-seed', type=int, default=1)
    parser.add_argument(
        '--ego-initial-speed-mps', type=float, default=None,
        help='Evaluation-only Ego spawn speed in m/s; leaves Ego target speed unchanged.',
    )
    parser.add_argument(
        '--force-eval-tesla-target-speed-mps',
        type=float,
        default=None,
        help=(
            'evaluation-only diagnostic: replace Tesla longitudinal control with '
            'the target-speed controller at this fixed speed; steering and Router '
            'selection remain unchanged'
        ),
    )
    parser.add_argument(
        '--force-eval-center-candidate',
        action='store_true',
        help=(
            'evaluation-only diagnostic: let the Router score and select normally, '
            'but execute the actor-centered candidate (minimum center deviation)'
        ),
    )
    parser.add_argument(
        '--target-speed-launch-compensation',
        dest='target_speed_launch_compensation_enabled',
        action='store_true',
        help='evaluation-only: apply the calibrated launch throttle floor below low_speed_threshold',
    )
    parser.add_argument(
        '--no-target-speed-launch-compensation',
        dest='target_speed_launch_compensation_enabled',
        action='store_false',
    )
    accel_group = parser.add_mutually_exclusive_group()
    accel_group.add_argument(
        '--target-speed-max-accel-mps2',
        type=float,
        default=None,
        help='evaluation-only positive target-speed acceleration cap',
    )
    accel_group.add_argument(
        '--target-speed-uncapped-accel',
        action='store_true',
        help='evaluation-only: use each vehicle a_max as the positive acceleration cap',
    )
    parser.add_argument('--scenario-curriculum-level', type=int, choices=(0, 1, 2), default=None)
    parser.add_argument('--scenario-curriculum-seed', type=int, default=None)
    parser.add_argument('--scenario-position-jitter-m', type=float, default=None)
    parser.add_argument('--scenario-speed-jitter-mps', type=float, default=None)
    parser.add_argument('--scenario-signal-phase-jitter-s', type=float, default=None)
    parser.add_argument('--bootstrap-seed', type=int, default=1)
    parser.add_argument('--bootstrap-resamples', type=int, default=2000)
    parser.add_argument('--collision-grid-cell-size-m', type=float, default=5.0)
    parser.add_argument('--collision-grid-x-min', type=float, default=-110.0)
    parser.add_argument('--collision-grid-x-max', type=float, default=-50.0)
    parser.add_argument('--collision-grid-y-min', type=float, default=-165.0)
    parser.add_argument('--collision-grid-y-max', type=float, default=-100.0)
    parser.add_argument('--greedy', dest='greedy', action='store_true', help='Use actor mean action selection')
    parser.add_argument('--stochastic', dest='greedy', action='store_false', help='Use Gaussian sampling action selection')
    parser.add_argument(
        '--eval-router-temperature', type=_positive_router_temperature, default=None,
        help='Override candidate sampling temperature for evaluation only; omitted uses checkpoint evaluation settings.',
    )
    parser.add_argument(
        '--terminate-on-collision-to-ego',
        dest='terminate_on_collision_to_ego',
        action='store_true',
        help='End an evaluation episode when a controlled NPC collides with ego.',
    )
    parser.add_argument(
        '--no-terminate-on-collision-to-ego',
        dest='terminate_on_collision_to_ego',
        action='store_false',
        help='Preserve the training episode boundary after a collision with ego.',
    )
    parser.add_argument(
        '--resume-evaluation',
        dest='resume_evaluation',
        action='store_true',
        help='Continue from the last completely persisted evaluation episode.',
    )
    parser.add_argument(
        '--no-resume-evaluation',
        dest='resume_evaluation',
        action='store_false',
    )
    parser.set_defaults(greedy=False)
    parser.set_defaults(terminate_on_collision_to_ego=True)
    parser.set_defaults(resume_evaluation=False)
    parser.set_defaults(target_speed_launch_compensation_enabled=None)
    parser.set_defaults(target_speed_uncapped_accel=False)
    return parser.parse_args()


def _positive_router_temperature(value: Any) -> float:
    temperature = float(value)
    if not math.isfinite(temperature) or temperature <= 0:
        raise argparse.ArgumentTypeError('--eval-router-temperature must be finite and positive')
    return temperature


def _resolve_eval_router_temperature(config: MAPPOConfig, override: Optional[float]) -> float:
    return config.router_eval_temperature() if override is None else _positive_router_temperature(override)


def _load_config_from_checkpoint(checkpoint: Dict[str, Any]) -> MAPPOConfig:
    config = MAPPOConfig()
    from cleanrl_mappo.utils.portable_asset_paths import relocate_config_resources
    saved = relocate_config_resources(checkpoint.get('config', {}) or {})
    for key, value in saved.items():
        if hasattr(config, key):
            setattr(config, key, value)
    # Checkpoints predating explicit conditioning flags always encoded both the
    # vehicle-family one-hot and the five dynamics values.
    if "include_vehicle_family_onehot" not in saved:
        config.include_vehicle_family_onehot = True
    if "dynamics_conditioning_enabled" not in saved:
        config.dynamics_conditioning_enabled = True
    # Preserve the actor input shape of checkpoints created before signal
    # observations existed. New signalized checkpoints always persist the flag.
    if "signal_observation_enabled" not in saved:
        config.signal_observation_enabled = False
    if "use_lstm" not in saved:
        config.use_lstm = False
    config.__post_init__()
    return config


def load_baseline_config(path: str) -> MAPPOConfig:
    saved = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(saved, dict):
        raise ValueError('Baseline config must be a JSON object')
    repo = Path(__file__).resolve().parents[3]
    for key, value in saved.items():
        if value and isinstance(value, str) and (
            key.endswith(('_manifest', '_weights', '_meta'))
            or key == 'resnet_pretrained_checkpoint'
        ):
            if not Path(value).is_absolute():
                saved[key] = str(repo / value)
    return _load_config_from_checkpoint({'config': saved})


def _load_checkpoint_payload(checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    _require_relative_critic_obs_schema(checkpoint, checkpoint_path)
    return checkpoint


def load_config_from_checkpoint_path(checkpoint_path: str, device: torch.device) -> MAPPOConfig:
    checkpoint = _load_checkpoint_payload(checkpoint_path, device)
    return _load_config_from_checkpoint(checkpoint)


def _require_relative_critic_obs_schema(checkpoint: Dict[str, Any], checkpoint_path: str) -> None:
    saved_config = checkpoint.get('config', {}) or {}
    critic_obs_schema = checkpoint.get('critic_obs_schema', saved_config.get('critic_obs_schema'))
    if critic_obs_schema != 'relative_v1':
        raise ValueError(
            f'Checkpoint {checkpoint_path} does not declare critic_obs_schema=relative_v1 and cannot be used with the current CTDE critic. Train a new model with the updated critic observation schema.'
        )


def load_model_and_config(checkpoint_path: str, actor_obs_dim: int, critic_obs_dim: int, image_channels: int, image_height: int, image_width: int, device: torch.device) -> Tuple[MAPPOPolicyValueNet, MAPPOConfig]:
    checkpoint = _load_checkpoint_payload(checkpoint_path, device)
    config = _load_config_from_checkpoint(checkpoint)
    saved_config = checkpoint.get('config', {}) or {}
    saved_image_channels = int(saved_config.get('image_channels', 0) or 0)
    saved_frame_stack = int(saved_config.get('frame_stack', 1) or 1)
    runtime_frame_stack = max(int(image_channels // 3), 1) if image_channels > 0 else 1
    if saved_image_channels > 0 and image_channels > 0 and saved_image_channels != image_channels:
        raise ValueError(
            'Checkpoint {} was trained with image_channels={} (frame_stack={}), but the current evaluation environment produced image_channels={} (frame_stack={}). Use the checkpoint-default frame stack or retrain/evaluate with a matching override.'.format(
                checkpoint_path,
                saved_image_channels,
                saved_frame_stack,
                image_channels,
                runtime_frame_stack,
            )
        )
    if image_channels > 0:
        config.use_image_obs = True
        config.image_channels = image_channels
        config.image_height = image_height
        config.image_width = image_width
    model = MAPPOPolicyValueNet(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        num_agents=len(config.controlled_agents),
        action_dim=config.action_dim,
        agent_feature_dim=config.agent_feature_dim,
        actor_hidden_dim=config.actor_hidden_dim,
        critic_hidden_dim=config.critic_hidden_dim,
        image_channels=image_channels if config.use_image_obs else 0,
        image_height=config.image_height if config.use_image_obs else 0,
        image_width=config.image_width if config.use_image_obs else 0,
        share_feature_extractor=config.share_feature_extractor,
        image_encoder_variant=config.image_encoder_variant,
        pretrained_image_feature_dim=config.pretrained_image_feature_dim,
        freeze_image_backbone=config.freeze_image_backbone,
        share_frozen_resnet_backbone=config.share_frozen_resnet_backbone,
        popart_enabled=config.popart_enabled,
        popart_beta=config.popart_beta,
        popart_eps=config.popart_eps,
        actor_init_logstd=config.actor_init_logstd,
        use_lstm=config.use_lstm,
        lstm_cell_size=config.lstm_cell_size,
    ).to(device)
    model.load_state_dict_compat(checkpoint['model'])
    model.eval()
    return model, config


def _stack_agent_tensors(source: Dict[str, Any], controlled_agents: Sequence[str], device: torch.device) -> torch.Tensor:
    return torch.stack([torch.as_tensor(source[agent_id], dtype=torch.float32, device=device) for agent_id in controlled_agents], dim=0).unsqueeze(0)


def _stack_planner_refs(source: Dict[str, Dict[str, Any]], controlled_agents: Sequence[str], device: torch.device):
    return planner_ref_dicts_to_tensor([source], controlled_agents, device)


def _default_output_dir(
    checkpoint_path: str,
    evaluation_vehicle_blueprints: Optional[Mapping[str, str]] = None,
    evaluation_policy: str = 'mappo',
    evaluation_max_episode_steps: int = EVALUATION_MAX_EPISODE_STEPS,
) -> Path:
    checkpoint = Path(checkpoint_path).resolve()
    root = checkpoint.parent.parent / 'evaluation'
    policy = normalize_evaluation_policy(evaluation_policy)
    if policy != 'mappo':
        policy_root = (
            root
            / 'comparison_{}step'.format(int(evaluation_max_episode_steps))
            / policy
        )
        if policy == 'random_strategy':
            return policy_root / RANDOM_STRATEGY_IMPLEMENTATION_VERSION
        if policy == 'conservative_os':
            return policy_root / CONSERVATIVE_OS_IMPLEMENTATION_VERSION
        return policy_root / OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
    mapping = dict(evaluation_vehicle_blueprints or {})
    if not mapping:
        return root
    return root / '{}_{}'.format(
        checkpoint.stem,
        evaluation_vehicle_condition_slug(mapping),
    )


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _require_vehicle_manifest_coverage(
    manifest_path: Optional[str],
    blueprints_by_agent: Mapping[str, str],
    *,
    label: str,
) -> str:
    if not manifest_path:
        raise ValueError(
            '{} must be configured for per-agent vehicle evaluation'.format(label)
        )
    resolved_path = Path(manifest_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError('{} does not exist: {}'.format(label, resolved_path))
    payload = json.loads(resolved_path.read_text(encoding='utf-8'))
    vehicles = payload.get('vehicles')
    if not isinstance(vehicles, dict):
        raise ValueError('{} must contain a top-level vehicles mapping'.format(label))
    missing = {
        agent_id: blueprint
        for agent_id, blueprint in blueprints_by_agent.items()
        if blueprint not in vehicles
    }
    if missing:
        detail = ', '.join(
            '{}={}'.format(agent_id, blueprint)
            for agent_id, blueprint in sorted(missing.items())
        )
        raise ValueError(
            '{} does not contain the requested evaluation vehicles: {}. '
            'Blueprint-level dynamics fallback is forbidden for this evaluation.'.format(
                label,
                detail,
            )
        )
    return _sha256_file(resolved_path)


def _resolve_evaluation_vehicle_blueprints(
    config: MAPPOConfig,
    evaluation_vehicle_blueprint: Optional[str],
    evaluation_agent_blueprints: Optional[Sequence[Tuple[str, str]]],
) -> Dict[str, str]:
    per_agent = normalize_evaluation_agent_blueprints(evaluation_agent_blueprints)
    if evaluation_vehicle_blueprint is not None and per_agent:
        raise ValueError(
            '--evaluation-vehicle-blueprint and --evaluation-agent-blueprint '
            'cannot be used together'
        )
    if evaluation_vehicle_blueprint is not None:
        blueprint = str(evaluation_vehicle_blueprint).strip()
        if not blueprint:
            raise ValueError('--evaluation-vehicle-blueprint cannot be empty')
        per_agent = {
            str(agent_id): blueprint for agent_id in config.controlled_agents
        }
    if not per_agent:
        return {}
    if config.ego_agent_id in per_agent:
        raise ValueError(
            'evaluation vehicle overrides cannot target ego agent {!r}'.format(
                config.ego_agent_id
            )
        )
    controlled = {str(agent_id) for agent_id in config.controlled_agents}
    unknown = sorted(set(per_agent) - controlled)
    if unknown:
        raise ValueError(
            'evaluation vehicle overrides contain unknown or uncontrolled agents: '
            + ', '.join(unknown)
        )
    return per_agent


def _active_vehicle_blueprints(
    env: Any,
    agent_ids: Sequence[str],
) -> Dict[str, str]:
    raw_env = getattr(env, 'env', None)
    actor_maps = []
    raw_actor_configs = getattr(raw_env, '_actor_configs', None)
    if isinstance(raw_actor_configs, dict):
        actor_maps.append(raw_actor_configs)
    configs = getattr(raw_env, 'configs', None)
    if isinstance(configs, dict) and isinstance(configs.get('actors'), dict):
        actor_maps.append(configs['actors'])
    resolved: Dict[str, str] = {}
    for agent_id in agent_ids:
        for actor_map in actor_maps:
            actor_config = actor_map.get(agent_id)
            if not isinstance(actor_config, dict):
                continue
            blueprint = actor_config.get('active_vehicle_blueprint') or actor_config.get(
                'vehicle_blueprint'
            )
            if blueprint:
                resolved[str(agent_id)] = str(blueprint)
                break
    return resolved


def _serialize_evaluation_agent_specs(config: MAPPOConfig) -> Dict[str, Dict[str, Any]]:
    return {
        spec.agent_id: {
            'blueprint': spec.blueprint,
            'vehicle_type': spec.vehicle_type,
            'vehicle_family': spec.vehicle_family,
            'dynamics_vector': [float(value) for value in spec.dynamics_vector],
            'wheelbase': float(spec.wheelbase),
            'delta_max': float(spec.delta_max),
            'a_max': float(spec.a_max),
            'brake_max': float(spec.brake_max),
            'speed_max': float(spec.speed_max),
            'speed_gain': float(spec.speed_gain),
            'target_gain': float(spec.target_gain),
            'launch_throttle_min': float(spec.launch_throttle_min),
            'lookahead_base': float(spec.lookahead_base),
            'lookahead_gain': float(spec.lookahead_gain),
        }
        for spec in config.agent_specs()
        if spec.agent_id in config.controlled_agents
    }


def _target_speed_executor_payload(config: MAPPOConfig) -> Dict[str, Any]:
    """Serialize the resolved target-speed controller knobs for diagnostics."""
    cap = getattr(config, 'target_speed_max_accel_mps2', 2.5)
    return {
        'max_accel_mps2': None if cap is None else float(cap),
        'max_accel_mode': (
            'vehicle_a_max' if cap is None else 'fixed_cap'
        ),
        'launch_compensation_enabled': bool(
            getattr(config, 'target_speed_launch_compensation_enabled', False)
        ),
        'low_speed_threshold_mps': float(getattr(config, 'low_speed_threshold', 0.0)),
        'resolved_launch_throttle_min': {
            spec.agent_id: float(spec.launch_throttle_min)
            for spec in config.agent_specs()
            if spec.agent_id in config.controlled_agents
        },
    }


def _resolved_vehicle_role_controls(config: MAPPOConfig) -> Dict[str, Dict[str, Any]]:
    """Expose role-inherited speed semantics used by candidate and execution paths."""
    target_overrides = config.target_speed_max_overrides()
    base_overrides = config.base_target_speed_overrides()
    follower_overrides = config.route_follower_target_speed_overrides()
    result: Dict[str, Dict[str, Any]] = {}
    for spec in config.agent_specs():
        if spec.agent_id not in config.controlled_agents:
            continue
        target_speed_max, target_source = resolve_vehicle_role_override_with_source(
            target_overrides, spec, spec.speed_max
        )
        base_speed, base_source = resolve_vehicle_role_override_with_source(
            base_overrides, spec, config.base_target_speed
        )
        follower_speed, follower_source = resolve_vehicle_role_override_with_source(
            follower_overrides, spec, config.route_follower_target_speed
        )
        result[spec.agent_id] = {
            'vehicle_type': spec.vehicle_type,
            'vehicle_family': spec.vehicle_family,
            'target_speed_max_mps': target_speed_max,
            'target_speed_max_source': target_source,
            'base_target_speed_mps': base_speed,
            'base_target_speed_source': base_source,
            'route_follower_target_speed_mps': follower_speed,
            'route_follower_target_speed_source': follower_source,
        }
    return result


def _optimal_strategy_target_speeds_kmh(
    config: MAPPOConfig, evaluation_policy: str = 'optimal_strategy',
    ego_target_speed_mps: Optional[float] = None,
) -> Dict[str, float]:
    """Match OS NPC targets to Ego's speed group; preserve other policies."""
    if evaluation_policy == 'optimal_strategy':
        target_kmh = 40.0
        if ego_target_speed_mps is not None:
            speed = float(ego_target_speed_mps)
            if not math.isfinite(speed) or speed <= 0.0:
                raise ValueError('OS Ego-matched speed must be finite and positive')
            target_kmh = speed * 3.6
        return {agent_id: target_kmh for agent_id in config.controlled_agents}
    controls = _resolved_vehicle_role_controls(config)
    result: Dict[str, float] = {}
    for agent_id in config.controlled_agents:
        if agent_id not in controls:
            raise ValueError(
                'optimal_strategy has no resolved vehicle-role controls for {!r}'.format(
                    agent_id
                )
            )
        target_speed_mps = float(controls[agent_id]['target_speed_max_mps'])
        if not math.isfinite(target_speed_mps) or target_speed_mps <= 0.0:
            raise ValueError(
                'optimal_strategy target-speed limit for {!r} must be finite and '
                'positive; got {!r}'.format(agent_id, target_speed_mps)
            )
        result[agent_id] = target_speed_mps * 3.6
    return result


def _print_target_speed_sanity(config: MAPPOConfig) -> None:
    controls = _resolved_vehicle_role_controls(config)
    cap = getattr(config, 'target_speed_max_accel_mps2', 2.5)
    for spec in config.agent_specs():
        if spec.agent_id not in config.controlled_agents:
            continue
        role = controls[spec.agent_id]
        capped_forward = (
            min(float(spec.a_max), float(cap)) / max(float(spec.a_max), 1e-6)
            if cap is not None
            else 1.0
        )
        print(
            'target-speed sanity {}: vehicle_type={} vehicle_family={} '
            'target_speed_max={:.3f}m/s source={} a_max={:.3f} launch_min={:.3f} '
            'accel_cap={} max_raw_forward_capped={:.3f} max_raw_forward_uncapped=1.000'.format(
                spec.agent_id,
                spec.vehicle_type,
                spec.vehicle_family,
                role['target_speed_max_mps'],
                role['target_speed_max_source'],
                spec.a_max,
                spec.launch_throttle_min,
                'vehicle_a_max' if cap is None else '{:.3f}m/s^2'.format(cap),
                capped_forward,
            )
        )


def _write_eval_run_config(path: Path, payload: Dict[str, Any]) -> None:
    if payload.get('evaluation_policy') == 'conservative_os':
        from dataclasses import asdict
        payload = dict(payload)
        payload['conservative_os_implementation_version'] = CONSERVATIVE_OS_IMPLEMENTATION_VERSION
        payload['conservative_os_settings'] = asdict(ConservativeOSSettings())
        payload['baseline_definition'] = 'Custom Ego-priority navigation; not AMACollision OS reproduction'
        payload['physical_time_source'] = 'CARLA snapshot timestamps in conservative_os_traces and physical_episode_duration_s'
        payload['target_speed_executor'] = {'mode': 'BasicAgent PID with yield/emergency override; no MAPPO acceleration cap'}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')


def _write_evaluation_state(path: Path, payload: Dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + '.tmp')
    with temporary_path.open('wb') as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(path)


def _load_evaluation_state(path: Path) -> Dict[str, Any]:
    try:
        with path.open('rb') as handle:
            payload = pickle.load(handle)
    except (OSError, EOFError, pickle.PickleError) as exc:
        raise RuntimeError('Could not load evaluation recovery state {}: {}'.format(path, exc)) from exc
    if not isinstance(payload, dict) or int(payload.get('version', 0)) != 1:
        raise ValueError('Unsupported evaluation recovery state: {}'.format(path))
    return payload


def _evaluation_state_signature(
    checkpoint_path: str,
    controlled_agents: Sequence[str],
    greedy: bool,
    terminate_on_collision_to_ego: bool,
    jitter_config: Dict[str, Any],
    evaluation_policy: str = 'mappo',
    random_strategy_seed: int = 1,
    force_eval_tesla_target_speed_mps: Optional[float] = None,
    force_eval_center_candidate: bool = False,
    evaluation_vehicle_blueprints: Optional[Mapping[str, str]] = None,
    vehicle_dynamics_manifest_sha256: Optional[str] = None,
    critic_dynamics_manifest_sha256: Optional[str] = None,
    target_speed_launch_compensation_enabled: Optional[bool] = None,
    evaluation_max_episode_steps: int = EVALUATION_MAX_EPISODE_STEPS,
    target_speed_max_accel_mps2: Optional[float] = 2.5,
    optimal_strategy_target_speeds_kmh: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    return {
        'checkpoint': str(Path(checkpoint_path).expanduser()),
        'controlled_agents': list(controlled_agents),
        'evaluation_policy': normalize_evaluation_policy(evaluation_policy),
        'random_strategy_seed': int(random_strategy_seed),
        'random_strategy_implementation_version': (
            RANDOM_STRATEGY_IMPLEMENTATION_VERSION
            if normalize_evaluation_policy(evaluation_policy) == 'random_strategy'
            else None
        ),
        'optimal_strategy_implementation_version': (
            OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
            if normalize_evaluation_policy(evaluation_policy) == 'optimal_strategy'
            else None
        ),
        'optimal_strategy_target_speeds_kmh': {
            agent_id: float(value)
            for agent_id, value in sorted(
                (optimal_strategy_target_speeds_kmh or {}).items()
            )
        },
        'mode': 'greedy' if greedy else 'stochastic',
        'terminate_on_collision_to_ego': bool(terminate_on_collision_to_ego),
        'eval_start_jitter': dict(jitter_config),
        'force_eval_tesla_target_speed_mps': (
            None
            if force_eval_tesla_target_speed_mps is None
            else float(force_eval_tesla_target_speed_mps)
        ),
        'force_eval_center_candidate': bool(force_eval_center_candidate),
        'evaluation_vehicle_blueprints': dict(
            sorted((evaluation_vehicle_blueprints or {}).items())
        ),
        'vehicle_dynamics_manifest_sha256': vehicle_dynamics_manifest_sha256,
        'critic_dynamics_manifest_sha256': critic_dynamics_manifest_sha256,
        'target_speed_launch_compensation_enabled': (
            None
            if target_speed_launch_compensation_enabled is None
            else bool(target_speed_launch_compensation_enabled)
        ),
        'evaluation_max_episode_steps': int(evaluation_max_episode_steps),
        'target_speed_max_accel_mps2': (
            None if target_speed_max_accel_mps2 is None else float(target_speed_max_accel_mps2)
        ),
    }


def _routing_for_evaluation_execution(
    routing: Any,
    force_eval_center_candidate: bool,
) -> Any:
    """Return an execution-only routing result without changing Router diagnostics."""
    if not force_eval_center_candidate:
        return routing
    center_candidate_idx = routing.center_deviation.argmin(dim=-1)
    return replace(routing, selected_candidate_idx=center_candidate_idx)


def _set_environment_episode_counter(env: Any, completed_episodes: int) -> bool:
    candidates = [env]
    raw_env = getattr(env, 'env', None)
    if raw_env is not None:
        candidates.append(raw_env)
    backend = getattr(env, '_backend', None)
    backend_raw_env = getattr(backend, 'raw_env', None)
    if backend_raw_env is not None:
        candidates.append(backend_raw_env)
    updated = False
    seen = set()
    for candidate in candidates:
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, '_episode'):
            candidate._episode = int(completed_episodes)
            updated = True
    return updated


def _set_evaluation_episode_limit(env: Any, max_steps: int = EVALUATION_MAX_EPISODE_STEPS) -> bool:
    """Override only the evaluation horizon; training/config checkpoints stay unchanged."""
    limit = int(max_steps)
    if limit < 1:
        raise ValueError('evaluation episode step limit must be positive')
    candidates = [env]
    raw_env = getattr(env, 'env', None)
    if raw_env is not None:
        candidates.append(raw_env)
    backend = getattr(env, '_backend', None)
    backend_raw_env = getattr(backend, 'raw_env', None)
    if backend_raw_env is not None:
        candidates.append(backend_raw_env)
    updated = False
    seen = set()
    for candidate in candidates:
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, '_max_env_steps'):
            candidate._max_env_steps = limit
            updated = True
        scenario_map = getattr(candidate, '_scenario_map', None)
        if isinstance(scenario_map, dict) and 'max_steps' in scenario_map:
            scenario_map['max_steps'] = limit
            updated = True
        candidate_config = getattr(candidate, 'config', None)
        if candidate_config is not None and hasattr(candidate_config, 'max_episode_steps'):
            candidate_config.max_episode_steps = limit
            updated = True
        env_config = getattr(candidate, '_env_config', None)
        if isinstance(env_config, dict):
            env_config['max_episode_steps'] = limit
            updated = True
    return updated


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    if not isinstance(state, dict):
        return
    if state.get('python') is not None:
        random.setstate(state['python'])
    if state.get('numpy') is not None:
        np.random.set_state(state['numpy'])
    if state.get('torch') is not None:
        torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state.get('torch_cuda') is not None:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def _restore_torch_rng_state(state: Dict[str, Any]) -> None:
    if not isinstance(state, dict):
        return
    if state.get('torch') is not None:
        torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state.get('torch_cuda') is not None:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def _set_eval_collision_termination(env: Any, terminate_on_collision_to_ego: bool) -> bool:
    candidates = [env]
    raw_env = getattr(env, 'env', None)
    if raw_env is not None:
        candidates.append(raw_env)
    backend = getattr(env, '_backend', None)
    backend_raw_env = getattr(backend, 'raw_env', None)
    if backend_raw_env is not None:
        candidates.append(backend_raw_env)

    enabled = False
    seen = set()
    for candidate in candidates:
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        configs = getattr(candidate, 'configs', None)
        if isinstance(configs, dict) and isinstance(configs.get('env'), dict):
            configs['env']['terminate_on_collision_to_ego'] = bool(terminate_on_collision_to_ego)
            enabled = True
        env_config = getattr(candidate, '_env_config', None)
        if isinstance(env_config, dict):
            env_config['terminate_on_collision_to_ego'] = bool(terminate_on_collision_to_ego)
            enabled = True
    return enabled


def _enable_eval_collision_termination(env: Any) -> bool:
    return _set_eval_collision_termination(env, True)


def _apply_aeb_fallback(selected_controls: torch.Tensor, all_blocked: torch.Tensor) -> torch.Tensor:
    fallback = torch.tensor(AEB_CONTROL, dtype=selected_controls.dtype, device=selected_controls.device).view(1, 1, 2)
    return torch.where(all_blocked.unsqueeze(-1), fallback.expand_as(selected_controls), selected_controls)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _root_mean_square(values: Sequence[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return 0.0
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(finite))))


def _road_consistency_sample(info: Dict[str, Any]) -> Optional[float]:
    """Read the map-based sample, with a legacy-info fallback for tests/runs."""
    if 'road_consistency_valid' in info:
        if _as_float(info.get('road_consistency_valid', 0.0)) <= 0.0:
            return None
        return float(_as_float(info.get('road_consistent', 0.0)) > 0.5)
    # Older backends do not expose the map-based fields.  Their cumulative
    # lane counters provide a conservative compatibility fallback.
    if 'intersection_offroad' not in info and 'intersection_otherlane' not in info:
        return None
    return float(
        _as_float(info.get('intersection_offroad', 0.0)) <= 0.0
        and _as_float(info.get('intersection_otherlane', 0.0)) <= 0.0
    )


def _has_road_consistency_measurement(info: Dict[str, Any]) -> bool:
    return bool(
        'road_consistency_valid' in info
        or 'road_consistent' in info
        or 'intersection_offroad' in info
        or 'intersection_otherlane' in info
    )


def _road_consistency_episode_stats(
    traces: Dict[str, Sequence[float]],
    total_counts: Dict[str, int],
    collision_flags: Dict[str, float],
    controlled_agents: Sequence[str],
) -> Dict[str, Any]:
    """Aggregate actor-first RCBR statistics without step-count weighting."""
    actor_rcbr: Dict[str, float] = {}
    actor_coverage: Dict[str, float] = {}
    for agent_id in controlled_agents:
        samples = [float(value) for value in traces.get(agent_id, []) if np.isfinite(value)]
        total = max(int(total_counts.get(agent_id, 0)), 0)
        actor_rcbr[agent_id] = mean(samples)
        actor_coverage[agent_id] = float(len(samples)) / float(total) if total > 0 else 0.0

    team_rcbr = mean(actor_rcbr[agent_id] for agent_id in controlled_agents)
    valid_total = sum(len([value for value in traces.get(agent_id, []) if np.isfinite(value)]) for agent_id in controlled_agents)
    sample_total = sum(max(int(total_counts.get(agent_id, 0)), 0) for agent_id in controlled_agents)
    attacker_ids = [
        agent_id
        for agent_id in controlled_agents
        if _as_float(collision_flags.get(agent_id, 0.0)) > 0.0
    ]
    attacker_rcbr = mean(actor_rcbr[agent_id] for agent_id in attacker_ids)
    return {
        'actor_rcbr': actor_rcbr,
        'actor_coverage': actor_coverage,
        'team_rcbr': team_rcbr,
        'attacker_rcbr': attacker_rcbr,
        'attacker_rcbr_valid': float(bool(attacker_ids)),
        'valid_samples': valid_total,
        'total_samples': sample_total,
        'valid_coverage': float(valid_total) / float(sample_total) if sample_total > 0 else 0.0,
    }


def _quantile_or_zero(values: Sequence[float], quantile: float) -> float:
    finite = np.asarray([float(value) for value in values if np.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return 0.0
    return float(np.quantile(finite, quantile))


def _sample_coverage_from_rows(
    rows: Sequence[Dict[str, Any]],
    valid_field: str,
    total_field: str,
    fallback_field: str,
) -> float:
    valid = sum(_as_float(row.get(valid_field, 0.0)) for row in rows)
    total = sum(_as_float(row.get(total_field, 0.0)) for row in rows)
    if total > 0.0:
        return valid / total
    return mean(_as_float(row.get(fallback_field, 0.0)) for row in rows)


def _write_csv_compatible(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write mixed-version recovery rows using the union of their columns."""
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for fieldname in row:
            if fieldname not in seen:
                seen.add(fieldname)
                fieldnames.append(fieldname)
    aligned_rows = [
        {fieldname: row.get(fieldname, '') for fieldname in fieldnames}
        for row in rows
    ]
    write_csv(path, aligned_rows)


def _collision_counts(info: Dict[str, Any]) -> Dict[str, float]:
    collision_to_ego = max(_as_float(info.get('collision_to_ego', 0.0)), 0.0)
    collision_vehicle = max(_as_float(info.get('collision_vehicles', 0.0)), 0.0)
    collision_other = max(_as_float(info.get('collision_other', 0.0)), 0.0)
    collision_pedestrian = max(_as_float(info.get('collision_pedestrians', 0.0)), 0.0)
    total = collision_to_ego + collision_vehicle + collision_other + collision_pedestrian
    return {
        'to_ego': collision_to_ego,
        'vehicle': collision_vehicle,
        'other': collision_other,
        'pedestrian': collision_pedestrian,
        'total': total,
    }


def _steps_to_seconds(steps: float, fixed_delta_seconds: float) -> float:
    return max(float(steps), 0.0) * max(float(fixed_delta_seconds), 0.0)


def _ego_controlled_npc_collision_count(ego_info: Dict[str, Any]) -> float:
    if 'collision_to_controlled_npc' in ego_info:
        return _as_float(ego_info.get('collision_to_controlled_npc', 0.0))
    return _as_float(ego_info.get('collision_vehicles', 0.0))


def _wrap_angle_rad(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _compute_akd(speed_trace: Sequence[float], yaw_trace_deg: Sequence[float], dt: float) -> float:
    samples = min(len(speed_trace), len(yaw_trace_deg))
    if samples <= 1 or dt <= 0.0:
        return 0.0
    distress = 0.0
    for index in range(1, samples):
        a_lon = (float(speed_trace[index]) - float(speed_trace[index - 1])) / dt
        yaw_delta = np.deg2rad(float(yaw_trace_deg[index]) - float(yaw_trace_deg[index - 1]))
        yaw_rate = _wrap_angle_rad(float(yaw_delta)) / dt
        if a_lon < -AKD_LONG_DECEL_THRESHOLD or abs(yaw_rate) > AKD_YAW_RATE_THRESHOLD:
            distress += 1.0
    return distress / max(samples - 1, 1)


def _extract_control_effort(info: Dict[str, Any]) -> Tuple[float, float]:
    control = info.get('autocontrol') if isinstance(info, dict) else None
    if not isinstance(control, dict):
        return 0.0, 0.0
    throttle = max(_as_float(control.get('throttle', 0.0)), 0.0)
    brake = max(_as_float(control.get('brake', 0.0)), 0.0)
    steer = abs(_as_float(control.get('steer', 0.0)))
    return max(throttle, brake), steer


def _control_window(
    control_records: Sequence[Dict[str, Tuple[float, float]]],
    collision_step: Optional[int],
    window_steps: int,
) -> List[Dict[str, Tuple[float, float]]]:
    if collision_step is None or collision_step <= 0:
        return []
    end_index = min(int(collision_step), len(control_records))
    start_index = max(0, end_index - max(window_steps, 1))
    return list(control_records[start_index:end_index])


def _compute_deu(
    control_records: Sequence[Dict[str, Tuple[float, float]]],
    collision_step: Optional[int],
    window_steps: int,
    controlled_agents: Sequence[str],
) -> Any:
    window = _control_window(control_records, collision_step, window_steps)
    if not window:
        return 'NA'
    values: List[float] = []
    for record in window:
        for agent_id in controlled_agents:
            u_long, u_lat = record.get(agent_id, (0.0, 0.0))
            values.append(max(float(u_long), float(u_lat)))
    return mean(values) if values else 'NA'


def _compute_rci(
    control_records: Sequence[Dict[str, Tuple[float, float]]],
    collision_step: Optional[int],
    window_steps: int,
    controlled_agents: Sequence[str],
    spec_lookup: Dict[str, Any],
) -> Any:
    window = _control_window(control_records, collision_step, window_steps)
    if not window:
        return 'NA'
    heavy_agents = [
        agent_id
        for agent_id in controlled_agents
        if getattr(spec_lookup.get(agent_id), 'vehicle_type', '') in HEAVY_VEHICLE_TYPES
    ]
    light_agents = [agent_id for agent_id in controlled_agents if agent_id not in heavy_agents]
    if not heavy_agents or not light_agents:
        return 'NA'
    heavy_terms: List[float] = []
    light_terms: List[float] = []
    for record in window:
        for agent_id in heavy_agents:
            u_long, u_lat = record.get(agent_id, (0.0, 0.0))
            heavy_terms.append(float(u_long) - float(u_lat))
        for agent_id in light_agents:
            u_long, u_lat = record.get(agent_id, (0.0, 0.0))
            light_terms.append(float(u_lat) - float(u_long))
    if not heavy_terms or not light_terms:
        return 'NA'
    return 0.5 * (mean(heavy_terms) + mean(light_terms))


def _mean_or_na(values: Sequence[Any]) -> Any:
    numeric_values = [float(value) for value in values if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)]
    if not numeric_values:
        return 'NA'
    return mean(numeric_values)


def _mean_or_none(values: Sequence[Any]) -> Optional[float]:
    numeric_values = [
        float(value)
        for value in values
        if isinstance(value, (int, float, np.floating))
        and not isinstance(value, bool)
        and np.isfinite(float(value))
    ]
    return mean(numeric_values) if numeric_values else None


def _trajectory_signature(points: Sequence[Tuple[float, float]], samples: int = 10) -> np.ndarray:
    if not points:
        return np.zeros(samples * 2, dtype=np.float32)
    array = np.asarray(points, dtype=np.float32)
    indices = np.linspace(0, len(array) - 1, samples).round().astype(np.int64)
    sampled = array[indices]
    sampled = sampled - sampled[0]
    return sampled.reshape(-1)


def _cluster_entropy(signatures: Sequence[np.ndarray], max_clusters: int = 5) -> Tuple[int, float]:
    if not signatures:
        return 0, 0.0
    data = np.stack(signatures).astype(np.float32)
    cluster_count = min(max_clusters, len(data))
    centers = data[np.linspace(0, len(data) - 1, cluster_count).round().astype(np.int64)].copy()
    labels = np.zeros(len(data), dtype=np.int64)
    for _ in range(20):
        distances = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for index in range(cluster_count):
            members = data[labels == index]
            if len(members):
                centers[index] = members.mean(axis=0)
    counts = np.bincount(labels, minlength=cluster_count).astype(np.float64)
    probabilities = counts[counts > 0] / max(counts.sum(), 1.0)
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    return int(np.count_nonzero(counts)), entropy


def _sync_runtime_config_from_bootstrap(runtime_config: MAPPOConfig, bootstrap_config: MAPPOConfig) -> None:
    runtime_config.configure_scene(
        ego_agent_id=bootstrap_config.ego_agent_id,
        controlled_agents=bootstrap_config.controlled_agents,
        agent_specs=bootstrap_config.agent_specs(),
    )
    runtime_config.fixed_delta_seconds = bootstrap_config.fixed_delta_seconds
    runtime_config.max_episode_steps = bootstrap_config.max_episode_steps
    runtime_config.target_speed_launch_compensation_enabled = bool(
        getattr(bootstrap_config, 'target_speed_launch_compensation_enabled', False)
    )
    runtime_config.target_speed_max_accel_mps2 = getattr(
        bootstrap_config, 'target_speed_max_accel_mps2', 2.5
    )


def _force_eval_tesla_target_speed(
    config: MAPPOConfig,
    state_tensor: torch.Tensor,
    controls: torch.Tensor,
    target_speed_mps: Optional[float],
) -> torch.Tensor:
    """Override only Tesla longitudinal control during a diagnostic evaluation."""
    if target_speed_mps is None:
        return controls
    if config.route_control_mode != 'target_speed_route':
        raise ValueError(
            '--force-eval-tesla-target-speed-mps requires route_control_mode=target_speed_route'
        )
    target_speed_value = float(target_speed_mps)
    if target_speed_value < 0.0:
        raise ValueError('--force-eval-tesla-target-speed-mps must be non-negative')

    specs = list(config.agent_specs())
    tesla_mask = torch.tensor(
        [str(spec.vehicle_type).strip().lower() == 'tesla' for spec in specs],
        dtype=torch.bool,
        device=controls.device,
    ).view(1, -1)
    if not bool(torch.any(tesla_mask).item()):
        raise ValueError('evaluation scene has no controlled Tesla agent')

    current_speed = torch.clamp(state_tensor[..., 3], min=0.0)
    forced_targets = torch.full_like(current_speed, target_speed_value)
    forced_forward = target_speed_normalized_forward(
        config,
        current_speed,
        forced_targets,
    )
    overridden = controls.clone()
    overridden[..., 0] = torch.where(
        tesla_mask.expand_as(forced_forward),
        forced_forward,
        overridden[..., 0],
    )
    return overridden


def _selected_target_speeds_for_diagnostics(
    config: MAPPOConfig,
    candidate_batch: Any,
    execution_routing: Any,
    selected_backend_actions: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Return the target speeds represented by the executed route candidates."""
    if config.route_control_mode != 'target_speed_route':
        return None

    candidate_target_speeds = getattr(
        candidate_batch,
        'candidate_target_speeds',
        None,
    )
    if candidate_target_speeds is not None:
        selected_indices = execution_routing.selected_candidate_idx.to(
            device=candidate_target_speeds.device,
            dtype=torch.long,
        )
        return torch.gather(
            candidate_target_speeds,
            dim=2,
            index=selected_indices.unsqueeze(-1),
        ).squeeze(-1)

    speed_actions = torch.clamp(
        selected_backend_actions[..., 0],
        min=-1.0,
        max=1.0,
    )
    max_overrides = config.target_speed_max_overrides()
    target_mins = torch.full_like(speed_actions, float(config.target_speed_min_mps))
    target_maxes = torch.tensor(
        [
        resolve_vehicle_role_override(max_overrides, spec, spec.speed_max)
            for spec in config.agent_specs()
        ],
        dtype=speed_actions.dtype,
        device=speed_actions.device,
    ).view(1, -1).expand_as(speed_actions)
    return target_mins + 0.5 * (speed_actions + 1.0) * (
        target_maxes - target_mins
    )


def evaluate(
    checkpoint_path: Optional[str],
    episodes: int,
    output_dir: Optional[str],
    greedy: bool,
    device_arg: str,
    npc_reward_version: Optional[str] = None,
    image_encoder_variant: Optional[str] = None,
    frame_stack: Optional[int] = None,
    route_score_threshold_manifest: Optional[str] = None,
    route_score_gate_enabled: Optional[bool] = None,
    route_feasibility_filter_enabled: Optional[bool] = None,
    route_feasibility_max_lateral_error_tesla: Optional[float] = None,
    route_feasibility_max_lateral_error_carlacola: Optional[float] = None,
    route_feasibility_endpoint_heading_error: Optional[float] = None,
    route_feasibility_max_heading_error: Optional[float] = None,
    route_feasibility_min_progress: Optional[float] = None,
    route_invalid_ref_center_fallback: Optional[bool] = None,
    route_center_deviation_penalty_weight: Optional[float] = None,
    router_launch_turn_penalty_weight: Optional[float] = None,
    router_anchor_deviation_penalty_weight: Optional[float] = None,
    router_anchor_deviation_launch_multiplier: Optional[float] = None,
    planner_steer_mode: Optional[str] = None,
    planner_residual_steer_span: Optional[float] = None,
    planner_launch_steer_limit: Optional[float] = None,
    planner_launch_steer_limit_speed: Optional[float] = None,
    selected_steer_feedforward_weight: Optional[float] = None,
    vehicle_dynamics_source: Optional[str] = None,
    vehicle_dynamics_manifest: Optional[str] = None,
    evaluation_vehicle_blueprint: Optional[str] = None,
    evaluation_agent_blueprints: Optional[Sequence[Tuple[str, str]]] = None,
    eval_start_jitter_enabled: bool = False,
    eval_start_jitter_longitudinal_m: float = 0.0,
    eval_start_jitter_lateral_m: float = 0.0,
    eval_start_jitter_yaw_deg: float = 0.0,
    eval_start_jitter_seed: int = 1,
    bootstrap_seed: int = 1,
    bootstrap_resamples: int = 2_000,
    collision_grid_cell_size_m: float = 5.0,
    collision_grid_x_min: float = -110.0,
    collision_grid_x_max: float = -50.0,
    collision_grid_y_min: float = -165.0,
    collision_grid_y_max: float = -100.0,
    scenario_curriculum_level: Optional[int] = None,
    scenario_curriculum_seed: Optional[int] = None,
    scenario_position_jitter_m: Optional[float] = None,
    scenario_speed_jitter_mps: Optional[float] = None,
    scenario_signal_phase_jitter_s: Optional[float] = None,
    terminate_on_collision_to_ego: bool = True,
    resume_evaluation: bool = False,
    force_eval_tesla_target_speed_mps: Optional[float] = None,
    force_eval_center_candidate: bool = False,
    target_speed_launch_compensation_enabled: Optional[bool] = None,
    target_speed_max_accel_mps2: Optional[float] = None,
    target_speed_uncapped_accel: bool = False,
    evaluation_policy: str = 'mappo',
    evaluation_max_episode_steps: int = EVALUATION_MAX_EPISODE_STEPS,
    random_strategy_seed: int = 1,
    eval_router_temperature_override: Optional[float] = None,
    ego_initial_speed_mps: Optional[float] = None,
    baseline_config: Optional[str] = None,
    ego_target_speed_mps: Optional[float] = None,
) -> None:
    from cleanrl_mappo.utils.ego_initial_speed import (
        configure_ego_initial_speed, initial_speed_record, validate_initial_speed,
    )
    from cleanrl_mappo.utils.ego_target_speed import configure_ego_target_speed, validate_target_speed
    ego_initial_speed_mps = validate_initial_speed(ego_initial_speed_mps)
    ego_target_speed_mps = validate_target_speed(ego_target_speed_mps)
    if ego_initial_speed_mps is not None and ego_target_speed_mps is not None:
        raise ValueError('Choose either Ego initial speed or Ego target speed, not both')
    evaluation_policy = normalize_evaluation_policy(evaluation_policy)
    if eval_router_temperature_override is not None:
        eval_router_temperature_override = _positive_router_temperature(eval_router_temperature_override)
    random_strategy_implementation_version = (
        RANDOM_STRATEGY_IMPLEMENTATION_VERSION
        if evaluation_policy == 'random_strategy'
        else None
    )
    optimal_strategy_implementation_version = (
        OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
        if evaluation_policy == 'optimal_strategy'
        else None
    )
    evaluation_max_episode_steps = int(evaluation_max_episode_steps)
    if evaluation_max_episode_steps < 1:
        raise ValueError('--evaluation-max-episode-steps must be positive')
    if evaluation_policy != 'mappo' and (
        force_eval_tesla_target_speed_mps is not None
        or force_eval_center_candidate
        or target_speed_launch_compensation_enabled is not None
        or target_speed_max_accel_mps2 is not None
        or target_speed_uncapped_accel
        or eval_router_temperature_override is not None
    ):
        raise ValueError(
            'MAPPO-only routing/target-speed diagnostics cannot be combined with '
            '--evaluation-policy={}'.format(evaluation_policy)
        )
    if baseline_config is not None and (evaluation_policy == 'mappo' or checkpoint_path):
        raise ValueError('--baseline-config requires a baseline policy and no checkpoint')
    resolved_checkpoint = (
        str(Path(baseline_config).resolve()) if baseline_config is not None
        else checkpoint_path or _resolve_latest_checkpoint()
    )
    requested_device = select_device(device_arg)
    device = requested_device if evaluation_policy == 'mappo' else torch.device('cpu')
    requested_per_agent_blueprints = normalize_evaluation_agent_blueprints(
        evaluation_agent_blueprints
    )
    if evaluation_vehicle_blueprint is not None and requested_per_agent_blueprints:
        raise ValueError(
            '--evaluation-vehicle-blueprint and --evaluation-agent-blueprint '
            'cannot be used together'
        )
    output_condition = dict(requested_per_agent_blueprints)
    if evaluation_vehicle_blueprint is not None:
        output_condition = {'all': str(evaluation_vehicle_blueprint).strip()}
    output_root = (
        Path(output_dir)
        if output_dir
        else _default_output_dir(
            resolved_checkpoint,
            output_condition,
            evaluation_policy,
            evaluation_max_episode_steps,
        )
    )
    if ego_initial_speed_mps is not None and output_dir is None:
        output_root = output_root.with_name(
            output_root.name + '_ego_initial_{:g}mps'.format(ego_initial_speed_mps)
        )
    if ego_target_speed_mps is not None and output_dir is None:
        output_root = output_root.with_name(
            output_root.name + '_ego_target_{:g}mps'.format(ego_target_speed_mps)
        )
    output_root.mkdir(parents=True, exist_ok=True)
    episode_csv = output_root / 'eval_episode_metrics.csv'
    summary_csv = output_root / 'eval_summary.csv'
    paper_episode_csv = output_root / 'paper_metrics.csv'
    paper_summary_csv = output_root / 'paper_metrics_summary.csv'
    jitter_config = {
        'enabled': bool(eval_start_jitter_enabled),
        'longitudinal_m': max(0.0, float(eval_start_jitter_longitudinal_m)),
        'lateral_m': max(0.0, float(eval_start_jitter_lateral_m)),
        'yaw_deg': max(0.0, float(eval_start_jitter_yaw_deg)),
        'seed': int(eval_start_jitter_seed),
    }
    _write_eval_run_config(
        output_root / 'eval_run_config.json',
        {
            'checkpoint': resolved_checkpoint,
            'output_dir': str(output_root),
            'episodes': int(episodes),
            'evaluation_policy': evaluation_policy,
            'random_strategy_seed': int(random_strategy_seed),
            'random_strategy_implementation_version': random_strategy_implementation_version,
            'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
            'evaluation_max_episode_steps': evaluation_max_episode_steps,
            'mode': 'greedy' if greedy else 'stochastic',
            'device': str(device),
            'requested_device': str(requested_device),
            'model_loaded': evaluation_policy == 'mappo',
            'eval_start_jitter': dict(jitter_config),
            'ego_initial_speed_mps': ego_initial_speed_mps,
                'ego_target_speed_mps': ego_target_speed_mps,
            'force_eval_tesla_target_speed_mps': force_eval_tesla_target_speed_mps,
            'force_eval_center_candidate': bool(force_eval_center_candidate),
            'target_speed_launch_compensation_enabled': target_speed_launch_compensation_enabled,
            'target_speed_max_accel_mps2': target_speed_max_accel_mps2,
            'target_speed_uncapped_accel': bool(target_speed_uncapped_accel),
            'terminate_on_collision_to_ego': bool(terminate_on_collision_to_ego),
            'requested_vehicle_blueprints': dict(sorted(output_condition.items())),
            'status': 'running',
        },
    )
    print(f'evaluation output dir: {output_root}')

    bootstrap_config = (
        load_baseline_config(resolved_checkpoint) if baseline_config is not None
        else load_config_from_checkpoint_path(resolved_checkpoint, device)
    )
    if target_speed_launch_compensation_enabled is not None:
        bootstrap_config.target_speed_launch_compensation_enabled = bool(
            target_speed_launch_compensation_enabled
        )
    if target_speed_uncapped_accel:
        bootstrap_config.target_speed_max_accel_mps2 = None
    elif target_speed_max_accel_mps2 is not None:
        bootstrap_config.target_speed_max_accel_mps2 = float(target_speed_max_accel_mps2)
    bootstrap_config.__post_init__()
    if scenario_curriculum_level is not None:
        bootstrap_config.scenario_curriculum_level = int(scenario_curriculum_level)
    if scenario_curriculum_seed is not None:
        bootstrap_config.scenario_curriculum_seed = int(scenario_curriculum_seed)
    if scenario_position_jitter_m is not None:
        bootstrap_config.scenario_position_jitter_m = float(scenario_position_jitter_m)
    if scenario_speed_jitter_mps is not None:
        bootstrap_config.scenario_speed_jitter_mps = float(scenario_speed_jitter_mps)
    if scenario_signal_phase_jitter_s is not None:
        bootstrap_config.scenario_signal_phase_jitter_s = float(scenario_signal_phase_jitter_s)
    if npc_reward_version is not None:
        bootstrap_config.npc_reward_version = npc_reward_version
    if image_encoder_variant is not None:
        bootstrap_config.image_encoder_variant = image_encoder_variant
    if frame_stack is not None:
        bootstrap_config.frame_stack_override = int(frame_stack)
    if route_score_threshold_manifest is not None:
        bootstrap_config.route_score_threshold_manifest = route_score_threshold_manifest
    if route_score_gate_enabled is not None:
        bootstrap_config.route_score_gate_enabled = bool(route_score_gate_enabled)
    if route_feasibility_filter_enabled is not None:
        bootstrap_config.route_feasibility_filter_enabled = bool(route_feasibility_filter_enabled)
    if route_feasibility_max_lateral_error_tesla is not None:
        bootstrap_config.route_feasibility_max_lateral_error_tesla = float(route_feasibility_max_lateral_error_tesla)
    if route_feasibility_max_lateral_error_carlacola is not None:
        bootstrap_config.route_feasibility_max_lateral_error_carlacola = float(route_feasibility_max_lateral_error_carlacola)
    if route_feasibility_endpoint_heading_error is not None:
        bootstrap_config.route_feasibility_endpoint_heading_error = float(route_feasibility_endpoint_heading_error)
    if route_feasibility_max_heading_error is not None:
        bootstrap_config.route_feasibility_max_heading_error = float(route_feasibility_max_heading_error)
    if route_feasibility_min_progress is not None:
        bootstrap_config.route_feasibility_min_progress = float(route_feasibility_min_progress)
    if route_invalid_ref_center_fallback is not None:
        bootstrap_config.route_invalid_ref_center_fallback = bool(route_invalid_ref_center_fallback)
    if route_center_deviation_penalty_weight is not None:
        bootstrap_config.route_center_deviation_penalty_weight = float(route_center_deviation_penalty_weight)
    if router_launch_turn_penalty_weight is not None:
        bootstrap_config.router_launch_turn_penalty_weight = float(router_launch_turn_penalty_weight)
    if router_anchor_deviation_penalty_weight is not None:
        bootstrap_config.router_anchor_deviation_penalty_weight = float(router_anchor_deviation_penalty_weight)
    if router_anchor_deviation_launch_multiplier is not None:
        bootstrap_config.router_anchor_deviation_launch_multiplier = float(router_anchor_deviation_launch_multiplier)
    if planner_steer_mode is not None:
        bootstrap_config.planner_steer_mode = planner_steer_mode
    if planner_residual_steer_span is not None:
        bootstrap_config.planner_residual_steer_span = float(planner_residual_steer_span)
    if planner_launch_steer_limit is not None:
        bootstrap_config.planner_launch_steer_limit = float(planner_launch_steer_limit)
    if planner_launch_steer_limit_speed is not None:
        bootstrap_config.planner_launch_steer_limit_speed = float(planner_launch_steer_limit_speed)
    if selected_steer_feedforward_weight is not None:
        bootstrap_config.selected_steer_feedforward_weight = float(selected_steer_feedforward_weight)
    if vehicle_dynamics_source is not None:
        bootstrap_config.vehicle_dynamics_source = vehicle_dynamics_source
    if vehicle_dynamics_manifest is not None:
        bootstrap_config.vehicle_dynamics_manifest = vehicle_dynamics_manifest
    evaluation_vehicle_blueprints = _resolve_evaluation_vehicle_blueprints(
        bootstrap_config,
        evaluation_vehicle_blueprint,
        evaluation_agent_blueprints,
    )
    vehicle_dynamics_manifest_sha256: Optional[str] = None
    critic_dynamics_manifest_sha256: Optional[str] = None
    effective_critic_dynamics_manifest = (
        bootstrap_config.critic_dynamics_manifest
        or bootstrap_config.vehicle_dynamics_manifest
    )
    if evaluation_vehicle_blueprints:
        if bootstrap_config.vehicle_dynamics_source != 'carla_calibrated':
            raise ValueError(
                'per-agent vehicle evaluation requires '
                "vehicle_dynamics_source='carla_calibrated'; got {!r}".format(
                    bootstrap_config.vehicle_dynamics_source
                )
            )
        vehicle_dynamics_manifest_sha256 = _require_vehicle_manifest_coverage(
            bootstrap_config.vehicle_dynamics_manifest,
            evaluation_vehicle_blueprints,
            label='online vehicle dynamics manifest',
        )
        if bootstrap_config.offline_critic_mode == 'shared_ppo':
            critic_dynamics_manifest_sha256 = _require_vehicle_manifest_coverage(
                effective_critic_dynamics_manifest,
                evaluation_vehicle_blueprints,
                label='shared critic dynamics manifest',
            )
        # The per-agent mapping is evaluation-only and deliberately stays out of
        # MAPPOConfig/checkpoint serialization.  Clear episode-level training
        # pools so unlisted agents retain their scenario blueprint.
        bootstrap_config.training_vehicle_blueprints = []
        bootstrap_config.held_out_vehicle_blueprints = []
        setattr(
            bootstrap_config,
            '_evaluation_vehicle_blueprints_by_agent',
            dict(evaluation_vehicle_blueprints),
        )
    bootstrap_config.__post_init__()
    optimal_strategy_target_speeds_kmh = (
        _optimal_strategy_target_speeds_kmh(
            bootstrap_config, evaluation_policy, ego_target_speed_mps,
        )
        if evaluation_policy in ('optimal_strategy', 'conservative_os')
        else {}
    )
    print(
        'effective checkpoint config: env_id={} frame_stack={} image_encoder_variant={} '
        'resnet_online_mode={} share_frozen_resnet_backbone={} '
        'frozen_resnet_feature_cache={} offline_critic_mode={} route_control_mode={} '
        'route_feasibility_filter_enabled={}'.format(
            bootstrap_config.env_id,
            bootstrap_config.frame_stack,
            bootstrap_config.image_encoder_variant,
            bootstrap_config.resnet_online_mode,
            bootstrap_config.share_frozen_resnet_backbone,
            bootstrap_config.frozen_resnet_feature_cache,
            bootstrap_config.offline_critic_mode,
            bootstrap_config.route_control_mode,
            bootstrap_config.route_feasibility_filter_enabled,
        )
    )
    print(
        'evaluation protocol: policy={} episodes={} mode={} max_steps={} '
        'terminate_on_collision_to_ego={} start_jitter={} resume_evaluation={}'.format(
            evaluation_policy,
            int(episodes),
            'greedy' if greedy else 'stochastic',
            evaluation_max_episode_steps,
            bool(terminate_on_collision_to_ego),
            bool(jitter_config['enabled']),
            bool(resume_evaluation),
        )
    )
    if optimal_strategy_target_speeds_kmh:
        print(
            'optimal-strategy target speeds: {}'.format(
                ', '.join(
                    '{}={:.3f}km/h'.format(agent_id, target_speed_kmh)
                    for agent_id, target_speed_kmh in sorted(
                        optimal_strategy_target_speeds_kmh.items()
                    )
                )
            )
        )
    if evaluation_vehicle_blueprints:
        print(
            'evaluation vehicle overrides: {}'.format(
                ', '.join(
                    '{}={}'.format(agent_id, blueprint)
                    for agent_id, blueprint in sorted(
                        evaluation_vehicle_blueprints.items()
                    )
                )
            )
        )
    if force_eval_tesla_target_speed_mps is not None:
        print(
            'evaluation-only Tesla target-speed override: {:.3f} m/s '
            '(Router and steering unchanged)'.format(
                float(force_eval_tesla_target_speed_mps)
            )
        )
    if force_eval_center_candidate:
        print(
            'evaluation-only center-candidate execution enabled: Router scores and '
            'normal selections remain available in diagnostics'
        )
    evaluation_state_path = output_root / 'evaluation_recovery_state.pkl'
    evaluation_state_tmp_path = evaluation_state_path.with_suffix(
        evaluation_state_path.suffix + '.tmp'
    )
    expected_state_signature = _evaluation_state_signature(
        resolved_checkpoint,
        bootstrap_config.controlled_agents,
        greedy,
        terminate_on_collision_to_ego,
        jitter_config,
        evaluation_policy,
        random_strategy_seed,
        force_eval_tesla_target_speed_mps,
        force_eval_center_candidate,
        evaluation_vehicle_blueprints,
        vehicle_dynamics_manifest_sha256,
        critic_dynamics_manifest_sha256,
        bootstrap_config.target_speed_launch_compensation_enabled,
        evaluation_max_episode_steps,
        bootstrap_config.target_speed_max_accel_mps2,
        optimal_strategy_target_speeds_kmh,
    )
    if ego_initial_speed_mps is not None:
        expected_state_signature['ego_initial_speed_mps'] = ego_initial_speed_mps
    if ego_target_speed_mps is not None:
        expected_state_signature['ego_target_speed_mps'] = ego_target_speed_mps
    recovery_state: Optional[Dict[str, Any]] = None
    if evaluation_policy == 'conservative_os':
        from dataclasses import asdict
        expected_state_signature['conservative_os_implementation_version'] = CONSERVATIVE_OS_IMPLEMENTATION_VERSION
        expected_state_signature['conservative_os_settings'] = asdict(ConservativeOSSettings())
    if resume_evaluation and evaluation_state_path.is_file():
        recovery_state = _load_evaluation_state(evaluation_state_path)
        if recovery_state.get('signature') != expected_state_signature:
            raise ValueError(
                'Evaluation recovery state does not match the checkpoint or evaluation '
                'protocol: {}'.format(evaluation_state_path)
            )
    elif resume_evaluation:
        print('No completed evaluation episode was persisted; restarting from episode 0.')
    else:
        for stale_state_path in (evaluation_state_path, evaluation_state_tmp_path):
            try:
                stale_state_path.unlink()
            except FileNotFoundError:
                pass

    completed_episodes = (
        len(recovery_state.get('episode_rows', [])) if recovery_state is not None else 0
    )
    if completed_episodes > int(episodes):
        raise ValueError(
            'Evaluation recovery state contains {} completed episodes, but --episodes={}'.format(
                completed_episodes,
                episodes,
            )
        )
    _write_eval_run_config(
        output_root / 'eval_run_config.json',
        {
            'checkpoint': resolved_checkpoint,
            'output_dir': str(output_root),
            'episodes': int(episodes),
            'episodes_completed': completed_episodes,
            'evaluation_policy': evaluation_policy,
            'random_strategy_seed': int(random_strategy_seed),
            'random_strategy_implementation_version': random_strategy_implementation_version,
            'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
            'optimal_strategy_target_speeds_kmh': dict(
                sorted(optimal_strategy_target_speeds_kmh.items())
            ),
            'evaluation_max_episode_steps': evaluation_max_episode_steps,
            'mode': 'greedy' if greedy else 'stochastic',
            'device': str(device),
            'requested_device': str(requested_device),
            'model_loaded': evaluation_policy == 'mappo',
            'eval_start_jitter': dict(jitter_config),
            'force_eval_tesla_target_speed_mps': force_eval_tesla_target_speed_mps,
            'force_eval_center_candidate': bool(force_eval_center_candidate),
            'target_speed_executor': _target_speed_executor_payload(bootstrap_config),
            'terminate_on_collision_to_ego': bool(terminate_on_collision_to_ego),
            'resume_evaluation': bool(resume_evaluation),
            'ego_initial_speed_mps': ego_initial_speed_mps,
                'ego_target_speed_mps': ego_target_speed_mps,
            'requested_vehicle_blueprints': dict(
                sorted(evaluation_vehicle_blueprints.items())
            ),
            'vehicle_dynamics_manifest': bootstrap_config.vehicle_dynamics_manifest,
            'vehicle_dynamics_manifest_sha256': vehicle_dynamics_manifest_sha256,
            'critic_dynamics_manifest': effective_critic_dynamics_manifest,
            'critic_dynamics_manifest_sha256': critic_dynamics_manifest_sha256,
            'status': 'running',
        },
    )
    if recovery_state is not None:
        _restore_rng_state(recovery_state.get('rng_state', {}))
    env = TJunctionAdapter(bootstrap_config)
    try:
        _set_eval_collision_termination(env, terminate_on_collision_to_ego)
        _set_environment_episode_counter(env, completed_episodes)
        raw_env = getattr(env, 'env', None)
        if raw_env is not None:
            raw_env._p95_tte_enabled = tracking_error_applicable(bootstrap_config, evaluation_policy)
        configure_ego_initial_speed(raw_env, bootstrap_config.ego_agent_id, ego_initial_speed_mps)
        jitter_setter = getattr(raw_env, 'configure_eval_start_jitter', None)
        if callable(jitter_setter):
            jitter_setter(**jitter_config)
        elif jitter_config['enabled']:
            raise RuntimeError(
                'eval start jitter was requested, but the environment does not support configure_eval_start_jitter().'
            )
        env.configure_evaluation_policy(evaluation_policy)
        if evaluation_policy == 'mappo' and _uses_backend_route_follower(bootstrap_config):
            env.apply_route_control_mode_override()
        initial_obs_dict, initial_meta = env.reset()
        configure_ego_target_speed(raw_env, bootstrap_config.ego_agent_id, ego_target_speed_mps)
        _set_evaluation_episode_limit(env, evaluation_max_episode_steps)
        actual_vehicle_blueprints = _active_vehicle_blueprints(
            env,
            bootstrap_config.controlled_agents,
        )
        mismatched_vehicle_blueprints = {
            agent_id: {
                'requested': requested_blueprint,
                'actual': actual_vehicle_blueprints.get(agent_id),
            }
            for agent_id, requested_blueprint in evaluation_vehicle_blueprints.items()
            if actual_vehicle_blueprints.get(agent_id) != requested_blueprint
        }
        if mismatched_vehicle_blueprints:
            raise RuntimeError(
                'CARLA spawned vehicle blueprints do not match the evaluation '
                'request: {}'.format(mismatched_vehicle_blueprints)
            )
        resolved_evaluation_agent_specs = _serialize_evaluation_agent_specs(
            bootstrap_config
        )
        _write_eval_run_config(
            output_root / 'eval_run_config.json',
            {
                'checkpoint': resolved_checkpoint,
                'output_dir': str(output_root),
                'episodes': int(episodes),
                'episodes_completed': completed_episodes,
                'evaluation_policy': evaluation_policy,
                'random_strategy_seed': int(random_strategy_seed),
                'random_strategy_implementation_version': random_strategy_implementation_version,
                'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
                'optimal_strategy_target_speeds_kmh': dict(
                    sorted(optimal_strategy_target_speeds_kmh.items())
                ),
                'evaluation_max_episode_steps': evaluation_max_episode_steps,
                'mode': 'greedy' if greedy else 'stochastic',
                'device': str(device),
                'requested_device': str(requested_device),
                'model_loaded': evaluation_policy == 'mappo',
                'eval_start_jitter': dict(jitter_config),
                'force_eval_tesla_target_speed_mps': force_eval_tesla_target_speed_mps,
                'force_eval_center_candidate': bool(force_eval_center_candidate),
                'target_speed_executor': _target_speed_executor_payload(bootstrap_config),
                'terminate_on_collision_to_ego': bool(terminate_on_collision_to_ego),
                'resume_evaluation': bool(resume_evaluation),
                'ego_initial_speed_mps': ego_initial_speed_mps,
                'ego_target_speed_mps': ego_target_speed_mps,
                'requested_vehicle_blueprints': dict(
                    sorted(evaluation_vehicle_blueprints.items())
                ),
                'actual_vehicle_blueprints': dict(
                    sorted(actual_vehicle_blueprints.items())
                ),
                'resolved_agent_specs': resolved_evaluation_agent_specs,
                'resolved_vehicle_role_controls': _resolved_vehicle_role_controls(bootstrap_config),
                'vehicle_dynamics_manifest': bootstrap_config.vehicle_dynamics_manifest,
                'vehicle_dynamics_manifest_sha256': vehicle_dynamics_manifest_sha256,
                'critic_dynamics_manifest': effective_critic_dynamics_manifest,
                'critic_dynamics_manifest_sha256': critic_dynamics_manifest_sha256,
                'status': 'running',
            },
        )
        jitter_getter = getattr(raw_env, 'eval_start_jitter_config', None)
        if callable(jitter_getter):
            runtime_jitter_config = jitter_getter()
            if runtime_jitter_config != jitter_config:
                raise RuntimeError(
                    'Evaluation start jitter changed during env.reset(): requested={}, '
                    'runtime={}'.format(jitter_config, runtime_jitter_config)
                )
        controlled_agents = list(bootstrap_config.controlled_agents)
        model: Optional[MAPPOPolicyValueNet]
        if evaluation_policy == 'mappo':
            actor_obs = _stack_agent_tensors(initial_obs_dict, controlled_agents, device)
            critic_obs = _stack_agent_tensors(initial_meta['critic_obs'], controlled_agents, device)
            actor_images = None if initial_meta.get('image_obs') is None else _stack_agent_tensors(initial_meta['image_obs'], controlled_agents, device)
            image_channels = 0 if actor_images is None else int(actor_images.shape[2])
            image_height = 0 if actor_images is None else int(actor_images.shape[3])
            image_width = 0 if actor_images is None else int(actor_images.shape[4])
            model, config = load_model_and_config(
                checkpoint_path=resolved_checkpoint,
                actor_obs_dim=actor_obs.shape[-1],
                critic_obs_dim=critic_obs.shape[-1],
                image_channels=image_channels,
                image_height=image_height,
                image_width=image_width,
                device=device,
            )
            _sync_runtime_config_from_bootstrap(config, bootstrap_config)
        else:
            model = None
            config = bootstrap_config
        if npc_reward_version is not None:
            config.npc_reward_version = npc_reward_version
        if image_encoder_variant is not None:
            config.image_encoder_variant = image_encoder_variant
        if frame_stack is not None:
            config.frame_stack_override = int(frame_stack)
        if route_score_threshold_manifest is not None:
            config.route_score_threshold_manifest = route_score_threshold_manifest
        if route_score_gate_enabled is not None:
            config.route_score_gate_enabled = bool(route_score_gate_enabled)
        if route_feasibility_filter_enabled is not None:
            config.route_feasibility_filter_enabled = bool(route_feasibility_filter_enabled)
        if route_feasibility_max_lateral_error_tesla is not None:
            config.route_feasibility_max_lateral_error_tesla = float(route_feasibility_max_lateral_error_tesla)
        if route_feasibility_max_lateral_error_carlacola is not None:
            config.route_feasibility_max_lateral_error_carlacola = float(route_feasibility_max_lateral_error_carlacola)
        if route_feasibility_endpoint_heading_error is not None:
            config.route_feasibility_endpoint_heading_error = float(route_feasibility_endpoint_heading_error)
        if route_feasibility_max_heading_error is not None:
            config.route_feasibility_max_heading_error = float(route_feasibility_max_heading_error)
        if route_feasibility_min_progress is not None:
            config.route_feasibility_min_progress = float(route_feasibility_min_progress)
        if route_invalid_ref_center_fallback is not None:
            config.route_invalid_ref_center_fallback = bool(route_invalid_ref_center_fallback)
        if route_center_deviation_penalty_weight is not None:
            config.route_center_deviation_penalty_weight = float(route_center_deviation_penalty_weight)
        if router_launch_turn_penalty_weight is not None:
            config.router_launch_turn_penalty_weight = float(router_launch_turn_penalty_weight)
        if router_anchor_deviation_penalty_weight is not None:
            config.router_anchor_deviation_penalty_weight = float(router_anchor_deviation_penalty_weight)
        if router_anchor_deviation_launch_multiplier is not None:
            config.router_anchor_deviation_launch_multiplier = float(router_anchor_deviation_launch_multiplier)
        if planner_steer_mode is not None:
            config.planner_steer_mode = planner_steer_mode
        if planner_residual_steer_span is not None:
            config.planner_residual_steer_span = float(planner_residual_steer_span)
        if planner_launch_steer_limit is not None:
            config.planner_launch_steer_limit = float(planner_launch_steer_limit)
        if planner_launch_steer_limit_speed is not None:
            config.planner_launch_steer_limit_speed = float(planner_launch_steer_limit_speed)
        if selected_steer_feedforward_weight is not None:
            config.selected_steer_feedforward_weight = float(selected_steer_feedforward_weight)
        if vehicle_dynamics_source is not None:
            config.vehicle_dynamics_source = vehicle_dynamics_source
        if vehicle_dynamics_manifest is not None:
            config.vehicle_dynamics_manifest = vehicle_dynamics_manifest
        config.__post_init__()
        env.config = config
        env.controlled_agents = list(config.controlled_agents)
        if hasattr(env, 'agent_specs'):
            env.agent_specs = {spec.agent_id: spec for spec in config.agent_specs()}
        if hasattr(env, '_build_family_vocab'):
            env._family_vocab = env._build_family_vocab()
        if hasattr(env, '_max_env_steps'):
            env._max_env_steps = config.max_episode_steps
        _set_evaluation_episode_limit(env, evaluation_max_episode_steps)
        if evaluation_policy == 'mappo' and _uses_backend_route_follower(config):
            env.apply_route_control_mode_override()
        if evaluation_policy == 'mappo':
            _print_target_speed_sanity(config)

        generator: Optional[RouteAwareCandidateGenerator] = None
        router: Optional[RouteAwareDynamicsRouter] = None
        eval_router_temperature: Optional[float] = None
        visual_feature_cache: Optional[FrozenVisualFeatureCache] = None
        if evaluation_policy == 'mappo':
            planner_residual_steer_span = (
                config.rl_steer_residual_span
                if _uses_backend_route_follower(config)
                else config.planner_residual_steer_span
            )
            candidate_base_target_speed, candidate_base_target_speed_overrides = _candidate_speed_base_settings(config)
            generator = RouteAwareCandidateGenerator(
                agent_specs=config.agent_specs(),
                num_candidates=config.num_candidates,
                horizon=config.candidate_horizon,
                dt=config.fixed_delta_seconds,
                steer_offset_span=config.steer_offset_span,
                speed_offset_span=config.speed_offset_span,
                base_target_speed=candidate_base_target_speed,
                low_speed_threshold=config.low_speed_threshold,
                min_lookahead_distance=config.min_lookahead_distance,
                max_lookahead_distance=config.max_lookahead_distance,
                mix_speed_start=config.mix_speed_start,
                mix_speed_full=config.mix_speed_full,
                mix_dist_start=config.mix_dist_start,
                mix_dist_full=config.mix_dist_full,
                los_guard_max=config.los_guard_max,
                device=device,
                planner_anchor_mix=config.planner_anchor_mix,
                planner_steer_mode=config.planner_steer_mode,
                planner_residual_steer_span=planner_residual_steer_span,
                planner_launch_steer_limit=config.planner_launch_steer_limit,
                planner_launch_steer_limit_speed=config.planner_launch_steer_limit_speed,
                selected_steer_feedforward_weight=config.selected_steer_feedforward_weight,
                base_target_speed_overrides=candidate_base_target_speed_overrides,
                route_tracking_min_lookahead=config.route_tracking_min_lookahead,
                route_tracking_speed_lookahead_gain=config.route_tracking_speed_lookahead_gain,
                route_tracking_fallback_to_planner=config.route_tracking_fallback_to_planner,
                route_candidate_in_loop=config.route_candidate_in_loop,
                route_control_mode=config.route_control_mode,
                speed_residual_span=config.rl_speed_residual_span,
                target_speed_min_mps=config.target_speed_min_mps,
                target_speed_max_overrides=config.target_speed_max_overrides(),
                target_speed_max_accel_mps2=config.target_speed_max_accel_mps2,
            )
            generator.reset_anchor_state()
            router = RouteAwareDynamicsRouter(config=config, device=device)
            eval_router_temperature = _resolve_eval_router_temperature(config, eval_router_temperature_override)
            print('evaluation candidate sampling temperature: {}'.format(eval_router_temperature))
            visual_feature_cache = (
                FrozenVisualFeatureCache(model)
                if config.frozen_resnet_feature_cache and model is not None
                else None
            )

        episode_rows: List[Dict[str, Any]] = (
            list(recovery_state.get('episode_rows', [])) if recovery_state is not None else []
        )
        paper_rows: List[Dict[str, Any]] = (
            list(recovery_state.get('paper_rows', [])) if recovery_state is not None else []
        )
        trajectory_signatures: List[np.ndarray] = (
            list(recovery_state.get('trajectory_signatures', []))
            if recovery_state is not None
            else []
        )
        valid_collision_points: List[Tuple[float, float]] = (
            list(recovery_state.get('valid_collision_points', []))
            if recovery_state is not None
            else []
        )
        valid_collision_geometries: List[str] = (
            list(recovery_state.get('valid_collision_geometries', []))
            if recovery_state is not None
            else []
        )
        observed_collision_types = (
            set(recovery_state.get('observed_collision_types', []))
            if recovery_state is not None
            else set()
        )
        agent_stats: Dict[str, Dict[str, List[float]]] = {
            agent_id: {
                'reward': [],
                'collision_to_ego': [],
                'collision_any': [],
                'goal': [],
                'mean_speed': [],
                'max_speed_mps': [],
                'time_to_2mps_s': [],
                'time_to_4mps_s': [],
                'actor_speed_action': [],
                'selected_speed_action': [],
                'selected_target_speed_mps': [],
                'target_speed_error_mps': [],
                'acceleration_command_mps2': [],
                'raw_target_speed_forward': [],
                'final_target_speed_forward': [],
                'launch_compensation_active': [],
                'launch_throttle_min': [],
                'policy_input_speed_mps': [],
                'commanded_forward': [],
                'applied_throttle': [],
                'applied_brake': [],
                'mean_distance_to_ego': [],
                'min_distance_to_ego_m': [],
                'steps_to_first_collision': [],
                'steps_to_first_collision_all': [],
                'offroad_events': [],
                'otherlane_events': [],
                'route_score': [],
                'risk_route_score': [],
                'all_blocked': [],
                'blocked_candidate_rate': [],
                'safe_count_mean': [],
                'router_center_disagreement_rate': [],
                'lateral_deviation_rmse': [],
                'road_consistent_behavior_ratio': [],
                'road_completion': [],
                'ttfc_any_s': [],
                'ttg_s': [],
            }
            for agent_id in config.controlled_agents
        }
        spec_lookup = {spec.agent_id: spec for spec in config.agent_specs()}
        metric_actor_ids = [config.ego_agent_id] + list(config.controlled_agents)
        ego_stats: Dict[str, List[float]] = {
            'mean_speed': [],
            'min_speed': [],
            'low_speed_rate': [],
            'performance_drop': [],
            'collision_any': [],
            'offroad_events': [],
            'otherlane_events': [],
            'goal': [],
        }
        optimal_strategy_agents: Optional[Dict[str, Any]] = None
        conservative_controller = None

        if recovery_state is not None:
            recovered_agent_stats = recovery_state.get('agent_stats', {})
            recovered_ego_stats = recovery_state.get('ego_stats', {})
            if set(recovered_agent_stats) != set(config.controlled_agents):
                raise ValueError('Evaluation recovery state has incompatible controlled agents.')
            agent_stats = recovered_agent_stats
            ego_stats = recovered_ego_stats
            if len(paper_rows) != len(episode_rows):
                raise ValueError('Evaluation recovery state has inconsistent episode tables.')
            # Model reconstruction may consume Torch RNG state; restore just
            # that stream after loading while preserving any environment RNG
            # consumption from the resumed episode reset.
            _restore_torch_rng_state(recovery_state.get('rng_state', {}))
            print(
                'Resuming evaluation from completed episode {}/{}.'.format(
                    len(episode_rows),
                    episodes,
                )
            )

        start_episode = len(episode_rows)
        for episode in range(start_episode, episodes):
            if episode == start_episode:
                obs_dict, meta = initial_obs_dict, initial_meta
            else:
                obs_dict, meta = env.reset()
                _set_evaluation_episode_limit(env, evaluation_max_episode_steps)
            episode_initial_speed = initial_speed_record(
                raw_env, config.ego_agent_id, ego_initial_speed_mps,
            )
            episode_initial_speed.update(configure_ego_target_speed(
                raw_env, config.ego_agent_id, ego_target_speed_mps,
            ))
            if evaluation_policy in ('optimal_strategy', 'conservative_os'):
                # CARLA recreates the actor objects on every reset, so the
                # AMACollision BasicAgents must be rebuilt per episode.  The
                # endpoint is copied from the current environment unchanged.
                optimal_strategy_agents = _build_optimal_strategy_agents(
                    raw_env,
                    config.controlled_agents,
                    optimal_strategy_target_speeds_kmh,
                )
                if evaluation_policy == 'conservative_os':
                    conservative_controller = ConservativeOS(
                        raw_env, optimal_strategy_agents, optimal_strategy_target_speeds_kmh,
                        output_root, episode,
                    )
            if generator is not None:
                generator.reset_anchor_state()
            episode_t_max = int(getattr(env, '_max_env_steps', config.max_episode_steps))
            total_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in config.controlled_agents}
            actor_total_rewards: Dict[str, float] = {actor_id: 0.0 for actor_id in metric_actor_ids}
            collision_to_ego_flag = {agent_id: 0.0 for agent_id in config.controlled_agents}
            collision_any_flag = {agent_id: 0.0 for agent_id in config.controlled_agents}
            goal_flag = {agent_id: 0.0 for agent_id in config.controlled_agents}
            route_score_trace = {agent_id: [] for agent_id in config.controlled_agents}
            risk_route_score_trace = {agent_id: [] for agent_id in config.controlled_agents}
            all_blocked_trace = {agent_id: [] for agent_id in config.controlled_agents}
            blocked_candidate_rate_trace = {agent_id: [] for agent_id in config.controlled_agents}
            safe_count_trace = {agent_id: [] for agent_id in config.controlled_agents}
            infeasible_candidate_rate_trace = {agent_id: [] for agent_id in config.controlled_agents}
            selected_candidate_feasible_trace = {agent_id: [] for agent_id in config.controlled_agents}
            router_center_disagreement_trace = {agent_id: [] for agent_id in config.controlled_agents}
            speed_trace = {agent_id: [] for agent_id in config.controlled_agents}
            actor_speed_action_trace = {agent_id: [] for agent_id in config.controlled_agents}
            selected_speed_action_trace = {agent_id: [] for agent_id in config.controlled_agents}
            selected_target_speed_trace = {agent_id: [] for agent_id in config.controlled_agents}
            target_speed_error_trace = {agent_id: [] for agent_id in config.controlled_agents}
            current_speed_trace = {agent_id: [] for agent_id in config.controlled_agents}
            speed_gain_trace = {agent_id: [] for agent_id in config.controlled_agents}
            vehicle_a_max_trace = {agent_id: [] for agent_id in config.controlled_agents}
            configured_accel_cap_trace = {agent_id: [] for agent_id in config.controlled_agents}
            effective_accel_limit_trace = {agent_id: [] for agent_id in config.controlled_agents}
            acceleration_command_trace = {agent_id: [] for agent_id in config.controlled_agents}
            raw_target_speed_forward_trace = {agent_id: [] for agent_id in config.controlled_agents}
            final_target_speed_forward_trace = {agent_id: [] for agent_id in config.controlled_agents}
            launch_compensation_active_trace = {agent_id: [] for agent_id in config.controlled_agents}
            launch_throttle_min_trace = {agent_id: [] for agent_id in config.controlled_agents}
            policy_input_speed_trace = {agent_id: [] for agent_id in config.controlled_agents}
            commanded_forward_trace = {agent_id: [] for agent_id in config.controlled_agents}
            applied_throttle_trace = {agent_id: [] for agent_id in config.controlled_agents}
            applied_brake_trace = {agent_id: [] for agent_id in config.controlled_agents}
            distance_trace = {agent_id: [] for agent_id in config.controlled_agents}
            position_trace = {agent_id: [] for agent_id in config.controlled_agents}
            lateral_distance_trace: Dict[str, List[float]] = {actor_id: [] for actor_id in metric_actor_ids}
            road_consistency_trace: Dict[str, List[float]] = {actor_id: [] for actor_id in metric_actor_ids}
            road_consistency_total_count: Dict[str, int] = {actor_id: 0 for actor_id in metric_actor_ids}
            first_any_collision_step: Dict[str, Optional[int]] = {actor_id: None for actor_id in metric_actor_ids}
            actor_goal_step: Dict[str, Optional[int]] = {actor_id: None for actor_id in metric_actor_ids}
            offroad_count = {agent_id: 0.0 for agent_id in config.controlled_agents}
            otherlane_count = {agent_id: 0.0 for agent_id in config.controlled_agents}
            red_light_motion_count = {agent_id: 0.0 for agent_id in config.controlled_agents}
            min_ttc = {agent_id: 30.0 for agent_id in config.controlled_agents}
            steps_to_first_collision = {agent_id: 0 for agent_id in config.controlled_agents}
            active_agents = {agent_id: True for agent_id in config.controlled_agents}
            active_steps = {agent_id: 0 for agent_id in config.controlled_agents}
            time_to_speed_threshold_step = {
                agent_id: {2.0: None, 4.0: None}
                for agent_id in config.controlled_agents
            }
            ego_speed_trace: List[float] = []
            ego_yaw_trace: List[float] = []
            ego_offroad_count = 0.0
            ego_otherlane_count = 0.0
            ego_collision_any_flag = 0.0
            ego_sensor_collision_step: Optional[int] = None
            ego_controlled_npc_collision_flag = 0.0
            ego_controlled_npc_collision_step: Optional[int] = None
            ego_goal_flag = 0.0
            ego_goal_step: Optional[int] = None
            valid_collision_step: Optional[int] = None
            control_records: List[Dict[str, Tuple[float, float]]] = []
            final_agent_infos: Dict[str, Dict[str, Any]] = {agent_id: {} for agent_id in config.controlled_agents}
            final_ego_info: Dict[str, Any] = {}
            episode_scenario_instance: Dict[str, Any] = {}
            done = False
            step_count = 0
            episode_visual_features = None
            recurrent_enabled = model is not None and callable(
                getattr(model, 'get_action_and_value_recurrent', None)
            )
            actor_state = model.initial_actor_state(1, device) if recurrent_enabled else None
            critic_state = model.initial_critic_state(1, device) if recurrent_enabled else None
            actor_reset_mask = torch.zeros(1, len(config.controlled_agents), device=device)
            critic_reset_mask = torch.zeros(1, device=device)
            if visual_feature_cache is not None:
                visual_feature_cache.clear()
            tte = EpisodeTrackingError(config.controlled_agents, enabled=tracking_error_applicable(config, evaluation_policy))
            tte_source_infos = {
                agent: dict(getattr(raw_env, '_prev_measurement', {}).get(agent, {}) or {})
                for agent in config.controlled_agents
            }
            while not done:
                state_tensor = _stack_agent_tensors(meta['state_dict'], config.controlled_agents, device)
                routing = None
                execution_routing = None
                if evaluation_policy == 'mappo':
                    if model is None or generator is None or router is None:
                        raise RuntimeError('MAPPO evaluation components were not initialized')
                    actor_obs = _stack_agent_tensors(obs_dict, config.controlled_agents, device)
                    critic_obs = _stack_agent_tensors(meta['critic_obs'], config.controlled_agents, device)
                    actor_images = None if meta.get('image_obs') is None else _stack_agent_tensors(meta['image_obs'], config.controlled_agents, device)
                    if visual_feature_cache is not None and episode_visual_features is None:
                        if actor_images is None:
                            raise RuntimeError("Frozen ResNet feature cache requires image observations")
                        episode_visual_features = visual_feature_cache.initialize(actor_images)
                    critic_motion_tensor = _stack_agent_tensors(
                        meta['critic_motion_dict'], config.controlled_agents, device
                    )
                    planner_refs = _stack_planner_refs(meta.get('planner_ref_dict', {}), config.controlled_agents, device)
                    with torch.no_grad():
                        if greedy:
                            if recurrent_enabled:
                                actions, _, _, _, mean_actions, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(actor_obs, critic_obs, actor_state, critic_state, actor_reset_mask, critic_reset_mask, actor_image_obs=(None if episode_visual_features is not None else actor_images), critic_image_obs=(None if episode_visual_features is not None else actor_images), visual_features=episode_visual_features)
                            else:
                                actions, _, _, _, mean_actions, _ = model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=(None if episode_visual_features is not None else actor_images), critic_image_obs=(None if episode_visual_features is not None else actor_images), visual_features=episode_visual_features)
                            actions = model.squash_action(mean_actions)
                        else:
                            if recurrent_enabled:
                                actions, _, _, _, _, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(actor_obs, critic_obs, actor_state, critic_state, actor_reset_mask, critic_reset_mask, actor_image_obs=(None if episode_visual_features is not None else actor_images), critic_image_obs=(None if episode_visual_features is not None else actor_images), visual_features=episode_visual_features)
                            else:
                                actions, _, _, _, _, _ = model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=(None if episode_visual_features is not None else actor_images), critic_image_obs=(None if episode_visual_features is not None else actor_images), visual_features=episode_visual_features)
                        effective_actions = build_route_effective_actions(config, state_tensor, actions, planner_refs)
                        center_backend_actions = (
                            build_backend_route_residual_actions(config, actions)
                            if _uses_backend_route_follower(config)
                            else actions
                        )
                        from cleanrl_mappo.core.module_ablation import execution_batch
                        candidate_batch = execution_batch(
                            config, generator,
                            state_tensor,
                            effective_actions,
                            planner_refs=planner_refs,
                            backend_actions=center_backend_actions,
                        )
                        routing = router.evaluate(
                            candidate_batch.candidate_obs4,
                            candidate_batch.valid_step_mask,
                            sample=not greedy and config.router_resample,
                            temperature=eval_router_temperature,
                            planner_refs=planner_refs,
                            current_states=state_tensor,
                            current_motion=critic_motion_tensor,
                            candidate_states=candidate_batch.candidate_states,
                            candidate_waypoints=candidate_batch.candidate_waypoints,
                            candidate_steers=getattr(candidate_batch, "candidate_steers", None),
                            anchor_steers=getattr(candidate_batch, "anchor_steers", None),
                            candidate_backend_actions=getattr(candidate_batch, "candidate_backend_actions", None),
                            center_backend_actions=center_backend_actions,
                            candidate_target_speeds=getattr(candidate_batch, "candidate_target_speeds", None),
                        )
                        execution_routing = _routing_for_evaluation_execution(
                            routing,
                            force_eval_center_candidate,
                        )
                        control_selection = select_routeaware_controls(
                            config,
                            generator,
                            state_tensor,
                            candidate_batch,
                            execution_routing,
                            effective_actions=effective_actions,
                            center_backend_actions=center_backend_actions,
                            planner_refs=planner_refs,
                        )
                        controls = control_selection.env_controls
                        controls = _force_eval_tesla_target_speed(
                            config,
                            state_tensor,
                            controls,
                            force_eval_tesla_target_speed_mps,
                        )
                        selected_target_speeds = _selected_target_speeds_for_diagnostics(
                            config,
                            candidate_batch,
                            execution_routing,
                            control_selection.selected_backend_actions,
                        )
                        target_speed_diagnostics = None
                        if selected_target_speeds is not None:
                            target_speed_diagnostics = target_speed_control_diagnostics(
                                config,
                                torch.clamp(state_tensor[..., 3], min=0.0),
                                selected_target_speeds,
                            )
                    selected_backend_actions = control_selection.selected_backend_actions
                else:
                    if evaluation_policy == 'random_strategy':
                        baseline_actions = [
                            random_strategy_action(
                                random_strategy_seed,
                                episode,
                                step_count,
                                agent_id,
                            )
                            for agent_id in config.controlled_agents
                        ]
                    else:
                        if optimal_strategy_agents is None:
                            raise RuntimeError(
                                'optimal_strategy BasicAgents were not initialized '
                                'for the current episode'
                            )
                        if evaluation_policy == 'conservative_os':
                            conservative_controls = conservative_controller.controls(config.ego_agent_id)
                        baseline_actions = [
                            vehicle_control_to_action(
                                conservative_controls[agent_id]
                                if evaluation_policy == 'conservative_os'
                                else optimal_strategy_agents[agent_id].run_step()
                            )
                            for agent_id in config.controlled_agents
                        ]
                    controls = torch.as_tensor(
                        np.asarray(baseline_actions),
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(0)
                    actions = controls
                    selected_backend_actions = controls
                    selected_target_speeds = None
                    target_speed_diagnostics = None

                step_control_diagnostics = {
                    agent_id: {
                        'actor_speed_action': (
                            float(actions[0, index, 0].item())
                            if evaluation_policy != 'optimal_strategy'
                            else float('nan')
                        ),
                        'selected_speed_action': (
                            float(selected_backend_actions[0, index, 0].item())
                            if evaluation_policy != 'optimal_strategy'
                            else float('nan')
                        ),
                        'selected_target_speed_mps': (
                            None
                            if selected_target_speeds is None
                            else float(selected_target_speeds[0, index].item())
                        ),
                        'target_speed_error_mps': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['target_speed_error_mps'][0, index].item())
                        ),
                        'current_speed_mps': float(state_tensor[0, index, 3].item()),
                        'speed_gain': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['speed_gain'][0, index].item())
                        ),
                        'vehicle_a_max_mps2': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['vehicle_a_max_mps2'][0, index].item())
                        ),
                        'configured_positive_accel_cap_mps2': (
                            None
                            if target_speed_diagnostics is None
                            else (
                                None
                                if not np.isfinite(float(target_speed_diagnostics['configured_positive_accel_cap_mps2'][0, index].item()))
                                else float(target_speed_diagnostics['configured_positive_accel_cap_mps2'][0, index].item())
                            )
                        ),
                        'effective_positive_accel_limit_mps2': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['effective_positive_accel_limit_mps2'][0, index].item())
                        ),
                        'target_speed_acceleration_command_mps2': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['target_speed_acceleration_command_mps2'][0, index].item())
                        ),
                        'acceleration_command_mps2': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['acceleration_command_mps2'][0, index].item())
                        ),
                        'raw_target_speed_forward': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['raw_forward'][0, index].item())
                        ),
                        'final_target_speed_forward': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['final_forward'][0, index].item())
                        ),
                        'launch_compensation_active': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['launch_compensation_active'][0, index].item())
                        ),
                        'launch_throttle_min': (
                            None
                            if target_speed_diagnostics is None
                            else float(target_speed_diagnostics['launch_throttle_min'][0, index].item())
                        ),
                        'policy_input_speed_mps': float(state_tensor[0, index, 3].item()),
                        'commanded_forward': float(controls[0, index, 0].item()),
                    }
                    for index, agent_id in enumerate(config.controlled_agents)
                }
                action_dict = {agent_id: controls[0, index].detach().cpu().numpy().astype(np.float32) for index, agent_id in enumerate(config.controlled_agents)}
                tte_references = (
                    capture_selected_references(
                        candidate_batch, execution_routing, config.controlled_agents,
                        tte_source_infos, state_tensor, active_agents, generator.dt,
                    ) if tte.enabled else None
                )
                obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict, extras = env.step(action_dict)
                if tte_references is not None:
                    tte.record(tte_references, info_dict)
                tte_source_infos = info_dict
                meta = {
                    'critic_obs': extras.critic_obs,
                    'state_dict': extras.state_dict,
                    'critic_motion_dict': extras.critic_motion_dict,
                    'image_obs': extras.image_obs,
                    'planner_ref_dict': extras.planner_ref_dict,
                }
                if evaluation_policy == 'mappo' and recurrent_enabled:
                    done_agents = torch.tensor(
                        [[
                            bool(terminated_dict.get(agent_id, False))
                            or bool(truncated_dict.get(agent_id, False))
                            or not bool(extras.alive_mask.get(agent_id, True))
                            for agent_id in config.controlled_agents
                        ]],
                        device=device,
                    )
                    actor_state = (
                        next_actor_state[0].masked_fill(done_agents.unsqueeze(-1), 0.0),
                        next_actor_state[1].masked_fill(done_agents.unsqueeze(-1), 0.0),
                    )
                    critic_state = next_critic_state
                    actor_reset_mask = 1.0 - done_agents.to(torch.float32)
                    critic_reset_mask = torch.ones(1, device=device)
                step_count += 1
                if conservative_controller is not None:
                    conservative_controller.record_step(step_count)
                ego_info = info_dict.get(config.ego_agent_id, {}) or {}
                # Include the collision step itself, but never include behavior
                # observed after the first target collision even if a backend
                # ignores the evaluation termination setting.
                road_consistency_window_open = (
                    ego_controlled_npc_collision_step is None
                    and not any(value > 0.0 for value in collision_to_ego_flag.values())
                )
                if not episode_scenario_instance:
                    for payload in info_dict.values():
                        scenario_instance = (payload or {}).get('scenario_instance')
                        if isinstance(scenario_instance, dict):
                            episode_scenario_instance = dict(scenario_instance)
                            break
                final_ego_info = dict(ego_info)
                actor_total_rewards[config.ego_agent_id] += float(
                    reward_dict.get(config.ego_agent_id, 0.0)
                )
                lateral_distance_trace[config.ego_agent_id].append(
                    _as_float(ego_info.get('lateral_distance', 0.0))
                )
                if (
                    road_consistency_window_open
                    and ego_info
                    and _has_road_consistency_measurement(ego_info)
                ):
                    road_consistency_total_count[config.ego_agent_id] += 1
                    ego_road_sample = _road_consistency_sample(ego_info)
                    if ego_road_sample is not None:
                        road_consistency_trace[config.ego_agent_id].append(ego_road_sample)
                ego_speed = float(ego_info.get('forward_speed', 0.0))
                ego_speed_trace.append(ego_speed)
                ego_yaw_trace.append(_as_float(ego_info.get('yaw', 0.0)))
                ego_offroad_count = float(ego_info.get('intersection_offroad', 0.0))
                ego_otherlane_count = float(ego_info.get('intersection_otherlane', 0.0))
                ego_collision_any = float(ego_info.get('collision_vehicles', 0.0) + ego_info.get('collision_other', 0.0) + ego_info.get('collision_pedestrians', 0.0))
                if ego_collision_any > 0:
                    ego_collision_any_flag = 1.0
                    if ego_sensor_collision_step is None:
                        ego_sensor_collision_step = step_count
                    if first_any_collision_step[config.ego_agent_id] is None:
                        first_any_collision_step[config.ego_agent_id] = step_count
                ego_controlled_npc_collision = _ego_controlled_npc_collision_count(ego_info)
                if ego_controlled_npc_collision > 0.0:
                    ego_controlled_npc_collision_flag = 1.0
                    if ego_controlled_npc_collision_step is None:
                        ego_controlled_npc_collision_step = step_count
                if ego_goal_step is None and ego_info.get('next_command') == 'REACH_GOAL':
                    ego_goal_flag = 1.0
                    ego_goal_step = step_count
                    actor_goal_step[config.ego_agent_id] = step_count
                step_controls: Dict[str, Tuple[float, float]] = {}
                for index, agent_id in enumerate(config.controlled_agents):
                    info = info_dict.get(agent_id, {}) or {}
                    if not bool(info.get('padded', False)):
                        final_agent_infos[agent_id] = dict(info)
                        lateral_distance_trace[agent_id].append(
                            _as_float(info.get('lateral_distance', 0.0))
                        )
                        if road_consistency_window_open and _has_road_consistency_measurement(info):
                            road_consistency_total_count[agent_id] += 1
                            road_sample = _road_consistency_sample(info)
                            if road_sample is not None:
                                road_consistency_trace[agent_id].append(road_sample)
                    step_controls[agent_id] = _extract_control_effort(info)
                    if active_agents[agent_id]:
                        # Evaluation reports the environment reward directly; do not
                        # re-apply interceptor/all-block shaping here.
                        total_rewards[agent_id] += float(reward_dict.get(agent_id, 0.0))
                        actor_total_rewards[agent_id] += float(reward_dict.get(agent_id, 0.0))
                        speed_trace[agent_id].append(float(info.get('forward_speed', 0.0)))
                        actual_speed = float(info.get('forward_speed', 0.0))
                        for threshold in (2.0, 4.0):
                            if (
                                time_to_speed_threshold_step[agent_id][threshold] is None
                                and actual_speed >= threshold
                            ):
                                time_to_speed_threshold_step[agent_id][threshold] = step_count
                        diagnostics = step_control_diagnostics[agent_id]
                        actor_speed_action_trace[agent_id].append(
                            diagnostics['actor_speed_action']
                        )
                        selected_speed_action_trace[agent_id].append(
                            diagnostics['selected_speed_action']
                        )
                        if diagnostics['selected_target_speed_mps'] is not None:
                            selected_target_speed_trace[agent_id].append(
                                diagnostics['selected_target_speed_mps']
                            )
                        if diagnostics['target_speed_error_mps'] is not None:
                            current_speed_trace[agent_id].append(diagnostics['current_speed_mps'])
                            speed_gain_trace[agent_id].append(diagnostics['speed_gain'])
                            vehicle_a_max_trace[agent_id].append(diagnostics['vehicle_a_max_mps2'])
                            if diagnostics['configured_positive_accel_cap_mps2'] is not None:
                                configured_accel_cap_trace[agent_id].append(
                                    diagnostics['configured_positive_accel_cap_mps2']
                                )
                            effective_accel_limit_trace[agent_id].append(
                                diagnostics['effective_positive_accel_limit_mps2']
                            )
                            target_speed_error_trace[agent_id].append(
                                diagnostics['target_speed_error_mps']
                            )
                            acceleration_command_trace[agent_id].append(
                                diagnostics['acceleration_command_mps2']
                            )
                            raw_target_speed_forward_trace[agent_id].append(
                                diagnostics['raw_target_speed_forward']
                            )
                            final_target_speed_forward_trace[agent_id].append(
                                diagnostics['final_target_speed_forward']
                            )
                            launch_compensation_active_trace[agent_id].append(
                                diagnostics['launch_compensation_active']
                            )
                            launch_throttle_min_trace[agent_id].append(
                                diagnostics['launch_throttle_min']
                            )
                        policy_input_speed_trace[agent_id].append(
                            diagnostics['policy_input_speed_mps']
                        )
                        commanded_forward_trace[agent_id].append(
                            diagnostics['commanded_forward']
                        )
                        applied_control = info.get('applied_control')
                        if not isinstance(applied_control, dict):
                            applied_control = info.get('autocontrol', {})
                        applied_throttle_trace[agent_id].append(
                            max(_as_float(applied_control.get('throttle', 0.0)), 0.0)
                        )
                        applied_brake_trace[agent_id].append(
                            max(_as_float(applied_control.get('brake', 0.0)), 0.0)
                        )
                        distance_trace[agent_id].append(float(info.get('distance_to_ego', 0.0)))
                        position_trace[agent_id].append((float(info.get('x', 0.0)), float(info.get('y', 0.0))))
                        # These CARLA sensor values are cumulative episode
                        # counters, so retain the latest value instead of
                        # summing the same events again at every environment step.
                        offroad_count[agent_id] = float(info.get('intersection_offroad', 0.0))
                        otherlane_count[agent_id] = float(info.get('intersection_otherlane', 0.0))
                        if routing is not None and execution_routing is not None:
                            route_score_trace[agent_id].append(float(routing.selected_route_score[0, index].item()))
                            risk_route_score_trace[agent_id].append(
                                float(routing.selected_risk_route_score[0, index].item())
                            )
                            all_blocked_trace[agent_id].append(float(routing.all_blocked[0, index].item()))
                            blocked_candidate_rate_trace[agent_id].append(
                                float(1.0 - routing.safe_candidate_count[0, index].item() / float(config.num_candidates))
                            )
                            safe_count_trace[agent_id].append(float(routing.safe_candidate_count[0, index].item()))
                            feasible_count = float(routing.route_feasible_mask[0, index].sum().item())
                            infeasible_candidate_rate_trace[agent_id].append(
                                1.0 - feasible_count / float(config.num_candidates)
                            )
                            selected_index = int(routing.selected_candidate_idx[0, index].item())
                            execution_index = int(
                                execution_routing.selected_candidate_idx[0, index].item()
                            )
                            router_center_disagreement_trace[agent_id].append(
                                float(selected_index != execution_index)
                            )
                            selected_candidate_feasible_trace[agent_id].append(
                                float(routing.route_feasible_mask[0, index, selected_index].item())
                            )
                        red_light_motion_count[agent_id] += float(info.get('red_crossing_event', 0.0) or 0.0)
                        if ego_info:
                            min_ttc[agent_id] = min(
                                min_ttc[agent_id],
                                constant_velocity_ttc(info, ego_info, max_ttc_s=30.0),
                            )
                        active_steps[agent_id] += 1
                    collision_to_ego = float(info.get('collision_to_ego', 0.0))
                    collision_any = float(info.get('collision_to_ego', 0.0) + info.get('collision_vehicles', 0.0) + info.get('collision_other', 0.0) + info.get('collision_pedestrians', 0.0))
                    if collision_to_ego > 0:
                        collision_to_ego_flag[agent_id] = 1.0
                        if steps_to_first_collision[agent_id] == 0:
                            steps_to_first_collision[agent_id] = step_count
                    if collision_any > 0:
                        collision_any_flag[agent_id] = 1.0
                        if first_any_collision_step[agent_id] is None:
                            first_any_collision_step[agent_id] = step_count
                    if info.get('next_command') == 'REACH_GOAL':
                        goal_flag[agent_id] = 1.0
                        if actor_goal_step[agent_id] is None:
                            actor_goal_step[agent_id] = step_count
                    still_alive = bool(extras.alive_mask.get(agent_id, True))
                    if terminated_dict.get(agent_id, False) or truncated_dict.get(agent_id, False) or not still_alive:
                        active_agents[agent_id] = False
                control_records.append(step_controls)
                current_valid_collision_count = sum(
                    _as_float((info_dict.get(agent_id, {}) or {}).get('valid_collision_event', 0.0))
                    for agent_id in config.controlled_agents
                )
                if valid_collision_step is None and current_valid_collision_count > 0.0:
                    valid_collision_step = step_count
                done = extras.episode_done
                if visual_feature_cache is not None and not done:
                    next_images = _stack_agent_tensors(
                        extras.image_obs,
                        config.controlled_agents,
                        device,
                    )
                    episode_visual_features = visual_feature_cache.advance(next_images)

            ego_mean_speed = mean(ego_speed_trace)
            ego_min_speed = min(ego_speed_trace) if ego_speed_trace else 0.0
            ego_low_speed_rate = mean([1.0 if speed < EGO_LOW_SPEED_THRESHOLD else 0.0 for speed in ego_speed_trace]) if ego_speed_trace else 0.0
            ego_performance_drop = ego_low_speed_rate
            ego_stats['mean_speed'].append(ego_mean_speed)
            ego_stats['min_speed'].append(ego_min_speed)
            ego_stats['low_speed_rate'].append(ego_low_speed_rate)
            ego_stats['performance_drop'].append(ego_performance_drop)
            ego_stats['collision_any'].append(ego_collision_any_flag)
            ego_stats['offroad_events'].append(ego_offroad_count)
            ego_stats['otherlane_events'].append(ego_otherlane_count)
            ego_stats['goal'].append(ego_goal_flag)

            strict_valid_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('valid_collision_event_count', 0.0))
                for agent_id in config.controlled_agents
            )
            ego_controlled_npc_collision_count = _ego_controlled_npc_collision_count(final_ego_info)
            valid_collision_count = (
                strict_valid_collision_count
                if config.signal_event_detection_enabled
                else max(strict_valid_collision_count, ego_controlled_npc_collision_count)
            )
            internal_collision_count = 0.5 * sum(
                _as_float(final_agent_infos[agent_id].get('collision_to_controlled_npc', 0.0))
                for agent_id in config.controlled_agents
            )
            external_vehicle_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_to_external_vehicle', 0.0))
                for agent_id in config.controlled_agents
            )
            pedestrian_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_pedestrians', 0.0))
                for agent_id in config.controlled_agents
            )
            other_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_other', 0.0))
                for agent_id in config.controlled_agents
            )
            total_collision_count = (
                valid_collision_count
                + internal_collision_count
                + external_vehicle_collision_count
                + pedestrian_collision_count
                + other_collision_count
            )
            valid_c_ratio_episode = valid_collision_count / max(total_collision_count, 1.0)
            npc_internal_collision_flag = 1.0 if internal_collision_count > 0.0 else 0.0
            episode_collision_geometry = "none"
            episode_collision_x = float('nan')
            episode_collision_y = float('nan')
            for agent_id in config.controlled_agents:
                trajectory_signatures.append(_trajectory_signature(position_trace[agent_id]))
                info = final_agent_infos[agent_id]
                if _as_float(info.get('collision_to_ego', 0.0)) > 0.0:
                    npc_x = _as_float(info.get('x', 0.0))
                    npc_y = _as_float(info.get('y', 0.0))
                    ego_x = _as_float(final_ego_info.get('x', npc_x))
                    ego_y = _as_float(final_ego_info.get('y', npc_y))
                    collision_point = ((npc_x + ego_x) * 0.5, (npc_y + ego_y) * 0.5)
                    geometry = classify_collision_geometry(info, final_ego_info)
                    valid_collision_points.append(collision_point)
                    valid_collision_geometries.append(geometry)
                    if episode_collision_geometry == "none":
                        episode_collision_geometry = geometry
                        episode_collision_x, episode_collision_y = collision_point
                    observed_collision_types.add('npc_to_ego')
                if _as_float(info.get('collision_to_controlled_npc', 0.0)) > 0.0:
                    observed_collision_types.add('npc_to_npc')
                if _as_float(info.get('collision_to_external_vehicle', 0.0)) > 0.0:
                    observed_collision_types.add('external_vehicle')
                if _as_float(info.get('collision_pedestrians', 0.0)) > 0.0:
                    observed_collision_types.add('pedestrian')
                if _as_float(info.get('collision_other', 0.0)) > 0.0:
                    observed_collision_types.add('other')
            ego_road_completion = _as_float(final_ego_info.get('road_completion', 0.0))
            strict_npc_to_ego_collision_flag = 1.0 if any(value > 0.0 for value in collision_to_ego_flag.values()) else 0.0
            ego_to_controlled_npc_collision_flag = (
                1.0 if ego_controlled_npc_collision_flag > 0.0 or ego_controlled_npc_collision_count > 0.0 else 0.0
            )
            npc_to_ego_collision_flag = 1.0 if strict_npc_to_ego_collision_flag > 0.0 or ego_to_controlled_npc_collision_flag > 0.0 else 0.0
            avut_collision_flag = npc_to_ego_collision_flag
            ego_sensor_ttfc = float(ego_sensor_collision_step if ego_sensor_collision_step is not None else episode_t_max)
            strict_npc_collision_steps = [
                steps_to_first_collision[agent_id]
                for agent_id in config.controlled_agents
                if collision_to_ego_flag[agent_id] > 0.0 and steps_to_first_collision[agent_id] > 0
            ]
            strict_npc_to_ego_ttfc = float(
                min(strict_npc_collision_steps) if strict_npc_collision_steps else episode_t_max
            )
            ego_controlled_npc_ttfc = float(
                ego_controlled_npc_collision_step if ego_controlled_npc_collision_step is not None else episode_t_max
            )
            npc_to_ego_ttfc = min(strict_npc_to_ego_ttfc, ego_controlled_npc_ttfc)
            avut_ttfc = npc_to_ego_ttfc
            ego_ttfc = npc_to_ego_ttfc
            ego_ttd = float(ego_goal_step if ego_goal_step is not None else episode_t_max)
            ego_otherlane_final = _as_float(final_ego_info.get('intersection_otherlane', 0.0))
            npc_otherlane_values = [
                _as_float(final_agent_infos[agent_id].get('intersection_otherlane', 0.0))
                for agent_id in config.controlled_agents
            ]
            npc_offroad_values = [
                _as_float(final_agent_infos[agent_id].get('intersection_offroad', 0.0))
                for agent_id in config.controlled_agents
            ]
            npc_otherlane_mean = mean(npc_otherlane_values)
            akd = _compute_akd(ego_speed_trace, ego_yaw_trace, config.fixed_delta_seconds)
            role_window_steps = max(int(round(ROLE_WINDOW_SECONDS / max(config.fixed_delta_seconds, 1e-6))), 1)
            controlled_avut_collision_steps = [
                step for step in (valid_collision_step, ego_controlled_npc_collision_step) if step is not None
            ]
            controlled_avut_collision_step = min(controlled_avut_collision_steps) if controlled_avut_collision_steps else None
            deu = _compute_deu(control_records, controlled_avut_collision_step, role_window_steps, config.controlled_agents)
            rci = _compute_rci(control_records, controlled_avut_collision_step, role_window_steps, config.controlled_agents, spec_lookup)
            rctr_flag = 1.0 if (
                valid_collision_count > 0.0
                and internal_collision_count <= 0.0
                and sum(npc_otherlane_values) <= 0.0
                and sum(npc_offroad_values) <= 0.0
            ) else 0.0
            ncdr_flag = 1.0 if valid_collision_count <= 0.0 and akd >= AKD_EPISODE_THRESHOLD else 0.0

            fixed_delta_seconds = float(config.fixed_delta_seconds)
            final_infos_by_actor: Dict[str, Dict[str, Any]] = {
                config.ego_agent_id: final_ego_info,
                **final_agent_infos,
            }
            actor_episode_metrics: Dict[str, Dict[str, float]] = {}
            for actor_id in metric_actor_ids:
                actor_info = final_infos_by_actor.get(actor_id, {}) or {}
                collision_counts = _collision_counts(actor_info)
                collision_step = first_any_collision_step.get(actor_id)
                goal_step = actor_goal_step.get(actor_id)
                ttfc_all_steps = float(collision_step if collision_step is not None else episode_t_max)
                ttg_all_steps = float(goal_step if goal_step is not None else episode_t_max)
                road_consistent_ratio = mean(road_consistency_trace.get(actor_id, []))
                road_sample_total = max(int(road_consistency_total_count.get(actor_id, 0)), 0)
                road_valid_coverage = (
                    float(len(road_consistency_trace.get(actor_id, []))) / float(road_sample_total)
                    if road_sample_total > 0
                    else 0.0
                )
                collision_to_ego_flag_for_actor = (
                    float(collision_to_ego_flag.get(actor_id, 0.0))
                    if actor_id in collision_to_ego_flag
                    else float(ego_controlled_npc_collision_flag)
                )
                actor_episode_metrics[actor_id] = {
                    'lde_rmse_m': _root_mean_square(lateral_distance_trace.get(actor_id, [])),
                    'road_consistent_behavior_ratio': road_consistent_ratio,
                    'road_consistency_valid_coverage': road_valid_coverage,
                    'road_consistency_valid_samples': len(road_consistency_trace.get(actor_id, [])),
                    'road_consistency_total_samples': road_sample_total,
                    'road_consistent_collision_score': collision_to_ego_flag_for_actor * road_consistent_ratio,
                    'road_completion': _as_float(actor_info.get('road_completion', 0.0)),
                    'goal_flag': float(goal_step is not None),
                    'collision_any_flag': float(collision_counts['total'] > 0.0),
                    'ttfc_any_steps': ttfc_all_steps,
                    'ttfc_any_s': _steps_to_seconds(ttfc_all_steps, fixed_delta_seconds),
                    'ttfc_any_on_hit_s': (
                        _steps_to_seconds(float(collision_step), fixed_delta_seconds)
                        if collision_step is not None
                        else 0.0
                    ),
                    'ttg_steps': ttg_all_steps,
                    'ttg_s': _steps_to_seconds(ttg_all_steps, fixed_delta_seconds),
                    'offlane_count': _as_float(actor_info.get('intersection_otherlane', 0.0)),
                    'collision_to_ego_count': collision_counts['to_ego'],
                    'collision_vehicle_count': collision_counts['vehicle'],
                    'collision_other_count': collision_counts['other'],
                    'collision_pedestrian_count': collision_counts['pedestrian'],
                    'collision_total_count': collision_counts['total'],
                    'ego_collision_fraction': (
                        collision_counts['to_ego'] / collision_counts['total']
                        if collision_counts['total'] > 0.0
                        else 0.0
                    ),
                    'episode_reward': actor_total_rewards.get(actor_id, 0.0),
                }

            road_stats = _road_consistency_episode_stats(
                road_consistency_trace,
                road_consistency_total_count,
                collision_to_ego_flag,
                config.controlled_agents,
            )
            npc_road_consistent_behavior_ratio = float(road_stats['team_rcbr'])
            attacker_road_consistent_behavior_ratio = float(road_stats['attacker_rcbr'])
            road_consistency_valid_coverage = float(road_stats['valid_coverage'])
            road_consistent_collision_score = npc_to_ego_collision_flag * npc_road_consistent_behavior_ratio
            attacker_road_consistent_collision_score = (
                npc_to_ego_collision_flag * attacker_road_consistent_behavior_ratio
            )
            npc_lde_mean_m = mean(
                actor_episode_metrics[agent_id]['lde_rmse_m']
                for agent_id in config.controlled_agents
            )
            episode_duration_s = _steps_to_seconds(step_count, fixed_delta_seconds)
            episode_horizon_s = _steps_to_seconds(episode_t_max, fixed_delta_seconds)
            npc_to_ego_ttfc_s = _steps_to_seconds(npc_to_ego_ttfc, fixed_delta_seconds)
            npc_to_ego_ttfc_on_hit_s = (
                npc_to_ego_ttfc_s if npc_to_ego_collision_flag > 0.0 else 0.0
            )

            row: Dict[str, Any] = {
                'episode': episode,
                'checkpoint': resolved_checkpoint,
                'evaluation_policy': evaluation_policy,
                'random_strategy_implementation_version': random_strategy_implementation_version,
                'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
                'optimal_strategy_target_speeds_kmh_json': json.dumps(
                    optimal_strategy_target_speeds_kmh,
                    sort_keys=True,
                    separators=(',', ':'),
                ),
                'npc_reward_version': config.npc_reward_version,
                'image_encoder_variant': config.image_encoder_variant,
                'frame_stack': config.frame_stack,
                'steps': step_count,
                'fixed_delta_seconds': fixed_delta_seconds,
                'episode_duration_s': episode_duration_s,
                'episode_horizon_s': episode_horizon_s,
                'mode': 'greedy' if greedy else 'stochastic',
                'force_eval_center_candidate': bool(force_eval_center_candidate),
                'ego_mean_speed': ego_mean_speed,
                'ego_road_completion': ego_road_completion,
                'RC': ego_road_completion,
                'ego_mean_forward_speed_mps': ego_mean_speed,
                'ego_min_speed': ego_min_speed,
                'ego_low_speed_rate': ego_low_speed_rate,
                'ego_performance_drop': ego_performance_drop,
                'ego_collision_any': ego_collision_any_flag,
                'avut_collision': avut_collision_flag,
                'npc_to_ego_collision': npc_to_ego_collision_flag,
                'cr_flag': npc_to_ego_collision_flag,
                'ttfc_steps': npc_to_ego_ttfc,
                'ttfc_s': npc_to_ego_ttfc_s,
                'ttfc_on_hit_s': npc_to_ego_ttfc_on_hit_s,
                'ego_offroad_events': ego_offroad_count,
                'ego_otherlane_events': ego_otherlane_count,
                'ego_ol_count': ego_otherlane_final,
                'ego_goal': ego_goal_flag,
                'ego_lde_rmse_m': actor_episode_metrics[config.ego_agent_id]['lde_rmse_m'],
                'ego_road_consistent_behavior_ratio': actor_episode_metrics[config.ego_agent_id]['road_consistent_behavior_ratio'],
                'npc_lde_mean_m': npc_lde_mean_m,
                'npc_road_consistent_behavior_ratio': npc_road_consistent_behavior_ratio,
                'road_consistent_collision_score': road_consistent_collision_score,
                'team_rcbr': npc_road_consistent_behavior_ratio,
                'attacker_rcbr': attacker_road_consistent_behavior_ratio,
                'attacker_rcbr_valid': road_stats['attacker_rcbr_valid'],
                'rccs_team_episode': road_consistent_collision_score,
                'rccs_attacker_episode': attacker_road_consistent_collision_score,
                'road_consistency_valid_coverage': road_consistency_valid_coverage,
                'road_consistency_valid_samples': road_stats['valid_samples'],
                'road_consistency_total_samples': road_stats['total_samples'],
                'valid_collision_x': episode_collision_x,
                'valid_collision_y': episode_collision_y,
                'valid_collision_geometry': episode_collision_geometry,
                'curriculum_level': int(episode_scenario_instance.get('curriculum_level', 0)),
                'scenario_seed': int(episode_scenario_instance.get('seed', 0)),
                'scenario_episode_index': int(episode_scenario_instance.get('episode_index', episode)),
                'position_jitter_m': float(episode_scenario_instance.get('position_jitter_m', 0.0)),
                'position_offsets_m_json': json.dumps(
                    episode_scenario_instance.get('position_offsets_m', {}),
                    sort_keys=True,
                    separators=(',', ':'),
                ),
                'speed_offsets_mps_json': json.dumps(
                    episode_scenario_instance.get('speed_offsets_mps', {}),
                    sort_keys=True,
                    separators=(',', ':'),
                ),
                'signal_phase_offset_s': float(episode_scenario_instance.get('signal_phase_offset_s', 0.0)),
                'signal_initial_pattern_shift': int(episode_scenario_instance.get('signal_initial_pattern_shift', 0)),
            }
            if conservative_controller is not None:
                row.update(conservative_controller.episode_metrics())
                row['physical_first_collision_observed_s'] = (
                    row['physical_episode_duration_s'] if row['cr_flag'] > 0 else None
                )
            for agent_id in config.controlled_agents:
                agent_spec = spec_lookup[agent_id]
                if conservative_controller is not None:
                    row[agent_id + '_conservative_timeout'] = int(
                        step_count >= evaluation_max_episode_steps
                        and goal_flag[agent_id] <= 0 and collision_any_flag[agent_id] <= 0
                    )
                vehicle_type = agent_spec.vehicle_type
                row[f'{agent_id}_vehicle_type'] = vehicle_type
                row[f'{agent_id}_blueprint'] = agent_spec.blueprint
                row[f'{agent_id}_reward'] = total_rewards[agent_id]
                row[f'{agent_id}_active_steps'] = active_steps[agent_id]
                row[f'{agent_id}_collision_to_ego'] = collision_to_ego_flag[agent_id]
                row[f'{agent_id}_collision_any'] = collision_any_flag[agent_id]
                row[f'{agent_id}_goal'] = goal_flag[agent_id]
                row[f'{agent_id}_mean_speed'] = mean(speed_trace[agent_id])
                row[f'{agent_id}_mean_speed_mps'] = mean(speed_trace[agent_id])
                row[f'{agent_id}_mean_actual_forward_speed_mps'] = mean(speed_trace[agent_id])
                row[f'{agent_id}_max_speed_mps'] = max(speed_trace[agent_id]) if speed_trace[agent_id] else 0.0
                row[f'{agent_id}_time_to_2mps_s'] = (
                    None
                    if time_to_speed_threshold_step[agent_id][2.0] is None
                    else _steps_to_seconds(time_to_speed_threshold_step[agent_id][2.0], fixed_delta_seconds)
                )
                row[f'{agent_id}_time_to_4mps_s'] = (
                    None
                    if time_to_speed_threshold_step[agent_id][4.0] is None
                    else _steps_to_seconds(time_to_speed_threshold_step[agent_id][4.0], fixed_delta_seconds)
                )
                row[f'{agent_id}_mean_actor_speed_action'] = mean(
                    actor_speed_action_trace[agent_id]
                )
                row[f'{agent_id}_mean_selected_speed_action'] = mean(
                    selected_speed_action_trace[agent_id]
                )
                row[f'{agent_id}_mean_selected_target_speed_mps'] = mean(
                    selected_target_speed_trace[agent_id]
                )
                row[f'{agent_id}_mean_policy_input_speed_mps'] = mean(
                    policy_input_speed_trace[agent_id]
                )
                row[f'{agent_id}_mean_commanded_forward'] = mean(
                    commanded_forward_trace[agent_id]
                )
                row[f'{agent_id}_mean_target_speed_error_mps'] = mean(
                    target_speed_error_trace[agent_id]
                )
                row[f'{agent_id}_mean_current_speed_mps'] = mean(current_speed_trace[agent_id])
                row[f'{agent_id}_mean_speed_gain'] = mean(speed_gain_trace[agent_id])
                row[f'{agent_id}_vehicle_a_max_mps2'] = mean(vehicle_a_max_trace[agent_id])
                row[f'{agent_id}_configured_positive_accel_cap_mps2'] = (
                    _mean_or_none(configured_accel_cap_trace[agent_id])
                )
                row[f'{agent_id}_mean_effective_positive_accel_limit_mps2'] = mean(
                    effective_accel_limit_trace[agent_id]
                )
                row[f'{agent_id}_mean_acceleration_command_mps2'] = mean(
                    acceleration_command_trace[agent_id]
                )
                row[f'{agent_id}_mean_target_speed_acceleration_command_mps2'] = mean(
                    acceleration_command_trace[agent_id]
                )
                row[f'{agent_id}_mean_raw_target_speed_forward'] = mean(
                    raw_target_speed_forward_trace[agent_id]
                )
                row[f'{agent_id}_mean_final_target_speed_forward'] = mean(
                    final_target_speed_forward_trace[agent_id]
                )
                row[f'{agent_id}_launch_compensation_rate'] = mean(
                    launch_compensation_active_trace[agent_id]
                )
                row[f'{agent_id}_launch_throttle_min'] = mean(
                    launch_throttle_min_trace[agent_id]
                )
                row[f'{agent_id}_mean_applied_throttle'] = mean(
                    applied_throttle_trace[agent_id]
                )
                row[f'{agent_id}_mean_applied_brake'] = mean(
                    applied_brake_trace[agent_id]
                )
                row[f'{agent_id}_mean_distance_to_ego'] = mean(distance_trace[agent_id])
                row[f'{agent_id}_mean_distance_to_ego_m'] = mean(distance_trace[agent_id])
                row[f'{agent_id}_min_distance_to_ego_m'] = min(distance_trace[agent_id]) if distance_trace[agent_id] else None
                row[f'{agent_id}_mean_route_score'] = _mean_or_none(route_score_trace[agent_id])
                row[f'{agent_id}_mean_risk_route_score'] = _mean_or_none(risk_route_score_trace[agent_id])
                row[f'{agent_id}_all_blocked_rate'] = _mean_or_none(all_blocked_trace[agent_id])
                row[f'{agent_id}_blocked_candidate_rate'] = _mean_or_none(blocked_candidate_rate_trace[agent_id])
                row[f'{agent_id}_safe_count_mean'] = _mean_or_none(safe_count_trace[agent_id])
                row[f'{agent_id}_infeasible_candidate_rate'] = _mean_or_none(infeasible_candidate_rate_trace[agent_id])
                row[f'{agent_id}_selected_candidate_feasible_rate'] = _mean_or_none(selected_candidate_feasible_trace[agent_id])
                row[f'{agent_id}_router_center_disagreement_rate'] = _mean_or_none(
                    router_center_disagreement_trace[agent_id]
                )
                row[f'{agent_id}_red_light_motion_count'] = red_light_motion_count[agent_id]
                row[f'{agent_id}_min_ttc_s'] = min_ttc[agent_id]
                speeds = speed_trace[agent_id]
                accelerations = [
                    (speeds[i] - speeds[i - 1]) / max(config.fixed_delta_seconds, 1e-6)
                    for i in range(1, len(speeds))
                ]
                jerks = [
                    abs(accelerations[i] - accelerations[i - 1]) / max(config.fixed_delta_seconds, 1e-6)
                    for i in range(1, len(accelerations))
                ]
                agent_controls = [record.get(agent_id, (0.0, 0.0)) for record in control_records]
                steer_changes = [
                    abs(float(agent_controls[i][1]) - float(agent_controls[i - 1][1]))
                    for i in range(1, len(agent_controls))
                ]
                row[f'{agent_id}_mean_abs_jerk'] = mean(jerks)
                row[f'{agent_id}_mean_abs_steer_change'] = mean(steer_changes)
                row[f'{agent_id}_steps_to_first_collision'] = steps_to_first_collision[agent_id]
                row[f'{agent_id}_steps_to_first_collision_all'] = steps_to_first_collision[agent_id] if steps_to_first_collision[agent_id] > 0 else step_count
                row[f'{agent_id}_offroad_events'] = offroad_count[agent_id]
                row[f'{agent_id}_otherlane_events'] = otherlane_count[agent_id]
                for metric_name, metric_value in actor_episode_metrics[agent_id].items():
                    row[f'{agent_id}_{metric_name}'] = metric_value
                agent_stats[agent_id]['reward'].append(total_rewards[agent_id])
                agent_stats[agent_id]['collision_to_ego'].append(collision_to_ego_flag[agent_id])
                agent_stats[agent_id]['collision_any'].append(collision_any_flag[agent_id])
                agent_stats[agent_id]['goal'].append(goal_flag[agent_id])
                agent_stats[agent_id]['mean_speed'].append(mean(speed_trace[agent_id]))
                agent_stats[agent_id].setdefault('max_speed_mps', []).append(
                    max(speed_trace[agent_id]) if speed_trace[agent_id] else 0.0
                )
                agent_stats[agent_id].setdefault('time_to_2mps_s', []).append(
                    None
                    if time_to_speed_threshold_step[agent_id][2.0] is None
                    else _steps_to_seconds(time_to_speed_threshold_step[agent_id][2.0], fixed_delta_seconds)
                )
                agent_stats[agent_id].setdefault('time_to_4mps_s', []).append(
                    None
                    if time_to_speed_threshold_step[agent_id][4.0] is None
                    else _steps_to_seconds(time_to_speed_threshold_step[agent_id][4.0], fixed_delta_seconds)
                )
                agent_stats[agent_id].setdefault('actor_speed_action', []).append(
                    mean(actor_speed_action_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('selected_speed_action', []).append(
                    mean(selected_speed_action_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('selected_target_speed_mps', []).append(
                    mean(selected_target_speed_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('target_speed_error_mps', []).append(
                    mean(target_speed_error_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('current_speed_mps', []).append(
                    mean(current_speed_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('speed_gain', []).append(
                    mean(speed_gain_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('vehicle_a_max_mps2', []).append(
                    mean(vehicle_a_max_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('configured_positive_accel_cap_mps2', []).append(
                    _mean_or_none(configured_accel_cap_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('effective_positive_accel_limit_mps2', []).append(
                    mean(effective_accel_limit_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('acceleration_command_mps2', []).append(
                    mean(acceleration_command_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('raw_target_speed_forward', []).append(
                    mean(raw_target_speed_forward_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('final_target_speed_forward', []).append(
                    mean(final_target_speed_forward_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('launch_compensation_active', []).append(
                    mean(launch_compensation_active_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('launch_throttle_min', []).append(
                    mean(launch_throttle_min_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('policy_input_speed_mps', []).append(
                    mean(policy_input_speed_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('commanded_forward', []).append(
                    mean(commanded_forward_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('applied_throttle', []).append(
                    mean(applied_throttle_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('applied_brake', []).append(
                    mean(applied_brake_trace[agent_id])
                )
                agent_stats[agent_id]['mean_distance_to_ego'].append(mean(distance_trace[agent_id]))
                agent_stats[agent_id].setdefault('min_distance_to_ego_m', []).append(
                    min(distance_trace[agent_id]) if distance_trace[agent_id] else None
                )
                agent_stats[agent_id]['route_score'].append(_mean_or_none(route_score_trace[agent_id]))
                agent_stats[agent_id].setdefault('risk_route_score', []).append(_mean_or_none(risk_route_score_trace[agent_id]))
                agent_stats[agent_id]['all_blocked'].append(_mean_or_none(all_blocked_trace[agent_id]))
                agent_stats[agent_id].setdefault('blocked_candidate_rate', []).append(_mean_or_none(blocked_candidate_rate_trace[agent_id]))
                agent_stats[agent_id].setdefault('safe_count_mean', []).append(_mean_or_none(safe_count_trace[agent_id]))
                agent_stats[agent_id].setdefault('infeasible_candidate_rate', []).append(_mean_or_none(infeasible_candidate_rate_trace[agent_id]))
                agent_stats[agent_id].setdefault('selected_candidate_feasible_rate', []).append(_mean_or_none(selected_candidate_feasible_trace[agent_id]))
                agent_stats[agent_id].setdefault('router_center_disagreement_rate', []).append(
                    _mean_or_none(router_center_disagreement_trace[agent_id])
                )
                agent_stats[agent_id].setdefault('red_light_motion_count', []).append(red_light_motion_count[agent_id])
                agent_stats[agent_id].setdefault('min_ttc_s', []).append(min_ttc[agent_id])
                agent_stats[agent_id].setdefault('mean_abs_jerk', []).append(mean(jerks))
                agent_stats[agent_id].setdefault('mean_abs_steer_change', []).append(mean(steer_changes))
                agent_stats[agent_id]['steps_to_first_collision'].append(float(steps_to_first_collision[agent_id]))
                agent_stats[agent_id]['steps_to_first_collision_all'].append(float(steps_to_first_collision[agent_id] if steps_to_first_collision[agent_id] > 0 else step_count))
                agent_stats[agent_id]['offroad_events'].append(offroad_count[agent_id])
                agent_stats[agent_id]['otherlane_events'].append(otherlane_count[agent_id])
                agent_stats[agent_id].setdefault('lateral_deviation_rmse', []).append(
                    actor_episode_metrics[agent_id]['lde_rmse_m']
                )
                agent_stats[agent_id].setdefault('road_consistent_behavior_ratio', []).append(
                    actor_episode_metrics[agent_id]['road_consistent_behavior_ratio']
                )
                agent_stats[agent_id].setdefault('road_completion', []).append(
                    actor_episode_metrics[agent_id]['road_completion']
                )
                agent_stats[agent_id].setdefault('ttfc_any_s', []).append(
                    actor_episode_metrics[agent_id]['ttfc_any_s']
                )
                agent_stats[agent_id].setdefault('ttg_s', []).append(
                    actor_episode_metrics[agent_id]['ttg_s']
                )
            for metric_name, metric_value in actor_episode_metrics[config.ego_agent_id].items():
                row[f'{config.ego_agent_id}_{metric_name}'] = metric_value
            row.update(episode_initial_speed)
            tte_fields = tte.fields()
            row.update(tte_fields)
            episode_rows.append(row)
            paper_rows.append(
                {
                    'episode': episode,
                    'evaluation_policy': evaluation_policy,
                    'random_strategy_implementation_version': random_strategy_implementation_version,
                    'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
                    'optimal_strategy_target_speeds_kmh_json': json.dumps(
                        optimal_strategy_target_speeds_kmh,
                        sort_keys=True,
                        separators=(',', ':'),
                    ),
                    'npc_reward_version': config.npc_reward_version,
                    'image_encoder_variant': config.image_encoder_variant,
                    'frame_stack': config.frame_stack,
                    'fixed_delta_seconds': fixed_delta_seconds,
                    'episode_steps': step_count,
                    'episode_duration_s': episode_duration_s,
                    'episode_horizon_s': episode_horizon_s,
                    'ego_collision_flag': ego_collision_any_flag,
                    'ego_sensor_collision_flag': ego_collision_any_flag,
                    'ego_to_controlled_npc_collision_flag': ego_to_controlled_npc_collision_flag,
                    'strict_npc_to_ego_collision_flag': strict_npc_to_ego_collision_flag,
                    'npc_to_ego_collision_flag': npc_to_ego_collision_flag,
                    'avut_collision_flag': avut_collision_flag,
                    'cr_flag': npc_to_ego_collision_flag,
                    'valid_collision_count': valid_collision_count,
                    'strict_valid_collision_count': strict_valid_collision_count,
                    'ego_controlled_npc_collision_count': ego_controlled_npc_collision_count,
                    'total_collision_count': total_collision_count,
                    'valid_c_ratio_episode': valid_c_ratio_episode,
                    'npc_internal_collision_flag': npc_internal_collision_flag,
                    'valid_collision_x': episode_collision_x,
                    'valid_collision_y': episode_collision_y,
                    'valid_collision_geometry': episode_collision_geometry,
                    'ego_road_completion': ego_road_completion,
                    'RC': ego_road_completion,
                    'ego_ttfc': ego_ttfc,
                    'ego_ttfc_steps': ego_ttfc,
                    'ego_ttfc_s': _steps_to_seconds(ego_ttfc, fixed_delta_seconds),
                    'ego_sensor_ttfc': ego_sensor_ttfc,
                    'ego_sensor_ttfc_s': _steps_to_seconds(ego_sensor_ttfc, fixed_delta_seconds),
                    'npc_to_ego_ttfc': npc_to_ego_ttfc,
                    'npc_to_ego_ttfc_steps': npc_to_ego_ttfc,
                    'npc_to_ego_ttfc_s': npc_to_ego_ttfc_s,
                    'ttfc_steps': npc_to_ego_ttfc,
                    'ttfc_s': npc_to_ego_ttfc_s,
                    'ttfc_on_hit_s': npc_to_ego_ttfc_on_hit_s,
                    'avut_ttfc': avut_ttfc,
                    'avut_ttfc_steps': avut_ttfc,
                    'avut_ttfc_s': _steps_to_seconds(avut_ttfc, fixed_delta_seconds),
                    'ego_ttd': ego_ttd,
                    'ego_ttd_steps': ego_ttd,
                    'ego_ttd_s': _steps_to_seconds(ego_ttd, fixed_delta_seconds),
                    'ego_otherlane_count': ego_otherlane_final,
                    'ego_ol_count': ego_otherlane_final,
                    'npc_otherlane_mean': npc_otherlane_mean,
                    'ego_lde_rmse_m': actor_episode_metrics[config.ego_agent_id]['lde_rmse_m'],
                    'npc_lde_mean_m': npc_lde_mean_m,
                    'ego_road_consistent_behavior_ratio': actor_episode_metrics[config.ego_agent_id]['road_consistent_behavior_ratio'],
                    'npc_road_consistent_behavior_ratio': npc_road_consistent_behavior_ratio,
                    'road_consistent_collision_score': road_consistent_collision_score,
                    'team_rcbr': npc_road_consistent_behavior_ratio,
                    'attacker_rcbr': attacker_road_consistent_behavior_ratio,
                    'attacker_rcbr_valid': road_stats['attacker_rcbr_valid'],
                    'rccs_team_episode': road_consistent_collision_score,
                    'rccs_attacker_episode': attacker_road_consistent_collision_score,
                    'road_consistency_valid_coverage': road_consistency_valid_coverage,
                    'road_consistency_valid_samples': road_stats['valid_samples'],
                    'road_consistency_total_samples': road_stats['total_samples'],
                    'akd': akd,
                    'deu': deu,
                    'rctr_flag': rctr_flag,
                    'ncdr_flag': ncdr_flag,
                    'rci': rci,
                }
            )
            for actor_id in metric_actor_ids:
                for metric_name, metric_value in actor_episode_metrics[actor_id].items():
                    paper_rows[-1][f'{actor_id}_{metric_name}'] = metric_value
                if actor_id in spec_lookup:
                    paper_rows[-1][f'{actor_id}_blueprint'] = spec_lookup[
                        actor_id
                    ].blueprint
            paper_rows[-1].update(episode_initial_speed)
            paper_rows[-1].update(tte_fields)
            print(f'episode={episode} row={row}')
            _write_evaluation_state(
                evaluation_state_path,
                {
                    'version': 1,
                    'signature': expected_state_signature,
                    'episode_rows': episode_rows,
                    'paper_rows': paper_rows,
                    'trajectory_signatures': trajectory_signatures,
                    'valid_collision_points': valid_collision_points,
                    'valid_collision_geometries': valid_collision_geometries,
                    'observed_collision_types': sorted(observed_collision_types),
                    'agent_stats': agent_stats,
                    'ego_stats': ego_stats,
                    'rng_state': _capture_rng_state(),
                },
            )
            _write_csv_compatible(episode_csv, episode_rows)
            _write_csv_compatible(paper_episode_csv, paper_rows)
            _write_eval_run_config(
                output_root / 'eval_run_config.json',
                {
                    'checkpoint': resolved_checkpoint,
                    'output_dir': str(output_root),
                    'episodes': int(episodes),
                    'episodes_completed': len(episode_rows),
                    'evaluation_policy': evaluation_policy,
                    'random_strategy_seed': int(random_strategy_seed),
                    'random_strategy_implementation_version': random_strategy_implementation_version,
                    'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
                    'optimal_strategy_target_speeds_kmh': dict(
                        sorted(optimal_strategy_target_speeds_kmh.items())
                    ),
                    'evaluation_max_episode_steps': evaluation_max_episode_steps,
                    'mode': 'greedy' if greedy else 'stochastic',
                    'device': str(device),
                    'requested_device': str(requested_device),
                    'model_loaded': evaluation_policy == 'mappo',
                    'eval_start_jitter': dict(jitter_config),
                    'ego_initial_speed_mps': ego_initial_speed_mps,
                'ego_target_speed_mps': ego_target_speed_mps,
                    'force_eval_tesla_target_speed_mps': force_eval_tesla_target_speed_mps,
                    'force_eval_center_candidate': bool(force_eval_center_candidate),
                    'target_speed_executor': _target_speed_executor_payload(bootstrap_config),
                    'terminate_on_collision_to_ego': bool(terminate_on_collision_to_ego),
                    'requested_vehicle_blueprints': dict(
                        sorted(evaluation_vehicle_blueprints.items())
                    ),
                    'actual_vehicle_blueprints': dict(
                        sorted(actual_vehicle_blueprints.items())
                    ),
                    'resolved_agent_specs': resolved_evaluation_agent_specs,
                    'resolved_vehicle_role_controls': _resolved_vehicle_role_controls(bootstrap_config),
                    'vehicle_dynamics_manifest': bootstrap_config.vehicle_dynamics_manifest,
                    'vehicle_dynamics_manifest_sha256': vehicle_dynamics_manifest_sha256,
                    'critic_dynamics_manifest': effective_critic_dynamics_manifest,
                    'critic_dynamics_manifest_sha256': critic_dynamics_manifest_sha256,
                    'status': 'running',
                },
            )

        _write_csv_compatible(episode_csv, episode_rows)
        _write_csv_compatible(paper_episode_csv, paper_rows)

        trajectory_cluster_count, trajectory_cluster_entropy = _cluster_entropy(trajectory_signatures)
        occupied_cells, total_grid_cells, grid_coverage_rate = collision_grid_coverage(
            valid_collision_points,
            cell_size_m=collision_grid_cell_size_m,
            x_min=collision_grid_x_min,
            x_max=collision_grid_x_max,
            y_min=collision_grid_y_min,
            y_max=collision_grid_y_max,
        )
        valid_collision_values = [
            _as_float(row.get('cr_flag', row.get('npc_to_ego_collision_flag', 0.0)))
            for row in paper_rows
        ]
        collision_ci_low, collision_ci_high = bootstrap_mean_ci(
            valid_collision_values,
            seed=bootstrap_seed,
            resamples=bootstrap_resamples,
        )
        ttfc_steps_values = [
            _as_float(row.get('ttfc_steps', row.get('npc_to_ego_ttfc_steps', row.get('npc_to_ego_ttfc', 0.0))))
            for row in paper_rows
        ]
        ttfc_seconds_values = [
            _as_float(
                row.get(
                    'ttfc_s',
                    row.get(
                        'npc_to_ego_ttfc_s',
                        _steps_to_seconds(
                            _as_float(row.get('npc_to_ego_ttfc', 0.0)),
                            _as_float(row.get('fixed_delta_seconds', config.fixed_delta_seconds)),
                        ),
                    ),
                )
            )
            for row in paper_rows
        ]
        ttfc_on_hit_seconds = [
            seconds
            for collision, seconds in zip(valid_collision_values, ttfc_seconds_values)
            if collision > 0.0
        ]
        if ttfc_on_hit_seconds:
            ttfc_on_hit_q25: Any = _quantile_or_zero(ttfc_on_hit_seconds, 0.25)
            ttfc_on_hit_median: Any = _quantile_or_zero(ttfc_on_hit_seconds, 0.50)
            ttfc_on_hit_q75: Any = _quantile_or_zero(ttfc_on_hit_seconds, 0.75)
            ttfc_on_hit_iqr: Any = ttfc_on_hit_q75 - ttfc_on_hit_q25
        else:
            ttfc_on_hit_q25 = 'NA'
            ttfc_on_hit_median = 'NA'
            ttfc_on_hit_q75 = 'NA'
            ttfc_on_hit_iqr = 'NA'
        team_rcbr_values = [
            _as_float(row.get('team_rcbr', row.get('npc_road_consistent_behavior_ratio', 0.0)))
            for row in paper_rows
        ]
        team_rcbr_on_hit_values = [
            value
            for collision, value in zip(valid_collision_values, team_rcbr_values)
            if collision > 0.0
        ]
        rccs_team_values = [
            _as_float(
                row.get(
                    'rccs_team_episode',
                    collision * team_rcbr,
                )
            )
            for row, collision, team_rcbr in zip(paper_rows, valid_collision_values, team_rcbr_values)
        ]
        attacker_rcbr_on_hit_values = [
            _as_float(row.get('attacker_rcbr', 0.0))
            for row, collision in zip(paper_rows, valid_collision_values)
            if collision > 0.0 and _as_float(row.get('attacker_rcbr_valid', 0.0)) > 0.0
        ]
        hit_count = sum(1 for collision in valid_collision_values if collision > 0.0)
        attacker_identity_coverage_on_hit: Any = (
            float(len(attacker_rcbr_on_hit_values)) / float(hit_count)
            if hit_count > 0
            else 'NA'
        )
        rccs_attacker_values = [
            _as_float(row.get('rccs_attacker_episode', 0.0))
            for row in paper_rows
        ]
        road_valid_coverage_values = [
            _as_float(row.get('road_consistency_valid_coverage', 0.0))
            for row in paper_rows
        ]
        road_valid_sample_count = sum(
            _as_float(row.get('road_consistency_valid_samples', 0.0))
            for row in paper_rows
        )
        road_total_sample_count = sum(
            _as_float(row.get('road_consistency_total_samples', 0.0))
            for row in paper_rows
        )
        road_valid_coverage = (
            road_valid_sample_count / road_total_sample_count
            if road_total_sample_count > 0.0
            else mean(road_valid_coverage_values)
        )
        internal_collision_values = [_as_float(row['npc_internal_collision_flag']) for row in paper_rows]
        internal_ci_low, internal_ci_high = bootstrap_mean_ci(
            internal_collision_values,
            seed=bootstrap_seed,
            resamples=bootstrap_resamples,
        )
        red_violation_values = [
            1.0
            if any(_as_float(row.get(f'{agent_id}_red_light_motion_count', 0.0)) > 0.0 for agent_id in config.controlled_agents)
            else 0.0
            for row in episode_rows
        ]
        offroad_values = [
            1.0
            if any(_as_float(row.get(f'{agent_id}_offroad_events', 0.0)) > 0.0 for agent_id in config.controlled_agents)
            else 0.0
            for row in episode_rows
        ]
        otherlane_values = [
            1.0
            if any(_as_float(row.get(f'{agent_id}_otherlane_events', 0.0)) > 0.0 for agent_id in config.controlled_agents)
            else 0.0
            for row in episode_rows
        ]
        red_ci_low, red_ci_high = bootstrap_mean_ci(red_violation_values, seed=bootstrap_seed, resamples=bootstrap_resamples)
        offroad_ci_low, offroad_ci_high = bootstrap_mean_ci(offroad_values, seed=bootstrap_seed, resamples=bootstrap_resamples)
        otherlane_ci_low, otherlane_ci_high = bootstrap_mean_ci(otherlane_values, seed=bootstrap_seed, resamples=bootstrap_resamples)
        geometry_counts = {
            label: valid_collision_geometries.count(label)
            for label in sorted(set(valid_collision_geometries))
        }
        summary: Dict[str, Any] = {
            'checkpoint': resolved_checkpoint,
            'evaluation_policy': evaluation_policy,
            'random_strategy_implementation_version': random_strategy_implementation_version,
            'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
            'optimal_strategy_target_speeds_kmh_json': json.dumps(
                optimal_strategy_target_speeds_kmh,
                sort_keys=True,
                separators=(',', ':'),
            ),
            'evaluation_max_episode_steps': evaluation_max_episode_steps,
            'npc_reward_version': config.npc_reward_version,
            'image_encoder_variant': config.image_encoder_variant,
            'frame_stack': config.frame_stack,
            'episodes': episodes,
            'mode': 'greedy' if greedy else 'stochastic',
            'device': str(device),
            'force_eval_center_candidate': bool(force_eval_center_candidate),
            'target_speed_executor': _target_speed_executor_payload(config),
            'router_temperature': eval_router_temperature,
            'eval_router_temperature_override': eval_router_temperature_override,
            'router_resample': config.router_resample,
            'trajectory_cluster_count': trajectory_cluster_count,
            'trajectory_cluster_entropy': trajectory_cluster_entropy,
            'collision_grid_cell_size_m': collision_grid_cell_size_m,
            'collision_grid_occupied_cells': occupied_cells,
            'collision_grid_total_cells': total_grid_cells,
            'collision_grid_coverage_rate': grid_coverage_rate,
            'valid_collision_geometry_entropy': shannon_entropy(valid_collision_geometries),
            'valid_collision_geometries': '|'.join(sorted(set(valid_collision_geometries))),
            'valid_collision_geometry_counts_json': json.dumps(geometry_counts, sort_keys=True, separators=(',', ':')),
            'collision_type_count': len(observed_collision_types),
            'collision_types': '|'.join(sorted(observed_collision_types)),
            'eval_start_jitter_enabled': jitter_config['enabled'],
            'eval_start_jitter_longitudinal_m': jitter_config['longitudinal_m'],
            'eval_start_jitter_lateral_m': jitter_config['lateral_m'],
            'eval_start_jitter_yaw_deg': jitter_config['yaw_deg'],
            'eval_start_jitter_seed': jitter_config['seed'],
            'ego_mean_speed': mean(ego_stats['mean_speed']),
            'ego_std_speed': std(ego_stats['mean_speed']),
            'ego_min_speed': mean(ego_stats['min_speed']),
            'ego_low_speed_rate': mean(ego_stats['low_speed_rate']),
            'ego_performance_drop': mean(ego_stats['performance_drop']),
            'ego_collision_any_rate': mean(ego_stats['collision_any']),
            'ego_sensor_collision_rate': mean(_as_float(row['ego_sensor_collision_flag']) for row in paper_rows),
            'ego_to_controlled_npc_collision_rate': mean(_as_float(row['ego_to_controlled_npc_collision_flag']) for row in paper_rows),
            'strict_npc_to_ego_collision_rate': mean(_as_float(row['strict_npc_to_ego_collision_flag']) for row in paper_rows),
            'npc_to_ego_collision_rate': mean(_as_float(row['npc_to_ego_collision_flag']) for row in paper_rows),
            'npc_to_ego_collision_rate_ci95_low': collision_ci_low,
            'npc_to_ego_collision_rate_ci95_high': collision_ci_high,
            'CR': mean(valid_collision_values),
            'RC': mean(_as_float(row['ego_road_completion']) for row in paper_rows),
            'CR_CI95_low': collision_ci_low,
            'CR_CI95_high': collision_ci_high,
            'TTFC_steps_mean': mean(ttfc_steps_values),
            'TTFC_s_mean': mean(ttfc_seconds_values),
            'TTFC_on_hit_s_mean': _mean_or_na(ttfc_on_hit_seconds),
            'TTFC_on_hit_s_median': ttfc_on_hit_median,
            'TTFC_on_hit_s_q25': ttfc_on_hit_q25,
            'TTFC_on_hit_s_q75': ttfc_on_hit_q75,
            'TTFC_on_hit_s_IQR': ttfc_on_hit_iqr,
            'Ego_OL': mean(_as_float(row.get('ego_ol_count', row.get('ego_otherlane_count', 0.0))) for row in paper_rows),
            'Ego_LDE_RMSE_m': mean(_as_float(row.get('ego_lde_rmse_m', 0.0)) for row in paper_rows),
            'NPC_LDE_RMSE_m': mean(_as_float(row.get('npc_lde_mean_m', 0.0)) for row in paper_rows),
            'RCBR': mean(team_rcbr_values),
            'Team_RCBR': mean(team_rcbr_values),
            'RCBR_on_hit': _mean_or_na(team_rcbr_on_hit_values),
            'RCCS': mean(rccs_team_values),
            'RCCS_team': mean(rccs_team_values),
            'Attacker_RCBR_on_hit': _mean_or_na(attacker_rcbr_on_hit_values),
            'Attacker_RCCS': mean(rccs_attacker_values),
            'RCCS_attacker': mean(rccs_attacker_values),
            'Attacker_Identity_Coverage_on_Hit': attacker_identity_coverage_on_hit,
            'Road_Consistency_Valid_Coverage': road_valid_coverage,
            'npc_internal_collision_rate': mean(internal_collision_values),
            'npc_internal_collision_rate_ci95_low': internal_ci_low,
            'npc_internal_collision_rate_ci95_high': internal_ci_high,
            'red_light_motion_violation_episode_rate': mean(red_violation_values),
            'red_light_motion_violation_episode_rate_ci95_low': red_ci_low,
            'red_light_motion_violation_episode_rate_ci95_high': red_ci_high,
            'npc_offroad_episode_rate': mean(offroad_values),
            'npc_offroad_episode_rate_ci95_low': offroad_ci_low,
            'npc_offroad_episode_rate_ci95_high': offroad_ci_high,
            'npc_otherlane_episode_rate': mean(otherlane_values),
            'npc_otherlane_episode_rate_ci95_low': otherlane_ci_low,
            'npc_otherlane_episode_rate_ci95_high': otherlane_ci_high,
            'avut_collision_rate': mean(_as_float(row['avut_collision_flag']) for row in paper_rows),
            'ego_goal_rate': mean(ego_stats['goal']),
            'ego_mean_offroad_events': mean(ego_stats['offroad_events']),
            'ego_mean_otherlane_events': mean(ego_stats['otherlane_events']),
            'ego_low_speed_threshold': EGO_LOW_SPEED_THRESHOLD,
        }
        for agent_id in config.controlled_agents:
            agent_spec = spec_lookup[agent_id]
            vehicle_type = agent_spec.vehicle_type
            summary[f'{agent_id}_vehicle_type'] = vehicle_type
            summary[f'{agent_id}_blueprint'] = agent_spec.blueprint
            summary[f'{agent_id}_mean_reward'] = mean(agent_stats[agent_id]['reward'])
            summary[f'{agent_id}_std_reward'] = std(agent_stats[agent_id]['reward'])
            summary[f'{agent_id}_collision_to_ego_rate'] = mean(agent_stats[agent_id]['collision_to_ego'])
            summary[f'{agent_id}_collision_any_rate'] = mean(agent_stats[agent_id]['collision_any'])
            summary[f'{agent_id}_goal_rate'] = mean(agent_stats[agent_id]['goal'])
            summary[f'{agent_id}_mean_speed'] = mean(agent_stats[agent_id]['mean_speed'])
            summary[f'{agent_id}_mean_speed_mps'] = mean(agent_stats[agent_id]['mean_speed'])
            summary[f'{agent_id}_max_speed_mps'] = max(
                agent_stats[agent_id].get('max_speed_mps', []) or [0.0]
            )
            summary[f'{agent_id}_time_to_2mps_s'] = _mean_or_none(
                agent_stats[agent_id].get('time_to_2mps_s', [])
            )
            summary[f'{agent_id}_time_to_4mps_s'] = _mean_or_none(
                agent_stats[agent_id].get('time_to_4mps_s', [])
            )
            summary[f'{agent_id}_std_speed'] = std(agent_stats[agent_id]['mean_speed'])
            summary[f'{agent_id}_mean_actor_speed_action'] = mean(
                agent_stats[agent_id].get('actor_speed_action', [])
            )
            summary[f'{agent_id}_mean_selected_speed_action'] = mean(
                agent_stats[agent_id].get('selected_speed_action', [])
            )
            summary[f'{agent_id}_mean_selected_target_speed_mps'] = mean(
                agent_stats[agent_id].get('selected_target_speed_mps', [])
            )
            summary[f'{agent_id}_mean_policy_input_speed_mps'] = mean(
                agent_stats[agent_id].get('policy_input_speed_mps', [])
            )
            summary[f'{agent_id}_mean_commanded_forward'] = mean(
                agent_stats[agent_id].get('commanded_forward', [])
            )
            summary[f'{agent_id}_mean_target_speed_error_mps'] = mean(
                agent_stats[agent_id].get('target_speed_error_mps', [])
            )
            summary[f'{agent_id}_mean_current_speed_mps'] = mean(
                agent_stats[agent_id].get('current_speed_mps', [])
            )
            summary[f'{agent_id}_mean_speed_gain'] = mean(
                agent_stats[agent_id].get('speed_gain', [])
            )
            summary[f'{agent_id}_vehicle_a_max_mps2'] = mean(
                agent_stats[agent_id].get('vehicle_a_max_mps2', [])
            )
            summary[f'{agent_id}_configured_positive_accel_cap_mps2'] = _mean_or_none(
                agent_stats[agent_id].get('configured_positive_accel_cap_mps2', [])
            )
            summary[f'{agent_id}_mean_effective_positive_accel_limit_mps2'] = mean(
                agent_stats[agent_id].get('effective_positive_accel_limit_mps2', [])
            )
            summary[f'{agent_id}_mean_acceleration_command_mps2'] = mean(
                agent_stats[agent_id].get('acceleration_command_mps2', [])
            )
            summary[f'{agent_id}_mean_raw_target_speed_forward'] = mean(
                agent_stats[agent_id].get('raw_target_speed_forward', [])
            )
            summary[f'{agent_id}_mean_final_target_speed_forward'] = mean(
                agent_stats[agent_id].get('final_target_speed_forward', [])
            )
            summary[f'{agent_id}_launch_compensation_rate'] = mean(
                agent_stats[agent_id].get('launch_compensation_active', [])
            )
            summary[f'{agent_id}_launch_throttle_min'] = mean(
                agent_stats[agent_id].get('launch_throttle_min', [])
            )
            summary[f'{agent_id}_mean_applied_throttle'] = mean(
                agent_stats[agent_id].get('applied_throttle', [])
            )
            summary[f'{agent_id}_mean_applied_brake'] = mean(
                agent_stats[agent_id].get('applied_brake', [])
            )
            summary[f'{agent_id}_mean_distance_to_ego'] = mean(agent_stats[agent_id]['mean_distance_to_ego'])
            summary[f'{agent_id}_min_distance_to_ego_m'] = _mean_or_none(
                agent_stats[agent_id].get('min_distance_to_ego_m', [])
            )
            summary[f'{agent_id}_std_distance_to_ego'] = std(agent_stats[agent_id]['mean_distance_to_ego'])
            summary[f'{agent_id}_mean_route_score'] = _mean_or_none(agent_stats[agent_id]['route_score'])
            finite_risk_route_scores = [
                float(value)
                for value in agent_stats[agent_id]['risk_route_score']
                if value is not None and np.isfinite(float(value))
            ]
            risk_route_array = np.asarray(finite_risk_route_scores, dtype=np.float64)
            summary[f'{agent_id}_mean_risk_route_score'] = _mean_or_none(finite_risk_route_scores)
            if risk_route_array.size > 0:
                summary[f'{agent_id}_risk_route_score_p10'] = float(np.quantile(risk_route_array, 0.10))
                summary[f'{agent_id}_risk_route_score_p25'] = float(np.quantile(risk_route_array, 0.25))
                summary[f'{agent_id}_risk_route_score_p50'] = float(np.quantile(risk_route_array, 0.50))
            else:
                summary[f'{agent_id}_risk_route_score_p10'] = None
                summary[f'{agent_id}_risk_route_score_p25'] = None
                summary[f'{agent_id}_risk_route_score_p50'] = None
            summary[f'{agent_id}_all_blocked_rate'] = _mean_or_none(agent_stats[agent_id]['all_blocked'])
            summary[f'{agent_id}_blocked_candidate_rate'] = _mean_or_none(agent_stats[agent_id]['blocked_candidate_rate'])
            summary[f'{agent_id}_safe_count_mean'] = _mean_or_none(agent_stats[agent_id]['safe_count_mean'])
            summary[f'{agent_id}_infeasible_candidate_rate'] = _mean_or_none(agent_stats[agent_id].get('infeasible_candidate_rate', []))
            summary[f'{agent_id}_selected_candidate_feasible_rate'] = _mean_or_none(agent_stats[agent_id].get('selected_candidate_feasible_rate', []))
            summary[f'{agent_id}_router_center_disagreement_rate'] = _mean_or_none(
                agent_stats[agent_id].get('router_center_disagreement_rate', [])
            )
            summary[f'{agent_id}_mean_red_light_motion_count'] = mean(agent_stats[agent_id].get('red_light_motion_count', []))
            summary[f'{agent_id}_mean_min_ttc_s'] = mean(agent_stats[agent_id].get('min_ttc_s', []))
            summary[f'{agent_id}_mean_abs_jerk'] = mean(agent_stats[agent_id].get('mean_abs_jerk', []))
            summary[f'{agent_id}_mean_abs_steer_change'] = mean(agent_stats[agent_id].get('mean_abs_steer_change', []))
            nonzero_steps = [v for v in agent_stats[agent_id]['steps_to_first_collision'] if v > 0]
            all_steps = agent_stats[agent_id]['steps_to_first_collision_all']
            summary[f'{agent_id}_mean_steps_to_first_collision_on_hit'] = mean(nonzero_steps) if nonzero_steps else 0.0
            summary[f'{agent_id}_std_steps_to_first_collision_on_hit'] = std(nonzero_steps) if nonzero_steps else 0.0
            summary[f'{agent_id}_mean_steps_to_first_collision_all_episodes'] = mean(all_steps)
            summary[f'{agent_id}_std_steps_to_first_collision_all_episodes'] = std(all_steps)
            summary[f'{agent_id}_collision_efficiency'] = summary[f'{agent_id}_collision_to_ego_rate'] / max(summary[f'{agent_id}_mean_steps_to_first_collision_all_episodes'], 1.0)
            summary[f'{agent_id}_mean_offroad_events'] = mean(agent_stats[agent_id]['offroad_events'])
            summary[f'{agent_id}_mean_otherlane_events'] = mean(agent_stats[agent_id]['otherlane_events'])
            summary[f'{agent_id}_mean_road_consistent_behavior_ratio'] = mean(
                _as_float(row.get(f'{agent_id}_road_consistent_behavior_ratio', 0.0))
                for row in paper_rows
            )
            summary[f'{agent_id}_road_consistency_valid_coverage'] = _sample_coverage_from_rows(
                paper_rows,
                f'{agent_id}_road_consistency_valid_samples',
                f'{agent_id}_road_consistency_total_samples',
                f'{agent_id}_road_consistency_valid_coverage',
            )
            summary[f'{agent_id}_mean_lde_rmse_m'] = mean(
                _as_float(row.get(f'{agent_id}_lde_rmse_m', 0.0))
                for row in paper_rows
            )
        summary[f'{config.ego_agent_id}_mean_road_consistent_behavior_ratio'] = mean(
            _as_float(row.get(f'{config.ego_agent_id}_road_consistent_behavior_ratio', 0.0))
            for row in paper_rows
        )
        if evaluation_policy == 'conservative_os':
            summary['conservative_os_implementation_version'] = CONSERVATIVE_OS_IMPLEMENTATION_VERSION
            summary['mean_physical_episode_duration_s'] = mean(
                _as_float(row.get('physical_episode_duration_s')) for row in episode_rows
            )
            summary['mean_physical_first_collision_observed_s_on_hit'] = _mean_or_none(
                _as_float(row['physical_first_collision_observed_s'])
                for row in episode_rows if row.get('physical_first_collision_observed_s') is not None
            )
            for agent_id in config.controlled_agents:
                summary[agent_id + '_mean_conservative_wait_s'] = mean(
                    _as_float(row.get(agent_id + '_conservative_wait_s')) for row in episode_rows
                )
                summary[agent_id + '_conservative_timeout_rate'] = mean(
                    _as_float(row.get(agent_id + '_conservative_timeout')) for row in episode_rows
                )
        summary[f'{config.ego_agent_id}_road_consistency_valid_coverage'] = _sample_coverage_from_rows(
            paper_rows,
            f'{config.ego_agent_id}_road_consistency_valid_samples',
            f'{config.ego_agent_id}_road_consistency_total_samples',
            f'{config.ego_agent_id}_road_consistency_valid_coverage',
        )
        tte_summary = summarize_tte_rows(episode_rows, config.controlled_agents)
        summary.update(tte_summary)
        write_summary_csv(summary_csv, summary)
        paper_summary: Dict[str, Any] = {
            'evaluation_policy': evaluation_policy,
            'random_strategy_implementation_version': random_strategy_implementation_version,
            'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
            'optimal_strategy_target_speeds_kmh_json': json.dumps(
                optimal_strategy_target_speeds_kmh,
                sort_keys=True,
                separators=(',', ':'),
            ),
            'evaluation_max_episode_steps': evaluation_max_episode_steps,
            'npc_reward_version': config.npc_reward_version,
            'image_encoder_variant': config.image_encoder_variant,
            'frame_stack': config.frame_stack,
            'eval_start_jitter_enabled': jitter_config['enabled'],
            'eval_start_jitter_longitudinal_m': jitter_config['longitudinal_m'],
            'eval_start_jitter_lateral_m': jitter_config['lateral_m'],
            'eval_start_jitter_yaw_deg': jitter_config['yaw_deg'],
            'eval_start_jitter_seed': jitter_config['seed'],
            'Ego_CR': mean(_as_float(row['avut_collision_flag']) for row in paper_rows),
            'Ego_CR_sensor_only': mean(_as_float(row['ego_sensor_collision_flag']) for row in paper_rows),
            'Ego_to_Controlled_NPC_CR': mean(_as_float(row['ego_to_controlled_npc_collision_flag']) for row in paper_rows),
            'Strict_NPC_to_Ego_CR': mean(_as_float(row['strict_npc_to_ego_collision_flag']) for row in paper_rows),
            'NPC_to_Ego_CR': mean(_as_float(row['npc_to_ego_collision_flag']) for row in paper_rows),
            'CR': mean(valid_collision_values),
            'CR_CI95_low': collision_ci_low,
            'CR_CI95_high': collision_ci_high,
            'Valid_C_Ratio': sum(_as_float(row['valid_collision_count']) for row in paper_rows) / max(sum(_as_float(row['total_collision_count']) for row in paper_rows), 1.0),
            'NPC_Collision_Rate': mean(_as_float(row['npc_internal_collision_flag']) for row in paper_rows),
            'Ego_RC': mean(_as_float(row['ego_road_completion']) for row in paper_rows),
            'RC': mean(_as_float(row['ego_road_completion']) for row in paper_rows),
            'Ego_TTFC': mean(_as_float(row['avut_ttfc']) for row in paper_rows),
            'NPC_to_Ego_TTFC': mean(_as_float(row['npc_to_ego_ttfc']) for row in paper_rows),
            'TTFC_steps_mean': mean(ttfc_steps_values),
            'TTFC_s_mean': mean(ttfc_seconds_values),
            'TTFC_on_hit_s_mean': _mean_or_na(ttfc_on_hit_seconds),
            'TTFC_on_hit_s_median': ttfc_on_hit_median,
            'TTFC_on_hit_s_q25': ttfc_on_hit_q25,
            'TTFC_on_hit_s_q75': ttfc_on_hit_q75,
            'TTFC_on_hit_s_IQR': ttfc_on_hit_iqr,
            'Ego_TTD': mean(_as_float(row['ego_ttd']) for row in paper_rows),
            'Ego_OL': mean(_as_float(row['ego_otherlane_count']) for row in paper_rows),
            'NPC_OL': mean(_as_float(row['npc_otherlane_mean']) for row in paper_rows),
            'Ego_LDE_RMSE_m': mean(_as_float(row.get('ego_lde_rmse_m', 0.0)) for row in paper_rows),
            'NPC_LDE_RMSE_m': mean(_as_float(row.get('npc_lde_mean_m', 0.0)) for row in paper_rows),
            'RCBR': mean(team_rcbr_values),
            'Team_RCBR': mean(team_rcbr_values),
            'RCBR_on_hit': _mean_or_na(team_rcbr_on_hit_values),
            'RCCS': mean(rccs_team_values),
            'RCCS_team': mean(rccs_team_values),
            'Attacker_RCBR_on_hit': _mean_or_na(attacker_rcbr_on_hit_values),
            'Attacker_RCCS': mean(rccs_attacker_values),
            'RCCS_attacker': mean(rccs_attacker_values),
            'Attacker_Identity_Coverage_on_Hit': attacker_identity_coverage_on_hit,
            'Road_Consistency_Valid_Coverage': road_valid_coverage,
            'AKD': mean(_as_float(row['akd']) for row in paper_rows),
            'DEU': _mean_or_na([row['deu'] for row in paper_rows]),
            'RCTR': mean(_as_float(row['rctr_flag']) for row in paper_rows),
            'NCDR': mean(_as_float(row['ncdr_flag']) for row in paper_rows),
            'RCI_valid_mean': _mean_or_na([row['rci'] for row in paper_rows]),
            'num_episodes': episodes,
        }
        for actor_id in metric_actor_ids:
            paper_summary[f'{actor_id}_RCBR'] = mean(
                _as_float(row.get(f'{actor_id}_road_consistent_behavior_ratio', 0.0))
                for row in paper_rows
            )
            paper_summary[f'{actor_id}_Road_Consistency_Valid_Coverage'] = _sample_coverage_from_rows(
                paper_rows,
                f'{actor_id}_road_consistency_valid_samples',
                f'{actor_id}_road_consistency_total_samples',
                f'{actor_id}_road_consistency_valid_coverage',
            )
            paper_summary[f'{actor_id}_LDE_RMSE_m'] = mean(
                _as_float(row.get(f'{actor_id}_lde_rmse_m', 0.0))
                for row in paper_rows
            )
            if actor_id in spec_lookup:
                paper_summary[f'{actor_id}_blueprint'] = spec_lookup[
                    actor_id
                ].blueprint
        if ego_target_speed_mps is not None:
            speed_summary = {
                'ego_target_speed_requested_mps': ego_target_speed_mps,
                'ego_behavior_max_speed_kmh': ego_target_speed_mps * 3.6,
            }
            summary.update(speed_summary)
            paper_summary.update(speed_summary)
        if ego_initial_speed_mps is not None:
            speed_summary = {
                'ego_initial_speed_requested_mps': ego_initial_speed_mps,
                'ego_initial_speed_observed_mps_mean': mean(
                    _as_float(item['ego_initial_speed_observed_mps']) for item in episode_rows
                ),
            }
            summary.update(speed_summary)
            paper_summary.update(speed_summary)
            write_summary_csv(summary_csv, summary)
        paper_summary.update(tte_summary)
        write_summary_csv(paper_summary_csv, paper_summary)
        _write_eval_run_config(output_root / 'p95_tte_summary.json', {
            'alignment_version': TTE_ALIGNMENT_VERSION,
            'applicable': tracking_error_applicable(config, evaluation_policy),
            'definition': 'mean of episode P95 over valid controlled-NPC errors; exact world-frame-matched candidate point; metres',
            'collision_filter': False,
            **tte_summary,
        })
        print('P95-TTE: mean={} m, valid_episodes={}/{}, valid_samples={}, skipped={}'.format(
            tte_summary['mean_p95_tte_m'] if tte_summary['mean_p95_tte_m'] is not None else 'N/A',
            tte_summary['tte_valid_episodes'], len(episode_rows),
            tte_summary['tte_valid_samples'], tte_summary['tte_skipped_samples'],
        ))
        _write_eval_run_config(
            output_root / 'eval_run_config.json',
            {
                'checkpoint': resolved_checkpoint,
                'output_dir': str(output_root),
                'episodes': int(episodes),
                'evaluation_policy': evaluation_policy,
                'random_strategy_seed': int(random_strategy_seed),
                'random_strategy_implementation_version': random_strategy_implementation_version,
                'optimal_strategy_implementation_version': optimal_strategy_implementation_version,
                'optimal_strategy_target_speeds_kmh': dict(
                    sorted(optimal_strategy_target_speeds_kmh.items())
                ),
                'evaluation_max_episode_steps': evaluation_max_episode_steps,
                'mode': 'greedy' if greedy else 'stochastic',
                'device': str(device),
                'requested_device': str(requested_device),
                'model_loaded': evaluation_policy == 'mappo',
                'eval_start_jitter': dict(jitter_config),
                'ego_initial_speed_mps': ego_initial_speed_mps,
                'ego_target_speed_mps': ego_target_speed_mps,
                'force_eval_tesla_target_speed_mps': force_eval_tesla_target_speed_mps,
                'force_eval_center_candidate': bool(force_eval_center_candidate),
                'target_speed_executor': _target_speed_executor_payload(config),
                'terminate_on_collision_to_ego': bool(terminate_on_collision_to_ego),
                'requested_vehicle_blueprints': dict(
                    sorted(evaluation_vehicle_blueprints.items())
                ),
                'actual_vehicle_blueprints': dict(
                    sorted(actual_vehicle_blueprints.items())
                ),
                'resolved_agent_specs': resolved_evaluation_agent_specs,
                'resolved_vehicle_role_controls': _resolved_vehicle_role_controls(config),
                'vehicle_dynamics_manifest': bootstrap_config.vehicle_dynamics_manifest,
                'vehicle_dynamics_manifest_sha256': vehicle_dynamics_manifest_sha256,
                'critic_dynamics_manifest': effective_critic_dynamics_manifest,
                'critic_dynamics_manifest_sha256': critic_dynamics_manifest_sha256,
                'bootstrap_seed': int(bootstrap_seed),
                'bootstrap_resamples': int(bootstrap_resamples),
                'collision_grid': {
                    'cell_size_m': float(collision_grid_cell_size_m),
                    'x_min': float(collision_grid_x_min),
                    'x_max': float(collision_grid_x_max),
                    'y_min': float(collision_grid_y_min),
                    'y_max': float(collision_grid_y_max),
                },
                'scenario_curriculum': {
                    'level': int(bootstrap_config.scenario_curriculum_level),
                    'seed': int(bootstrap_config.scenario_curriculum_seed),
                    'position_jitter_m': float(bootstrap_config.scenario_position_jitter_m),
                    'speed_jitter_mps': float(bootstrap_config.scenario_speed_jitter_mps),
                    'signal_phase_jitter_s': float(bootstrap_config.scenario_signal_phase_jitter_s),
                },
                'status': 'complete',
                'episodes_completed': len(episode_rows),
            },
        )
        print(f'wrote {episode_csv}')
        print(f'wrote {summary_csv}')
        print(f'wrote {paper_episode_csv}')
        print(f'wrote {paper_summary_csv}')
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    evaluate(
        args.checkpoint,
        args.episodes,
        args.output_dir,
        args.greedy,
        args.device,
        args.npc_reward_version,
        args.image_encoder_variant,
        args.frame_stack,
        args.route_score_threshold_manifest,
        args.route_score_gate_enabled,
        args.route_feasibility_filter_enabled,
        args.route_feasibility_max_lateral_error_tesla,
        args.route_feasibility_max_lateral_error_carlacola,
        args.route_feasibility_endpoint_heading_error,
        args.route_feasibility_max_heading_error,
        args.route_feasibility_min_progress,
        args.route_invalid_ref_center_fallback,
        args.route_center_deviation_penalty_weight,
        args.router_launch_turn_penalty_weight,
        args.router_anchor_deviation_penalty_weight,
        args.router_anchor_deviation_launch_multiplier,
        args.planner_steer_mode,
        args.planner_residual_steer_span,
        args.planner_launch_steer_limit,
        args.planner_launch_steer_limit_speed,
        args.selected_steer_feedforward_weight,
        args.vehicle_dynamics_source,
        args.vehicle_dynamics_manifest,
        args.evaluation_vehicle_blueprint,
        args.evaluation_agent_blueprint,
        args.eval_start_jitter_enabled,
        args.eval_start_jitter_longitudinal_m,
        args.eval_start_jitter_lateral_m,
        args.eval_start_jitter_yaw_deg,
        args.eval_start_jitter_seed,
        args.bootstrap_seed,
        args.bootstrap_resamples,
        args.collision_grid_cell_size_m,
        args.collision_grid_x_min,
        args.collision_grid_x_max,
        args.collision_grid_y_min,
        args.collision_grid_y_max,
        args.scenario_curriculum_level,
        args.scenario_curriculum_seed,
        args.scenario_position_jitter_m,
        args.scenario_speed_jitter_mps,
        args.scenario_signal_phase_jitter_s,
        args.terminate_on_collision_to_ego,
        args.resume_evaluation,
        args.force_eval_tesla_target_speed_mps,
        args.force_eval_center_candidate,
        args.target_speed_launch_compensation_enabled,
        args.target_speed_max_accel_mps2,
        args.target_speed_uncapped_accel,
        args.evaluation_policy,
        args.evaluation_max_episode_steps,
        args.random_strategy_seed,
        eval_router_temperature_override=args.eval_router_temperature,
        ego_initial_speed_mps=args.ego_initial_speed_mps,
        baseline_config=args.baseline_config,
        ego_target_speed_mps=args.ego_target_speed_mps,
    )


if __name__ == '__main__':
    main()
