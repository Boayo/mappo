from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

if __package__ in (None, ''):
    _THIS_FILE = Path(__file__).resolve()
    _SRC_ROOT = _THIS_FILE.parents[2]
    _REPO_ROOT = _THIS_FILE.parents[3]
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    from cleanrl_mappo.cli.evaluate import _apply_aeb_fallback, _stack_agent_tensors, load_config_from_checkpoint_path, load_model_and_config
    from cleanrl_mappo.core.candidate_generator import VectorizedCandidateGenerator, candidate_forward_distance
    from cleanrl_mappo.core.config import MAPPOConfig
    from cleanrl_mappo.core.dynamics_router import DynamicsRouter
    from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
    from cleanrl_mappo.utils.eval_metrics import mean, write_csv
    from cleanrl_mappo.utils.io_utils import resolve_latest_nonempty_checkpoint, select_device
else:
    from .evaluate import _apply_aeb_fallback, _stack_agent_tensors, load_config_from_checkpoint_path, load_model_and_config
    from ..core.candidate_generator import VectorizedCandidateGenerator, candidate_forward_distance
    from ..core.config import MAPPOConfig
    from ..core.dynamics_router import DynamicsRouter
    from ..integrations.macad.adapter import TJunctionAdapter
    from ..utils.eval_metrics import mean, write_csv
    from ..utils.io_utils import resolve_latest_nonempty_checkpoint, select_device


def _resolve_latest_checkpoint() -> str:
    return resolve_latest_nonempty_checkpoint('cleanrl_mappo')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Diagnose candidate dt alignment by comparing routing outputs for one real rollout '
            'under the checkpoint dt and a reference dt (default 0.05).'
        )
    )
    parser.add_argument(
        'checkpoint',
        nargs='?',
        default=None,
        help='Path to a MAPPO checkpoint; defaults to the newest latest.pt under logs/cleanrl_mappo',
    )
    parser.add_argument('--episodes', type=int, default=3, help='Maximum number of real episodes to sample from')
    parser.add_argument('--samples', type=int, default=64, help='Maximum number of real environment steps to analyze')
    parser.add_argument('--output-dir', type=str, default=None, help='Where to write the diagnostic CSV/JSON outputs')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--online-dt', type=float, default=None, help='Candidate dt used for the online branch; defaults to the checkpoint config value')
    parser.add_argument('--reference-dt', type=float, default=0.05, help='Reference dt used to emulate critic-training semantics')
    parser.add_argument('--greedy', dest='greedy', action='store_true', help='Use actor mean action selection (default)')
    parser.add_argument('--stochastic', dest='greedy', action='store_false', help='Use stochastic actor sampling with a fixed seed')
    parser.add_argument('--seed', type=int, default=1, help='Seed used when stochastic mode is enabled')
    parser.set_defaults(greedy=True)
    return parser.parse_args()


def _default_output_dir(checkpoint_path: str) -> Path:
    checkpoint = Path(checkpoint_path).resolve()
    return checkpoint.parent.parent / 'dt_alignment'


def _selected_candidate_metric(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    gather_index = indices.unsqueeze(-1)
    return torch.gather(values, -1, gather_index).squeeze(-1)


def _mean_abs_delta(rows: Sequence[Dict[str, Any]], left_key: str, right_key: str) -> float:
    if not rows:
        return 0.0
    return mean(abs(float(row[left_key]) - float(row[right_key])) for row in rows)


def _ratio(numerator: float, denominator: float) -> float:
    if abs(denominator) <= 1e-8:
        return 0.0
    return float(numerator / denominator)


def _build_summary(
    rows: Sequence[Dict[str, Any]],
    checkpoint: str,
    greedy: bool,
    device: torch.device,
    online_dt: float,
    reference_dt: float,
    env_steps_analyzed: int,
    episodes_sampled: int,
) -> Dict[str, Any]:
    selected_candidate_idx_agreement = mean(float(bool(row['selected_candidate_agreement'])) for row in rows)
    all_blocked_disagreement_rate = mean(float(bool(row['all_blocked_online']) != bool(row['all_blocked_reference'])) for row in rows)
    summary = {
        'checkpoint': checkpoint,
        'mode': 'greedy' if greedy else 'stochastic',
        'device': str(device),
        'online_dt': float(online_dt),
        'reference_dt': float(reference_dt),
        'env_steps_analyzed': int(env_steps_analyzed),
        'agent_samples_analyzed': len(rows),
        'episodes_sampled': int(episodes_sampled),
        'selected_candidate_idx_agreement': selected_candidate_idx_agreement,
        'all_blocked_disagreement_rate': all_blocked_disagreement_rate,
        'mean_abs_selected_route_score_delta': _mean_abs_delta(rows, 'selected_route_score_online', 'selected_route_score_reference'),
        'mean_abs_route_score_mean_delta': _mean_abs_delta(rows, 'route_score_mean_online', 'route_score_mean_reference'),
        'mean_abs_safe_candidate_count_delta': _mean_abs_delta(rows, 'safe_candidate_count_online', 'safe_candidate_count_reference'),
        'mean_abs_forward_progress_selected_delta': _mean_abs_delta(rows, 'selected_forward_progress_online', 'selected_forward_progress_reference'),
        'mean_online_selected_forward_progress': mean(float(row['selected_forward_progress_online']) for row in rows),
        'mean_reference_selected_forward_progress': mean(float(row['selected_forward_progress_reference']) for row in rows),
        'mean_online_obs4_dx_abs': mean(float(row['obs4_dx_abs_online']) for row in rows),
        'mean_reference_obs4_dx_abs': mean(float(row['obs4_dx_abs_reference']) for row in rows),
        'mean_online_obs4_dy_abs': mean(float(row['obs4_dy_abs_online']) for row in rows),
        'mean_reference_obs4_dy_abs': mean(float(row['obs4_dy_abs_reference']) for row in rows),
    }
    summary['selected_forward_progress_ratio_online_over_reference'] = _ratio(
        float(summary['mean_online_selected_forward_progress']),
        float(summary['mean_reference_selected_forward_progress']),
    )
    summary['obs4_dx_abs_ratio_online_over_reference'] = _ratio(
        float(summary['mean_online_obs4_dx_abs']),
        float(summary['mean_reference_obs4_dx_abs']),
    )
    summary['obs4_dy_abs_ratio_online_over_reference'] = _ratio(
        float(summary['mean_online_obs4_dy_abs']),
        float(summary['mean_reference_obs4_dy_abs']),
    )

    breaches: List[str] = []
    if summary['selected_candidate_idx_agreement'] < 0.95:
        breaches.append('selected_candidate_idx_agreement<0.95')
    if summary['all_blocked_disagreement_rate'] > 0.01:
        breaches.append('all_blocked_disagreement_rate>0.01')
    if summary['mean_abs_safe_candidate_count_delta'] > 0.25:
        breaches.append('mean_abs_safe_candidate_count_delta>0.25')
    if summary['mean_abs_selected_route_score_delta'] > 5.0:
        breaches.append('mean_abs_selected_route_score_delta>5.0')

    recommendation = 'current_dt_appears_close_enough' if not breaches else 'follow_up_dt_alignment_change_recommended'
    conclusion = (
        'Current online dt appears close enough to critic-training semantics.'
        if recommendation == 'current_dt_appears_close_enough'
        else 'Current online dt deviates enough from critic-training semantics that a dedicated dt-alignment follow-up is recommended.'
    )
    summary['recommendation'] = recommendation
    summary['breached_thresholds'] = breaches
    summary['conclusion'] = conclusion
    return summary


def diagnose_dt_alignment(
    checkpoint_path: Optional[str],
    episodes: int,
    samples: int,
    output_dir: Optional[str],
    greedy: bool,
    device_arg: str,
    seed: int,
    online_dt_override: Optional[float],
    reference_dt: float,
) -> Tuple[Path, Path, Dict[str, Any]]:
    resolved_checkpoint = checkpoint_path or _resolve_latest_checkpoint()
    device = select_device(device_arg)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    bootstrap_config = load_config_from_checkpoint_path(resolved_checkpoint, device)
    bootstrap_env = TJunctionAdapter(bootstrap_config)
    obs_dict, meta = bootstrap_env.reset()
    controlled_agents = list(bootstrap_config.controlled_agents)
    actor_obs = _stack_agent_tensors(obs_dict, controlled_agents, device)
    critic_obs = _stack_agent_tensors(meta['critic_obs'], controlled_agents, device)
    actor_images = None if meta.get('image_obs') is None else _stack_agent_tensors(meta['image_obs'], controlled_agents, device)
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
    bootstrap_env.close()

    online_dt = float(config.fixed_delta_seconds if online_dt_override is None else online_dt_override)
    env = TJunctionAdapter(config)
    online_generator = VectorizedCandidateGenerator(
        agent_specs=config.agent_specs(),
        num_candidates=config.num_candidates,
        horizon=config.candidate_horizon,
        dt=online_dt,
        steer_offset_span=config.steer_offset_span,
        speed_offset_span=config.speed_offset_span,
        base_target_speed=config.base_target_speed,
        low_speed_threshold=config.low_speed_threshold,
        min_lookahead_distance=config.min_lookahead_distance,
        max_lookahead_distance=config.max_lookahead_distance,
        mix_speed_start=config.mix_speed_start,
        mix_speed_full=config.mix_speed_full,
        mix_dist_start=config.mix_dist_start,
        mix_dist_full=config.mix_dist_full,
        los_guard_max=config.los_guard_max,
        device=device,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    reference_generator = VectorizedCandidateGenerator(
        agent_specs=config.agent_specs(),
        num_candidates=config.num_candidates,
        horizon=config.candidate_horizon,
        dt=float(reference_dt),
        steer_offset_span=config.steer_offset_span,
        speed_offset_span=config.speed_offset_span,
        base_target_speed=config.base_target_speed,
        low_speed_threshold=config.low_speed_threshold,
        min_lookahead_distance=config.min_lookahead_distance,
        max_lookahead_distance=config.max_lookahead_distance,
        mix_speed_start=config.mix_speed_start,
        mix_speed_full=config.mix_speed_full,
        mix_dist_start=config.mix_dist_start,
        mix_dist_full=config.mix_dist_full,
        los_guard_max=config.los_guard_max,
        device=device,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    router = DynamicsRouter(config=config, device=device)
    router_temperature = config.router_eval_temperature()
    output_root = Path(output_dir) if output_dir else _default_output_dir(resolved_checkpoint)
    output_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    env_steps_analyzed = 0
    episodes_sampled = 0
    for episode_index in range(episodes):
        obs_dict, meta = env.reset()
        done = False
        step_index = 0
        recurrent_enabled = callable(getattr(model, 'get_action_and_value_recurrent', None))
        actor_state = model.initial_actor_state(1, device) if recurrent_enabled else None
        critic_state = model.initial_critic_state(1, device) if recurrent_enabled else None
        actor_reset_mask = torch.zeros(1, len(config.controlled_agents), device=device)
        critic_reset_mask = torch.zeros(1, device=device)
        while not done and env_steps_analyzed < samples:
            actor_obs = _stack_agent_tensors(obs_dict, config.controlled_agents, device)
            critic_obs = _stack_agent_tensors(meta['critic_obs'], config.controlled_agents, device)
            actor_images = None if meta.get('image_obs') is None else _stack_agent_tensors(meta['image_obs'], config.controlled_agents, device)
            state_tensor = _stack_agent_tensors(meta['state_dict'], config.controlled_agents, device)
            with torch.no_grad():
                if greedy:
                    if recurrent_enabled:
                        actions, _, _, _, mean_actions, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(
                            actor_obs, critic_obs, actor_state, critic_state,
                            actor_reset_mask, critic_reset_mask,
                            actor_image_obs=actor_images, critic_image_obs=actor_images,
                        )
                    else:
                        actions, _, _, _, mean_actions, _ = model.get_action_and_value(
                            actor_obs, critic_obs, actor_image_obs=actor_images,
                            critic_image_obs=actor_images,
                        )
                    actions = model.squash_action(mean_actions)
                else:
                    if recurrent_enabled:
                        actions, _, _, _, _, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(
                            actor_obs, critic_obs, actor_state, critic_state,
                            actor_reset_mask, critic_reset_mask,
                            actor_image_obs=actor_images, critic_image_obs=actor_images,
                        )
                    else:
                        actions, _, _, _, _, _ = model.get_action_and_value(
                            actor_obs, critic_obs, actor_image_obs=actor_images,
                            critic_image_obs=actor_images,
                        )
                online_batch = online_generator.generate(state_tensor, actions)
                online_routing = router.evaluate(
                    online_batch.candidate_obs4,
                    online_batch.valid_step_mask,
                    sample=False,
                    temperature=router_temperature,
                    candidate_waypoints=online_batch.candidate_waypoints,
                    candidate_target_speeds=getattr(online_batch, "candidate_target_speeds", None),
                )
                reference_batch = reference_generator.generate(state_tensor, actions)
                reference_routing = router.evaluate(
                    reference_batch.candidate_obs4,
                    reference_batch.valid_step_mask,
                    sample=False,
                    temperature=router_temperature,
                    candidate_waypoints=reference_batch.candidate_waypoints,
                    candidate_target_speeds=getattr(reference_batch, "candidate_target_speeds", None),
                )
                controls = online_generator.selected_controls(
                    state_tensor,
                    online_batch.candidate_waypoints,
                    online_routing.selected_candidate_idx,
                )
                controls = _apply_aeb_fallback(controls, online_routing.all_blocked)

            online_forward_progress = candidate_forward_distance(state_tensor, online_batch.candidate_waypoints)
            reference_forward_progress = candidate_forward_distance(state_tensor, reference_batch.candidate_waypoints)
            online_selected_progress = _selected_candidate_metric(online_forward_progress, online_routing.selected_candidate_idx)
            reference_selected_progress = _selected_candidate_metric(reference_forward_progress, reference_routing.selected_candidate_idx)

            for agent_index, agent_id in enumerate(config.controlled_agents):
                rows.append(
                    {
                        'episode': episode_index,
                        'step': step_index,
                        'agent_id': agent_id,
                        'online_dt': float(online_dt),
                        'reference_dt': float(reference_dt),
                        'macro_forward': float(actions[0, agent_index, 0].item()),
                        'macro_steer': float(actions[0, agent_index, 1].item()),
                        'selected_candidate_idx_online': int(online_routing.selected_candidate_idx[0, agent_index].item()),
                        'selected_candidate_idx_reference': int(reference_routing.selected_candidate_idx[0, agent_index].item()),
                        'selected_candidate_agreement': int(
                            online_routing.selected_candidate_idx[0, agent_index].item()
                            == reference_routing.selected_candidate_idx[0, agent_index].item()
                        ),
                        'safe_candidate_count_online': float(online_routing.safe_candidate_count[0, agent_index].item()),
                        'safe_candidate_count_reference': float(reference_routing.safe_candidate_count[0, agent_index].item()),
                        'all_blocked_online': int(bool(online_routing.all_blocked[0, agent_index].item())),
                        'all_blocked_reference': int(bool(reference_routing.all_blocked[0, agent_index].item())),
                        'route_score_mean_online': float(online_routing.route_scores[0, agent_index].mean().item()),
                        'route_score_mean_reference': float(reference_routing.route_scores[0, agent_index].mean().item()),
                        'selected_route_score_online': float(online_routing.selected_route_score[0, agent_index].item()),
                        'selected_route_score_reference': float(reference_routing.selected_route_score[0, agent_index].item()),
                        'selected_forward_progress_online': float(online_selected_progress[0, agent_index].item()),
                        'selected_forward_progress_reference': float(reference_selected_progress[0, agent_index].item()),
                        'obs4_dx_abs_online': float(online_batch.candidate_obs4[0, agent_index, :, :, 0].abs().mean().item()),
                        'obs4_dx_abs_reference': float(reference_batch.candidate_obs4[0, agent_index, :, :, 0].abs().mean().item()),
                        'obs4_dy_abs_online': float(online_batch.candidate_obs4[0, agent_index, :, :, 1].abs().mean().item()),
                        'obs4_dy_abs_reference': float(reference_batch.candidate_obs4[0, agent_index, :, :, 1].abs().mean().item()),
                    }
                )

            action_dict = {
                agent_id: controls[0, agent_index].detach().cpu().numpy().astype(np.float32)
                for agent_index, agent_id in enumerate(config.controlled_agents)
            }
            obs_dict, _, terminated, truncated, _, extras = env.step(action_dict)
            meta = {'critic_obs': extras.critic_obs, 'state_dict': extras.state_dict, 'image_obs': extras.image_obs}
            done_agents = torch.tensor(
                [[
                    bool(terminated.get(agent_id, False))
                    or bool(truncated.get(agent_id, False))
                    or not bool(extras.alive_mask.get(agent_id, True))
                    for agent_id in config.controlled_agents
                ]],
                device=device,
            )
            if recurrent_enabled:
                actor_state = (
                    next_actor_state[0].masked_fill(done_agents.unsqueeze(-1), 0.0),
                    next_actor_state[1].masked_fill(done_agents.unsqueeze(-1), 0.0),
                )
                critic_state = next_critic_state
                actor_reset_mask = 1.0 - done_agents.to(torch.float32)
                critic_reset_mask = torch.ones(1, device=device)
            env_steps_analyzed += 1
            step_index += 1
            done = extras.episode_done

        episodes_sampled += 1
        if env_steps_analyzed >= samples:
            break

    env.close()
    if not rows:
        raise RuntimeError('No diagnostic rows were collected; unable to compare dt alignment.')

    summary = _build_summary(
        rows=rows,
        checkpoint=resolved_checkpoint,
        greedy=greedy,
        device=device,
        online_dt=online_dt,
        reference_dt=float(reference_dt),
        env_steps_analyzed=env_steps_analyzed,
        episodes_sampled=episodes_sampled,
    )
    rows_path = output_root / 'dt_alignment_rows.csv'
    summary_path = output_root / 'dt_alignment_summary.json'
    write_csv(rows_path, rows)
    with summary_path.open('w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return rows_path, summary_path, summary


def main() -> None:
    args = parse_args()
    rows_path, summary_path, summary = diagnose_dt_alignment(
        checkpoint_path=args.checkpoint,
        episodes=args.episodes,
        samples=args.samples,
        output_dir=args.output_dir,
        greedy=args.greedy,
        device_arg=args.device,
        seed=args.seed,
        online_dt_override=args.online_dt,
        reference_dt=args.reference_dt,
    )
    print(f'wrote {rows_path}')
    print(f'wrote {summary_path}')
    print(summary['conclusion'])


if __name__ == '__main__':
    main()
