"""Execution adapters; direct actions never invoke trajectory prediction or scoring."""
from dataclasses import fields

import torch

from .candidate_generator import CandidateBatch


def execution_batch(config, generator, current_states, macro_actions, *, planner_refs=None,
                    backend_actions=None):
    if config.candidate_generation_enabled:
        return generator.generate(current_states, macro_actions, planner_refs=planner_refs,
                                  backend_actions=backend_actions)
    if config.route_control_mode != "target_speed_route" or config.route_follower_execution_mode != "route_only":
        raise ValueError("Direct execution supports the formal target_speed_route/route_only action contract only")
    # Reuse the existing planner anchor and residual scaling, including its
    # invalid-reference fallback. No candidate offsets, kinematic rollout,
    # observation prediction, or selected-trajectory tracking is performed.
    raw = backend_actions.clamp(-1, 1)
    base = generator._anchored_macro_steer(current_states, torch.zeros_like(raw[..., 1:2]), planner_refs)
    steer = (base.squeeze(-1) + raw[..., 1] * config.rl_steer_residual_span).clamp(-1, 1)
    # Compatibility storage for existing training diagnostics ONLY. These are
    # invalid records, not one-candidate trajectories. Keep the configured axis
    # size; no state is predicted and these records must never become TTE refs.
    shape = (*current_states.shape[:2], config.num_candidates, 1)
    zero = current_states.new_zeros((*shape, 4))
    batch = CandidateBatch(zero, torch.full_like(zero[..., :3], float('nan')), zero,
                           torch.zeros(shape, dtype=torch.bool, device=zero.device),
                           anchor_steers=steer)
    batch.direct_controls = torch.stack([macro_actions[..., 0], steer], dim=-1)
    return batch


def unscored_routing(obs, valid):
    """Shape-compatible unavailable score diagnostics, with a fixed center index."""
    from .dynamics_router_routeaware import RouteAwareDynamicsBatchResult
    shape = obs.shape[:3]
    score = obs.new_zeros(shape)
    agent = score[..., 0]
    index = torch.full_like(agent, shape[-1] // 2, dtype=torch.long)
    selected_names = {f.name for f in fields(RouteAwareDynamicsBatchResult)
                      if f.name.startswith('selected_')}
    result = {}
    for field in fields(RouteAwareDynamicsBatchResult):
        name = field.name
        if name in {'best_candidate_idx', 'selected_candidate_idx'}:
            result[name] = index
        elif name in {'planner_ref_valid', 'center_fallback', 'all_blocked'}:
            result[name] = torch.zeros_like(agent, dtype=torch.bool)
        elif name in {'safe_mask', 'route_feasible_mask'}:
            result[name] = torch.ones_like(score, dtype=torch.bool)
        elif name in selected_names or name in {'safe_candidate_count', 'selection_entropy'}:
            result[name] = agent.clone()
        elif name in {'step_scores', 'lateral_error'}:
            result[name] = obs.new_zeros(obs.shape[:-1])
        else:
            result[name] = score.clone()
    result['safe_candidate_count'] = torch.full_like(agent, shape[-1])
    result['center_deviation'] = (torch.arange(shape[-1], device=obs.device) - shape[-1] // 2).abs().expand(shape)
    result['selection_probs'].scatter_(-1, index.unsqueeze(-1), 1)
    result['selected_candidate_prob'] = torch.ones_like(agent)
    return RouteAwareDynamicsBatchResult(**result)
