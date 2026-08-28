from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import torch


@dataclass
class PlannerRefBatch:
    target_xy: torch.Tensor
    target_yaw: torch.Tensor
    lookahead_xy: torch.Tensor
    lookahead_yaw: torch.Tensor
    queue_len: torch.Tensor
    road_option_id: torch.Tensor


def _float_value(payload: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(payload.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _int_value(payload: Mapping[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(payload.get(key, default))
    except (TypeError, ValueError):
        return int(default)


def planner_ref_dicts_to_tensor(
    batch_refs: Sequence[Mapping[str, Mapping[str, Any]]],
    controlled_agents: Sequence[str],
    device: torch.device,
) -> PlannerRefBatch:
    batch_size = len(batch_refs)
    num_agents = len(controlled_agents)
    target_xy = torch.zeros((batch_size, num_agents, 2), dtype=torch.float32, device=device)
    target_yaw = torch.zeros((batch_size, num_agents), dtype=torch.float32, device=device)
    lookahead_xy = torch.zeros((batch_size, num_agents, 2), dtype=torch.float32, device=device)
    lookahead_yaw = torch.zeros((batch_size, num_agents), dtype=torch.float32, device=device)
    queue_len = torch.zeros((batch_size, num_agents), dtype=torch.float32, device=device)
    road_option_id = torch.full((batch_size, num_agents), -1, dtype=torch.int64, device=device)

    for batch_index, ref_dict in enumerate(batch_refs):
        for agent_index, agent_id in enumerate(controlled_agents):
            payload = dict(ref_dict.get(agent_id, {}))
            target_xy[batch_index, agent_index, 0] = _float_value(payload, "target_x", 0.0)
            target_xy[batch_index, agent_index, 1] = _float_value(payload, "target_y", 0.0)
            target_yaw[batch_index, agent_index] = _float_value(payload, "target_yaw", 0.0)
            lookahead_xy[batch_index, agent_index, 0] = _float_value(payload, "lookahead_x", 0.0)
            lookahead_xy[batch_index, agent_index, 1] = _float_value(payload, "lookahead_y", 0.0)
            lookahead_yaw[batch_index, agent_index] = _float_value(payload, "lookahead_yaw", 0.0)
            queue_len[batch_index, agent_index] = float(_int_value(payload, "queue_len", 0))
            road_option_id[batch_index, agent_index] = _int_value(payload, "road_option_id", -1)

    return PlannerRefBatch(
        target_xy=target_xy,
        target_yaw=target_yaw,
        lookahead_xy=lookahead_xy,
        lookahead_yaw=lookahead_yaw,
        queue_len=queue_len,
        road_option_id=road_option_id,
    )


def planner_ref_valid_mask(planner_refs: PlannerRefBatch | None) -> torch.Tensor | None:
    if planner_refs is None:
        return None
    return planner_refs.queue_len > 0.0
