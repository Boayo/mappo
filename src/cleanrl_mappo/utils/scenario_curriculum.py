from __future__ import annotations

import random
from typing import Mapping, Sequence


def sample_curriculum_instance(
    *,
    level: int,
    seed: int,
    episode_index: int,
    controlled_actor_ids: Sequence[str],
    base_speeds_mps: Mapping[str, float],
    position_jitter_m: float,
    speed_jitter_mps: float,
    signal_phase_jitter_s: float,
) -> dict[str, object]:
    level = int(level)
    if level not in {0, 1, 2}:
        raise ValueError("curriculum level must be 0, 1, or 2")
    position_bound = max(0.0, float(position_jitter_m)) if level >= 1 else 0.0
    speed_bound = max(0.0, float(speed_jitter_mps)) if level >= 2 else 0.0
    # Continuous signal-phase jitter is intentionally disabled.  If the L2
    # preflight lacks both red and green arrivals, it switches to separate
    # deterministic discrete templates instead.
    phase_bound = 0.0
    position_offsets: dict[str, float] = {}
    speed_offsets: dict[str, float] = {}
    for actor_id in controlled_actor_ids:
        actor_id = str(actor_id)
        position_rng = random.Random(f"position:{int(seed)}:{int(episode_index)}:{actor_id}")
        speed_rng = random.Random(f"speed:{int(seed)}:{int(episode_index)}:{actor_id}")
        position_offsets[actor_id] = position_rng.uniform(-position_bound, position_bound) if position_bound else 0.0
        raw_speed_offset = speed_rng.uniform(-speed_bound, speed_bound) if speed_bound else 0.0
        base_speed = max(0.0, float(base_speeds_mps.get(actor_id, 0.0)))
        speed_offsets[actor_id] = max(-base_speed, raw_speed_offset)
    phase_offset = 0.0
    initial_pattern_shift = 0
    return {
        "curriculum_level": level,
        "seed": int(seed),
        "episode_index": int(episode_index),
        "position_jitter_m": position_bound,
        "position_offsets_m": position_offsets,
        "speed_offsets_mps": speed_offsets,
        "signal_phase_offset_s": phase_offset,
        "signal_initial_pattern_shift": initial_pattern_shift,
    }
