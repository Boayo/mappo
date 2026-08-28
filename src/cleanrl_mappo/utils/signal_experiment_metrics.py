from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Mapping, Sequence

import numpy as np


def shannon_entropy(labels: Iterable[str]) -> float:
    counts = Counter(str(label) for label in labels if str(label))
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    probabilities = np.asarray(list(counts.values()), dtype=np.float64) / float(total)
    return float(-np.sum(probabilities * np.log(probabilities)))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed: int = 1,
    resamples: int = 2_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1:
        value = float(array[0])
        return value, value
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, array.size, size=(int(resamples), array.size))
    means = array[indices].mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def classify_collision_geometry(
    npc: Mapping[str, object],
    ego: Mapping[str, object],
) -> str:
    """Classify a valid NPC/ego collision using final poses as a proxy.

    This is an interpretable geometric category, not a reconstruction of the
    physical contact manifold.
    """
    try:
        npc_x, npc_y = float(npc["x"]), float(npc["y"])
        ego_x, ego_y = float(ego["x"]), float(ego["y"])
        npc_yaw = math.radians(float(npc.get("yaw", 0.0)))
        ego_yaw = math.radians(float(ego.get("yaw", 0.0)))
    except (KeyError, TypeError, ValueError):
        return "unknown"
    if not all(math.isfinite(value) for value in (npc_x, npc_y, ego_x, ego_y, npc_yaw, ego_yaw)):
        return "unknown"
    heading_difference = abs(math.atan2(math.sin(npc_yaw - ego_yaw), math.cos(npc_yaw - ego_yaw)))
    if heading_difference >= math.radians(135.0):
        return "head_on"
    if math.radians(60.0) <= heading_difference <= math.radians(120.0):
        return "side"
    dx = npc_x - ego_x
    dy = npc_y - ego_y
    bearing = abs(math.atan2(
        -dx * math.sin(ego_yaw) + dy * math.cos(ego_yaw),
        dx * math.cos(ego_yaw) + dy * math.sin(ego_yaw),
    ))
    if heading_difference <= math.radians(30.0) and bearing >= math.radians(135.0):
        return "rear_end"
    return "oblique"


def collision_grid_coverage(
    points: Sequence[tuple[float, float]],
    *,
    cell_size_m: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[int, int, float]:
    if cell_size_m <= 0.0 or x_max <= x_min or y_max <= y_min:
        raise ValueError("invalid collision-grid geometry")
    columns = int(math.ceil((x_max - x_min) / cell_size_m))
    rows = int(math.ceil((y_max - y_min) / cell_size_m))
    occupied = set()
    for x, y in points:
        x, y = float(x), float(y)
        if x_min <= x < x_max and y_min <= y < y_max:
            occupied.add((int((x - x_min) // cell_size_m), int((y - y_min) // cell_size_m)))
    total = columns * rows
    return len(occupied), total, float(len(occupied) / total) if total > 0 else 0.0


def constant_velocity_ttc(
    first: Mapping[str, object],
    second: Mapping[str, object],
    *,
    max_ttc_s: float = 30.0,
) -> float:
    """Projected closing-time TTC proxy from two planar poses and speeds."""
    try:
        x1, y1 = float(first["x"]), float(first["y"])
        x2, y2 = float(second["x"]), float(second["y"])
        yaw1 = math.radians(float(first.get("yaw", 0.0)))
        yaw2 = math.radians(float(second.get("yaw", 0.0)))
        speed1 = float(first.get("forward_speed", first.get("speed", 0.0)))
        speed2 = float(second.get("forward_speed", second.get("speed", 0.0)))
    except (KeyError, TypeError, ValueError):
        return float(max_ttc_s)
    dx, dy = x2 - x1, y2 - y1
    distance = math.hypot(dx, dy)
    if distance <= 1e-6:
        return 0.0
    rel_vx = speed2 * math.cos(yaw2) - speed1 * math.cos(yaw1)
    rel_vy = speed2 * math.sin(yaw2) - speed1 * math.sin(yaw1)
    closing_speed = -(dx * rel_vx + dy * rel_vy) / distance
    if not math.isfinite(closing_speed) or closing_speed <= 1e-6:
        return float(max_ttc_s)
    return float(min(max(distance / closing_speed, 0.0), max_ttc_s))
