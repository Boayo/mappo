from __future__ import annotations

from typing import Any


def make_env(env_id: str) -> Any:
    import gym
    import cleanrl_mappo.runtime  # noqa: F401

    return gym.make(env_id)
