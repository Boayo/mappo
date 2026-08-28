from __future__ import annotations

import torch

from baselines.rps_mappo.recurrent_buffer import RecurrentRolloutBuffer


def make_buffer(length: int = 5) -> RecurrentRolloutBuffer:
    return RecurrentRolloutBuffer(
        rollout_length=length,
        num_envs=1,
        num_agents=2,
        actor_obs_dim=3,
        critic_obs_dim=4,
        action_dim=2,
        frame_stack=3,
        visual_feature_dim=512,
        recurrent_hidden_dim=8,
        device=torch.device("cpu"),
    )


def add_step(buffer: RecurrentRolloutBuffer, index: int, **overrides) -> None:
    defaults = {
        "actor_obs": torch.full((1, 2, 3), float(index)),
        "critic_obs": torch.full((1, 2, 4), float(index)),
        "visual_features": torch.zeros(1, 2, 3, 512),
        "actions": torch.zeros(1, 2, 2),
        "logprobs": torch.zeros(1, 2),
        "rewards": torch.ones(1, 2),
        "values": torch.zeros(1, 2),
        "next_values": torch.zeros(1, 2),
        "terminated": torch.zeros(1, 2),
        "truncated": torch.zeros(1, 2),
        "alive_mask": torch.ones(1, 2),
        "next_alive_mask": torch.ones(1, 2),
        "actor_reset_mask": torch.ones(1, 2),
        "critic_reset_mask": torch.ones(1),
        "actor_hidden": torch.full((1, 2, 8), float(index)),
        "critic_hidden": torch.full((1, 8), float(index)),
    }
    defaults.update(overrides)
    buffer.add(**defaults)


def test_terminated_does_not_bootstrap_but_truncated_does() -> None:
    terminated = make_buffer(length=1)
    add_step(
        terminated,
        0,
        next_values=torch.full((1, 2), 10.0),
        terminated=torch.ones(1, 2),
    )
    terminated.compute_returns_and_advantages(gamma=0.9, gae_lambda=0.95)
    assert torch.allclose(terminated.returns[0], torch.ones(1, 2))

    truncated = make_buffer(length=1)
    add_step(
        truncated,
        0,
        next_values=torch.full((1, 2), 10.0),
        truncated=torch.ones(1, 2),
    )
    truncated.compute_returns_and_advantages(gamma=0.9, gae_lambda=0.95)
    assert torch.allclose(truncated.returns[0], torch.full((1, 2), 10.0))


def test_truncation_bootstraps_without_leaking_next_episode_advantage() -> None:
    buffer = make_buffer(length=2)
    add_step(
        buffer,
        0,
        rewards=torch.ones(1, 2),
        next_values=torch.full((1, 2), 10.0),
        truncated=torch.ones(1, 2),
    )
    # This deliberately large reward represents the first transition of the
    # next episode.  It must not propagate backwards through the truncation.
    add_step(
        buffer,
        1,
        rewards=torch.full((1, 2), 100.0),
        next_values=torch.zeros(1, 2),
    )
    buffer.compute_returns_and_advantages(gamma=0.9, gae_lambda=0.95)
    assert torch.allclose(buffer.returns[0], torch.full((1, 2), 10.0))
    assert torch.allclose(buffer.returns[1], torch.full((1, 2), 100.0))


def test_chunks_preserve_order_and_pad_only_tail() -> None:
    buffer = make_buffer(length=5)
    for index in range(5):
        add_step(buffer, index)
    buffer.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95)
    batches = list(
        buffer.iter_minibatches(
            sequence_length=3, minibatch_size=3, shuffle=False
        )
    )
    assert len(batches) == 2
    assert batches[0].actor_obs[:, 0, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert batches[1].actor_obs[:, 0, 0, 0].tolist() == [3.0, 4.0, 0.0]
    assert batches[1].time_mask[:, 0].tolist() == [1.0, 1.0, 0.0]
    assert torch.all(batches[1].loss_mask[-1] == 0.0)


def test_chunk_uses_hidden_state_from_chunk_start() -> None:
    buffer = make_buffer(length=4)
    for index in range(4):
        add_step(buffer, index)
    buffer.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95)
    batches = list(
        buffer.iter_minibatches(
            sequence_length=2, minibatch_size=2, shuffle=False
        )
    )
    assert torch.all(batches[0].initial_actor_hidden == 0.0)
    assert torch.all(batches[1].initial_actor_hidden == 2.0)
    assert torch.all(batches[1].initial_critic_hidden == 2.0)
