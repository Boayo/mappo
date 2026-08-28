from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baselines.rps_mappo.checkpointing import (
    configure_resume_run,
    infer_run_dir_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
)


def test_checkpoint_roundtrip_and_exact_run_resume(tmp_path: Path, test_config) -> None:
    run_dir = tmp_path / "run_a"
    checkpoint_dir = run_dir / "checkpoints"
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones(2, 3)).square().mean().backward()
    optimizer.step()
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    metadata = {"actor_obs_dim": 3, "critic_obs_dim": 4}
    checkpoint = save_checkpoint(
        model=model,
        optimizer=optimizer,
        global_step=128,
        update=1,
        config=test_config,
        checkpoint_dir=checkpoint_dir,
        model_metadata=metadata,
    )
    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(3)
    random.random()
    np.random.random()
    torch.rand(3)
    original = {key: value.detach().clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)
    optimizer.param_groups[0]["lr"] = 0.5
    for state in optimizer.state.values():
        state["exp_avg"].zero_()
    payload = load_checkpoint(
        checkpoint_path=str(checkpoint),
        model=model,
        optimizer=optimizer,
        config=test_config,
        model_metadata=metadata,
        device=torch.device("cpu"),
    )
    assert payload["global_step"] == 128
    assert all(torch.equal(model.state_dict()[key], value) for key, value in original.items())
    assert optimizer.param_groups[0]["lr"] == 1e-3
    assert any(
        bool(torch.count_nonzero(state["exp_avg"]).item())
        for state in optimizer.state.values()
    )
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)
    assert infer_run_dir_from_checkpoint(str(checkpoint)) == run_dir.resolve()
    test_config.resume = str(checkpoint)
    assert configure_resume_run(test_config) == run_dir.resolve()
    assert test_config.run_name == "run_a"


def test_checkpoint_rejects_incompatible_agent_order(tmp_path: Path, test_config) -> None:
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoint = save_checkpoint(
        model=model,
        optimizer=optimizer,
        global_step=1,
        update=1,
        config=test_config,
        checkpoint_dir=tmp_path / "run" / "checkpoints",
        model_metadata={},
    )
    test_config.controlled_agents = ["car3", "car2"]
    try:
        load_checkpoint(
            checkpoint_path=str(checkpoint),
            model=model,
            optimizer=optimizer,
            config=test_config,
            model_metadata={},
            device=torch.device("cpu"),
        )
    except RuntimeError as exc:
        assert "incompatible" in str(exc).lower()
    else:
        raise AssertionError("incompatible agent order was accepted")
