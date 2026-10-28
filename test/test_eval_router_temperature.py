import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cleanrl_mappo.cli import evaluate_routeaware as entry


def test_default_preserves_checkpoint_temperature_and_override_does_not_mutate():
    config = SimpleNamespace(router_eval_temperature=lambda: 0.25)
    assert entry._resolve_eval_router_temperature(config, None) == 0.25
    assert entry._resolve_eval_router_temperature(config, 0.5) == 0.5
    assert config.router_eval_temperature() == 0.25


def test_cli_forwards_temperature_to_evaluation(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['evaluate', 'checkpoint.pt', '--eval-router-temperature', '0.5'])
    captured = {}
    monkeypatch.setattr(entry, 'evaluate', lambda *args, **kwargs: captured.update(kwargs))
    entry.main()
    assert captured['eval_router_temperature_override'] == 0.5


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf'])
def test_invalid_temperature_is_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        entry._positive_router_temperature(value)


def test_override_is_rejected_for_non_mappo_before_loading_checkpoint():
    with pytest.raises(ValueError, match='MAPPO-only'):
        entry.evaluate(None, 1, None, False, 'cpu', evaluation_policy='random_strategy',
                       eval_router_temperature_override=0.5)
