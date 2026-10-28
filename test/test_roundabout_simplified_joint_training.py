import sys
from pathlib import Path

import pytest

pytest.importorskip('torch')
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    sys.path.insert(0, str(path))

import train_roundabout2npc_mappo_simplified_joint as launcher
import train_intersection2npc_mappo_offline_resnet as helpers
from cleanrl_mappo.cli import train_routeaware


@pytest.mark.parametrize('horizon', [100, 200])
def test_roundabout_preserves_reference_settings(monkeypatch, tmp_path, horizon):
    args = launcher.parse_args(['--dry-run', '--max-episode-steps', str(horizon)])
    for name in ('pretrained_checkpoint', 'shared_ppo_critic_manifest', 'critic_dynamics_manifest'):
        asset = tmp_path / name
        asset.write_text('{}', encoding='utf-8')
        setattr(args, name, str(asset))
    reference = launcher.reference_training.build_command(args)
    command = launcher.build_command(args)
    for flag in ('--env-id', '--run-name', '--max-episode-steps'):
        value = helpers._option_value(command, flag)
        helpers._set_option(reference, flag, value)
        helpers._set_option(command, flag, value)
    assert reference == command
    monkeypatch.setattr(sys, 'argv', [command[0]] + command[3:])
    config = train_routeaware.parse_args()
    assert config.env_id == 'Town03Roundabout2NPC_measure_continuous-v0'
    assert config.max_episode_steps == horizon
    assert config.total_timesteps == 800000
    assert config.use_lstm and config.lstm_cell_size == 64
    assert config.image_encoder_variant == 'resnet18_frozen'
    assert config.router_goal_progress_weight == 4.0
    assert config.router_heading_alignment_weight == 1.0
    assert config.target_speed_max_accel_mps2 is None
    assert config.target_speed_max_overrides() == {'tesla': 10.0, 'carlacola': 10.0}
    assert not config.route_feasibility_filter_enabled
