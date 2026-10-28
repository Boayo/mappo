import ast
import csv
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'src', ROOT / 'scripts'):
    sys.path.insert(0, str(path))

from cleanrl_mappo.utils.ego_initial_speed import (
    configure_ego_initial_speed, initial_speed_record, validate_initial_speed,
)
import evaluate_ego_initial_speed_sweep as sweep


@pytest.mark.parametrize('speed', [-1, float('nan'), float('inf'), float('-inf')])
def test_invalid_speed_is_rejected(speed):
    with pytest.raises(ValueError, match='finite and non-negative'):
        validate_initial_speed(speed)


def test_spawn_velocity_uses_ego_heading_without_changing_target_or_npcs():
    ego_config = {'type': 'vehicle_4W', 'initial_speed_mps': 0.,
                  'curriculum_base_initial_speed_mps': 0.}
    npc_config = {'type': 'vehicle_4W', 'initial_speed_mps': 2.}
    behavior = SimpleNamespace(max_speed=30.)
    raw = SimpleNamespace(_actor_configs={'ego': ego_config, 'car2': npc_config},
                          _behavior_agents={'ego': SimpleNamespace(_behavior=behavior)})
    forward = SimpleNamespace(x=0., y=1., z=0.)
    actor = SimpleNamespace(get_transform=lambda: SimpleNamespace(get_forward_vector=lambda: forward))
    # Execute the real spawn-velocity method without loading CARLA/pygame.
    tree = ast.parse((ROOT / 'src/cleanrl_mappo/runtime/carla/multi_env.py').read_text(encoding='utf-8'))
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_initial_velocity_for_actor')
    namespace = {'math': math, 'carla': SimpleNamespace(Vector3D=lambda **kw: SimpleNamespace(**kw))}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<real-spawn-method>', 'exec'), namespace)
    for speed in [4., 5., 6., 7., 8.]:
        configure_ego_initial_speed(raw, 'ego', speed)
        velocity = namespace['_initial_velocity_for_actor'](raw, 'ego', actor)
        assert (velocity.x, velocity.y, velocity.z) == (0., speed, 0.)
        assert ego_config['curriculum_base_initial_speed_mps'] == speed
        assert npc_config['initial_speed_mps'] == 2.
        assert behavior.max_speed == 30.


def test_no_override_is_a_noop_and_records_observed_speed_separately():
    configure_ego_initial_speed(None, 'ego', None)
    assert initial_speed_record(None, 'ego', None) == {}
    actor = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0., y=3.8, z=0.),
        get_transform=lambda: SimpleNamespace(get_forward_vector=lambda: SimpleNamespace(x=0., y=1., z=0.)),
    )
    raw = SimpleNamespace(_actors={'ego': actor}, _behavior_agents={
        'ego': SimpleNamespace(_behavior=SimpleNamespace(max_speed=20.))})
    record = initial_speed_record(raw, 'ego', 4.)
    assert record['ego_initial_speed_requested_mps'] == 4.
    assert record['ego_initial_speed_observed_mps'] == 3.8
    assert record['ego_initial_forward_speed_observed_mps'] == 3.8
    assert record['ego_behavior_max_speed_kmh'] == 20.


def test_sweep_commands_reach_real_evaluator_and_preserve_other_settings(monkeypatch, tmp_path):
    from cleanrl_mappo.cli import evaluate_routeaware as entry
    args = sweep.parse_args(['checkpoint.pt', '--output-dir', str(tmp_path), '--dry-run'])
    _, _, commands = sweep.build_commands(args)
    assert len(commands) == 5
    for speed, folder, command in commands:
        captured = {}
        monkeypatch.setattr(sys, 'argv', [command[0]] + command[3:])
        monkeypatch.setattr(entry, 'evaluate', lambda *a, **kw: captured.update(kw))
        parsed = entry.parse_args()
        assert parsed.episodes == 100
        assert parsed.eval_start_jitter_longitudinal_m == 5.
        assert parsed.eval_start_jitter_lateral_m == .4
        assert parsed.eval_start_jitter_yaw_deg == 5.
        assert parsed.force_eval_tesla_target_speed_mps is None
        assert parsed.target_speed_max_accel_mps2 is None
        assert not parsed.target_speed_uncapped_accel
        assert not parsed.greedy
        assert parsed.output_dir == str(folder)
        entry.main()
        assert captured['ego_initial_speed_mps'] == speed
        assert captured['eval_router_temperature_override'] == .5


def test_dry_run_creates_nothing(monkeypatch, tmp_path):
    output = tmp_path / 'not-created'
    args = sweep.parse_args(['missing.pt', '--dry-run', '--output-dir', str(output)])
    monkeypatch.setattr(sweep, 'parse_args', lambda: args)
    sweep.main()
    assert not output.exists()


def test_aggregation_uses_all_rows_and_hit_only_collision_times(tmp_path):
    args = sweep.parse_args(['checkpoint.pt', '--output-dir', str(tmp_path), '--episodes-per-speed', '2'])
    _, output, commands = sweep.build_commands(args)
    for speed, folder, _ in commands:
        folder.mkdir()
        (folder / 'eval_run_config.json').write_text(json.dumps({
            'status': 'complete', 'episodes_completed': 2, 'ego_initial_speed_mps': speed}), encoding='utf-8')
        rows = [{
            'episode': i, 'ego_initial_speed_requested_mps': speed,
            'npc_to_ego_collision_flag': int(i == 0), 'npc_internal_collision_flag': 0,
            'npc_lde_mean_m': 2., 'team_rcbr': .6, 'rccs_team_episode': .6 if i == 0 else 0.,
            'rccs_attacker_episode': .7 if i == 0 else 0., 'ttfc_s': 1. if i == 0 else 5.,
        } for i in range(2)]
        for name in ['eval_episode_metrics.csv', 'paper_metrics.csv']:
            sweep.write_rows(folder / name, rows)
        for name in ['eval_summary.csv', 'paper_metrics_summary.csv']:
            sweep.write_rows(folder / name, [{'CR': .5}])
    summary = sweep.aggregate_results(output, commands, 2)
    assert summary['episodes'] == 10
    assert summary['collision_episodes'] == 5
    assert summary['CR'] == .5
    assert summary['TTFC_on_hit_s_mean'] == 1.
    assert summary['RCCS'] == pytest.approx(.3)
    merged = sweep.read_rows(output / 'paper_metrics.csv')
    assert [int(r['episode']) for r in merged] == list(range(10))
    assert len(sweep.read_rows(output / 'by_speed_eval_summary.csv')) == 5
    # Mismatched speed must not silently enter the aggregate.
    bad = commands[0][1] / 'eval_run_config.json'
    bad.write_text(json.dumps({'status': 'complete', 'episodes_completed': 2, 'ego_initial_speed_mps': 99.}))
    with pytest.raises(RuntimeError, match='mismatched'):
        sweep.aggregate_results(output, commands, 2)
