import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_rs_three_scenes as batch


def test_three_scenes_use_separate_os_style_directories_and_rs_protocol(tmp_path):
    args = batch.parse_args(['--output-root', str(tmp_path)])
    jobs = batch.build_jobs(args)
    assert len(jobs) == 3
    assert len({job[1] for job in jobs}) == 3
    for scene, output, commands, _ in jobs:
        assert output == tmp_path / scene / 'random_strategy' / batch.RANDOM_STRATEGY_IMPLEMENTATION_VERSION / 'ego_target_speed_sweep'
        assert [item[0] for item in commands] == [4., 5., 6., 7., 8.]
        for speed, folder, command in commands:
            def option(name):
                return command[command.index(name) + 1]
            assert option('--evaluation-policy') == 'random_strategy'
            assert option('--episodes') == '100'
            assert option('--evaluation-max-episode-steps') == '200'
            assert option('--ego-target-speed-mps') == str(speed)
            assert option('--output-dir') == str(folder)
            config = json.loads(Path(option('--baseline-config')).read_text())
            assert config['env_id'] == batch.resolve_scene_preset(scene).env_id
            assert '--terminate-on-collision-to-ego' in command
            assert '--ego-initial-speed-mps' not in command
    assert not list(tmp_path.iterdir())


def test_batch_runs_sequentially_and_aggregates_each_scene(tmp_path):
    args = batch.parse_args(['--output-root', str(tmp_path), '--episodes-per-speed', '1'])
    jobs = batch.build_jobs(args)
    events = []
    def runner(command, restarts):
        events.append(('run', command[command.index('--output-dir') + 1]))
    def aggregate(output, commands, episodes, speed_mode):
        assert episodes == 1 and speed_mode == 'target'
        events.append(('aggregate', str(output)))
        return {'RC': .5}
    batch.run_jobs(jobs, args, runner, aggregate)
    assert [event[0] for event in events] == (['run'] * 5 + ['aggregate']) * 3
    resumed = batch.parse_args(['--output-root', str(tmp_path), '--episodes-per-speed', '1', '--resume'])
    for _, output, commands, protocol in batch.build_jobs(resumed):
        batch.validate_output(output, protocol, True)
        assert all('--resume-evaluation' in command for _, _, command in commands)
    changed = batch.parse_args(['--output-root', str(tmp_path), '--resume', '--seed', '2'])
    with pytest.raises(ValueError, match='differs'):
        batch.run_jobs(batch.build_jobs(changed), changed, runner, aggregate)


def test_all_destinations_are_checked_before_launch(tmp_path):
    args = batch.parse_args(['--output-root', str(tmp_path)])
    jobs = batch.build_jobs(args)
    last_output = jobs[-1][1]
    last_output.mkdir(parents=True)
    (last_output / 'existing.csv').write_text('old results')
    with pytest.raises(FileExistsError):
        batch.run_jobs(jobs, args, lambda *a: pytest.fail('launched before preflight'), None)
    assert not jobs[0][1].exists()


def test_dry_run_creates_no_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['batch', '--dry-run', '--output-root', str(tmp_path)])
    batch.main()
    assert not list(tmp_path.iterdir())
