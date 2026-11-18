"""CPU contract tests; no CARLA server, network downloads, or formal runs."""
from dataclasses import asdict
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from cleanrl_mappo.core.module_ablation import execution_batch
from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
from cleanrl_mappo.core.route_control import select_routeaware_controls, target_speed_normalized_forward
from cleanrl_mappo.utils.module_ablation import (
    VARIANTS, config_from_saved, derive, serial_carla_lock, validate_variant,
)

ROOT = Path(__file__).resolve().parents[1]


def reference():
    return json.loads((ROOT / 'configs/trajmas_intersection_formal_saved.json').read_text())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('variant', VARIANTS)
def test_derive_config_only_intended_differences(variant):
    saved = derive(reference(), variant)
    config = config_from_saved(saved)
    validate_variant(reference(), asdict(config), variant)
    assert config.total_timesteps == 600000
    assert config.use_lstm and config.frame_stack == 3
    assert config.router_goal_progress_weight == 4
    assert config.router_heading_alignment_weight == 1
    changed = dict(saved, learning_rate=1e-3)
    with pytest.raises(ValueError, match='beyond'):
        validate_variant(reference(), changed, variant)


def test_reject_critic_only_baseline():
    saved = reference()
    saved['router_goal_progress_weight'] = 0
    with pytest.raises(ValueError, match='critic_only'):
        derive(saved, 'no_evaluation')


def test_center_skips_all_assets_scores_and_selects_middle():
    config = config_from_saved(derive(reference(), 'no_evaluation'))
    config.shared_ppo_critic_manifest = 'must_not_be_opened.json'
    config.critic_dynamics_manifest = 'must_not_be_opened.json'
    router = RouteAwareDynamicsRouter(config, torch.device('cpu'))
    assert router.shared_ppo_critic is None
    obs = torch.randn(2, 2, 5, 96, 4)
    result = router.evaluate(obs, torch.ones(obs.shape[:-1], dtype=torch.bool))
    assert result.selected_candidate_idx.tolist() == [[2, 2], [2, 2]]
    assert torch.all(result.selection_probs[..., 2] == 1)
    assert not result.all_blocked.any()


def test_no_candidates_never_generates_predicts_scores_or_tracks():
    config = config_from_saved(derive(reference(), 'no_candidates'))
    generator = SimpleNamespace(generate=Mock(side_effect=AssertionError('no generation')),
                                selected_controls=Mock(side_effect=AssertionError('no tracking')),
                                _anchored_macro_steer=Mock(return_value=torch.tensor([[[0.2], [-0.2]]])))
    raw = torch.tensor([[[0.0, 0.5], [1.0, -0.5]]])
    states = torch.tensor([[[0., 0., 0., 5.], [0., 0., 0., 15.]]])
    # Formal action scaling: [0,10] target speed; current speeds 5 and 15.
    target = torch.tensor([[5., 10.]])
    forward = target_speed_normalized_forward(config, states[..., 3], target)
    effective = torch.stack([forward, raw[..., 1]], dim=-1)
    batch = execution_batch(config, generator, states, effective, backend_actions=raw)
    router = RouteAwareDynamicsRouter(config, torch.device('cpu'))
    routing = router.evaluate(batch.candidate_obs4, batch.valid_step_mask)
    selected = select_routeaware_controls(config, generator, states, batch, routing,
                                        effective_actions=effective, center_backend_actions=raw)
    assert torch.allclose(selected.env_controls[..., 0], forward)
    assert torch.allclose(selected.env_controls[..., 1], torch.tensor([[0.425, -0.425]]))
    assert not batch.valid_step_mask.any()
    assert torch.isnan(batch.candidate_waypoints).all()
    assert selected.selected_candidate_controls is None
    generator.generate.assert_not_called()
    generator.selected_controls.assert_not_called()
    assert router.shared_ppo_critic is None


def test_normal_path_delegates_to_existing_generator():
    config = config_from_saved(derive(reference(), 'full'))
    generator = SimpleNamespace(generate=Mock(return_value='original'))
    assert execution_batch(config, generator, None, None) == 'original'


@pytest.mark.parametrize('shared', [True, False])
def test_imagenet_changes_backbone_only_and_preserves_projection(tmp_path, monkeypatch, shared):
    from cleanrl_mappo.core import pretrained_feature_extractor as feature
    from cleanrl_mappo.core.networks import MAPPOPolicyValueNet
    # Deterministic stand-in for already downloaded ImageNet weights.
    def backbone():
        layer = nn.Linear(2, 2)
        with torch.no_grad():
            layer.weight.fill_(1)
            layer.bias.fill_(1)
        return nn.Sequential(layer)
    monkeypatch.setattr(feature, '_load_resnet18_backbone', backbone)
    offline = backbone().state_dict()
    offline = {k: torch.full_like(v, 3) for k, v in offline.items()}
    path = tmp_path / 'offline.pt'
    torch.save({'backbone': offline, 'proj': {'weight': torch.full((8, 512), 7.), 'bias': torch.full((8,), 7.)}}, path)
    def model(source):
        torch.manual_seed(41)
        return MAPPOPolicyValueNet(3, 5, 2, 2, image_channels=3,
                                  image_encoder_variant='resnet18_frozen',
                                  pretrained_image_feature_dim=8,
                                  share_frozen_resnet_backbone=shared,
                                  resnet_pretrained_checkpoint=str(path),
                                  resnet_backbone_source=source, use_lstm=True)
    full, ablated = model('offline'), model('imagenet')
    for key, value in full.state_dict().items():
        if '.backbone.' in key:
            assert torch.all(value == 3)
            assert torch.all(ablated.state_dict()[key] == 1)
        else:
            assert torch.equal(value, ablated.state_dict()[key]), key
    for name, param in ablated.named_parameters():
        if '.backbone.' in name:
            assert not param.requires_grad
    clone = model('imagenet')
    clone.load_state_dict_compat(ablated.state_dict())
    assert all(torch.equal(v, clone.state_dict()[k]) for k, v in ablated.state_dict().items())


def test_eval_checkpoint_budget_and_config_guard():
    module = load_script('evaluate_intersection2npc_module_ablation')
    payloads = {v: {'config': derive(reference(), v), 'global_step': 599936} for v in VARIANTS}
    module.check_payloads(payloads)
    payloads['imagenet']['global_step'] = 599808
    with pytest.raises(ValueError, match='budget'):
        module.check_payloads(payloads)
    payloads['imagenet']['global_step'] = 599936
    payloads['no_candidates']['config']['seed'] = 2
    with pytest.raises(ValueError, match='beyond'):
        module.check_payloads(payloads)


def test_single_shared_server_lock(tmp_path):
    with serial_carla_lock(tmp_path):
        with pytest.raises(RuntimeError, match='owns'):
            with serial_carla_lock(tmp_path):
                pytest.fail('must not launch concurrently')
    assert not (tmp_path / '.trajmas_carla.lock').exists()


@pytest.mark.parametrize('variant', VARIANTS[1:])
def test_launch_config_roundtrip_and_empty_resume(variant, tmp_path):
    module = load_script('train_intersection2npc_module_ablation')
    args = module.parse_args(['--variant', variant, '--reference-config',
                              str(ROOT / 'configs/trajmas_intersection_formal_saved.json'),
                              '--run-name', variant, '--log-dir', str(tmp_path), '--dry-run'])
    original, saved = module.resolve(args)
    assert saved['resume'] is None
    validate_variant(original, saved, variant)


def test_resource_relocation_preserves_fairness_but_different_asset_is_rejected():
    ref = reference()
    saved = derive(ref, 'imagenet')
    saved['resnet_pretrained_checkpoint'] = str(ROOT / 'artifacts/resnet_finetune/intersection2npc_resnet18_photoaug/best.pt')
    validate_variant(ref, saved, 'imagenet')
    saved['resnet_pretrained_checkpoint'] = str(ROOT / 'artifacts/another_run/best.pt')
    with pytest.raises(ValueError, match='beyond'):
        validate_variant(ref, saved, 'imagenet')


def test_all_four_checkpoint_eval_dry_run_does_not_start_simulator(tmp_path):
    argv = [sys.executable, str(ROOT / 'scripts/evaluate_intersection2npc_module_ablation.py')]
    for variant in VARIANTS:
        checkpoint = tmp_path / (variant + '.pt')
        torch.save({'config': derive(reference(), variant), 'global_step': 599936, 'model': {}}, checkpoint)
        argv += ['--' + variant.replace('_', '-') + '-checkpoint', str(checkpoint)]
    output = tmp_path / 'evaluation'
    result = subprocess.run(argv + ['--output-dir', str(output), '--dry-run'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    protocol = json.loads(result.stdout)
    assert protocol['order'] == list(VARIANTS)
    assert not protocol['models']['no_candidates']['tte_applicable']
    assert all('--stochastic' in command for command in protocol['commands'].values())
    assert not output.exists()


def test_training_child_accepts_supervisor_resume_flags(tmp_path, monkeypatch):
    from types import ModuleType
    module = load_script('train_intersection2npc_module_ablation')
    fake = ModuleType('cleanrl_mappo.cli.train_routeaware')
    fake.train = Mock()
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(derive(reference(), 'no_candidates')))
    module.child([str(path), '--log-dir', str(tmp_path), '--run-name', 'B', '--resume', 'B/latest.pt'])
    config = fake.train.call_args.args[0]
    assert config.resume == 'B/latest.pt'
    assert not config.candidate_generation_enabled


@pytest.mark.parametrize('variant', VARIANTS)
def test_module_summary_includes_p95_tte_and_coverage(tmp_path, variant):
    from cleanrl_mappo.utils.p95_tte import EpisodeTrackingError, summarize_tte_rows, tracking_error_applicable
    module = load_script('evaluate_intersection2npc_module_ablation')
    config = config_from_saved(derive(reference(), variant))
    applicable = tracking_error_applicable(config)
    episode = EpisodeTrackingError(config.controlled_agents, enabled=applicable)
    if applicable:
        episode.errors['car2'] = [0., 2.]
        episode.errors['car3'] = [1.]
    row = {'episode': 0, **episode.fields()}
    for name, data in [('paper_metrics.csv', row), ('paper_metrics_summary.csv', summarize_tte_rows([row], config.controlled_agents))]:
        with (tmp_path / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data))
            writer.writeheader()
            writer.writerow(data)
    summary = {'applicable': applicable, **summarize_tte_rows([row], config.controlled_agents)}
    (tmp_path / 'p95_tte_summary.json').write_text(json.dumps(summary))
    result = module.summarize(tmp_path, 1, variant)
    assert result['p95_tte']['applicable'] == applicable
    assert result['p95_tte']['tte_valid_samples'] == (3 if applicable else 0)
    assert result['p95_tte']['tte_valid_episodes'] == (1 if applicable else 0)
    if applicable:
        assert result['p95_tte']['mean_p95_tte_m'] == pytest.approx(1.9)
    else:
        assert result['p95_tte']['mean_p95_tte_m'] is None
        assert 'reason' in result['p95_tte']
