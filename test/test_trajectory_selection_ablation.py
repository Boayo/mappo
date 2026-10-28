"""Ablation invariants, execution-boundary timing, and matched-case reporting."""
import csv
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(path))

from cleanrl_mappo.core.config import MAPPOConfig
from cleanrl_mappo.core.dynamics_router_routeaware import (
    RouteAwareDynamicsBatchResult, RouteAwareDynamicsRouter,
    _select_routeaware_candidate_indices,
)
from cleanrl_mappo.utils.trajectory_ablation import (
    SCORE_KEYS, atomic_json, config_differences, interpolate_candidate,
    summarize_agent, validate_pure_config, weighted_quantile,
)
from _trajectory_ablation_instrumentation import Instrumentation, case_seed
from _trajectory_ablation_report import analyze, start_difference
import train_intersection2npc_mappo_center_ablation as center_launcher
from evaluate_intersection2npc_mappo_trajectory_ablation import (
    build_condition_command, check_checkpoints, parse_args,
)


def pure_config():
    c = MAPPOConfig()
    c.offline_critic_mode = "shared_ppo"
    c.shared_ppo_critic_manifest = "manifest.json"
    c.candidate_horizon, c.fixed_delta_seconds = 96, .025
    c.route_candidate_in_loop = True
    c.route_score_gate_enabled = c.route_feasibility_filter_enabled = False
    for key in SCORE_KEYS:
        setattr(c, key, 0.0)
    c.__post_init__()
    return asdict(c)


def center_payload_config(saved):
    return {**saved, "router_selection_mode": "center_candidate", "run_name": "B"}


def fake_source_assets(tmp_path):
    args = []
    for flag, name in (("--pretrained-checkpoint", "resnet.pt"),
                       ("--shared-ppo-critic-manifest", "critic.json"),
                       ("--critic-dynamics-manifest", "dynamics.json")):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
        args += [flag, str(path)]
    return args


def selection_inputs():
    scores = torch.tensor([[[99., 8., -20., 6., 7.]]])
    return dict(risk_route_scores=scores + 1, route_scores=scores,
                augmented_route_scores=scores + 2, selection_scores=scores,
                safe_mask=torch.tensor([[[True, True, False, True, True]]]),
                all_blocked=torch.tensor([[False]]), center_fallback=torch.tensor([[False]]),
                fallback_candidate_idx=torch.tensor([[2]]), sample=True, temperature=.5)


def test_explicit_center_never_argmax_or_random_even_when_masked():
    before = torch.get_rng_state().clone()
    result = _select_routeaware_candidate_indices(**selection_inputs(), forced_candidate_idx=torch.tensor([[2]]))
    assert torch.equal(before, torch.get_rng_state())
    assert result[0].item() == result[1].item() == 2
    assert result[2].item() == -20
    assert result[3].item() == -19
    assert result[4].item() == -18
    assert result[5].tolist() == [[[0, 0, 1, 0, 0]]]
    assert result[6].item() == result[7].item() == 0
    assert result[8].item() == 1


def test_default_selection_and_rng_are_unchanged():
    torch.manual_seed(15)
    a = _select_routeaware_candidate_indices(**selection_inputs())
    rng_a = torch.get_rng_state().clone()
    torch.manual_seed(15)
    b = _select_routeaware_candidate_indices(**selection_inputs(), forced_candidate_idx=None)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert torch.equal(rng_a, torch.get_rng_state())
    assert a[1].item() == 0
    assert MAPPOConfig().router_selection_mode == "sample_train_argmax_eval"


def test_center_router_uses_middle_template_when_clipping_makes_all_actions_identical():
    config = MAPPOConfig(offline_critic_mode="disabled", router_selection_mode="center_candidate",
                         route_score_gate_enabled=False, route_feasibility_filter_enabled=False)
    router = RouteAwareDynamicsRouter(config, torch.device("cpu"))
    n = len(config.controlled_agents)
    result = router.evaluate(torch.zeros(1, n, 5, 3, 4), torch.ones(1, n, 5, 3, dtype=torch.bool),
                             candidate_backend_actions=torch.zeros(1, n, 5, 2),
                             center_backend_actions=torch.zeros(1, n, 2), sample=True)
    assert result.center_deviation.argmin(-1).eq(0).all()  # Deliberate tie.
    assert result.selected_candidate_idx.eq(2).all()
    assert result.selection_probs[..., 2].eq(1).all()


def test_B_inherits_real_source_command_only_selection_and_run_name_change(monkeypatch, tmp_path):
    from train_intersection2npc_mappo_offline_resnet import _set_option
    from cleanrl_mappo.cli import train_routeaware
    args = center_launcher.parse_args(fake_source_assets(tmp_path) + ["--dry-run"])
    source, b = center_launcher.build_commands(args)
    a_config = None
    for command in (source, b):
        monkeypatch.setattr(sys, "argv", [command[0]] + command[3:])
        config = train_routeaware.parse_args()
        if a_config is None:
            a_config = config
        else:
            assert config_differences(asdict(a_config), asdict(config)) == {}
            assert config.router_selection_mode == "center_candidate"
            assert config.lambda_router_follow == a_config.lambda_router_follow
            assert not config.resume
    _set_option(source, "--router-selection-mode", "center_candidate")
    _set_option(source, "--run-name", args.run_name)
    assert sorted(source) == sorted(b)
    assert "--resume" not in b


def test_right_click_inherits_source_current_defaults_without_A_checkpoint(monkeypatch):
    monkeypatch.setattr(center_launcher.reference_training, "RIGHT_CLICK_TOTAL_TIMESTEPS", 123456)
    args = center_launcher.parse_args([])
    assert args.total_timesteps == 123456
    assert not hasattr(args, "reference_checkpoint")
    assert args.carla_server == center_launcher.RIGHT_CLICK_CARLA_SERVER
    assert args.max_auto_restarts == center_launcher.reference_training.RIGHT_CLICK_MAX_AUTO_RESTARTS
    assert Path(center_launcher.RIGHT_CLICK_REFERENCE_TRAINING_SCRIPT).name == "train_intersection2npc_mappo_critic_only.py"
    override = center_launcher.parse_args(["--total-timesteps", "321", "--carla-server", "local-server"])
    assert override.total_timesteps == 321 and override.carla_server == "local-server"


def test_fused_A_and_mismatched_B_are_rejected():
    saved = pure_config()
    saved[SCORE_KEYS[0]] = 4
    with pytest.raises(ValueError, match="explicitly zero"):
        validate_pure_config(saved)
    saved = pure_config()
    b = center_payload_config(saved)
    check_checkpoints({"config": saved, "global_step": 100}, {"config": b, "global_step": 100}, "formal")
    b["seed"] += 1
    with pytest.raises(ValueError, match="settings differ"):
        check_checkpoints({"config": saved, "global_step": 100}, {"config": b, "global_step": 100}, "formal")


def test_candidate_point_zero_is_at_dt_and_boundary_is_kept():
    assert interpolate_candidate([0, 0], [[2, 0], [4, 0]], .1, 0) == [0, 0]
    assert interpolate_candidate([0, 0], [[2, 0], [4, 0]], .1, .05) == [1, 0]
    assert interpolate_candidate([0, 0], [[2, 0], [4, 0]], .1, .1) == [2, 0]
    with pytest.raises(ValueError, match="horizon"):
        interpolate_candidate([0, 0], [[2, 0]], .1, .2)


def sample(error, dt, valid=True, selected=2):
    return dict(tracking_valid=valid, tracking_error_m=error, interval_s=dt,
                decision_valid=True, selected_index=selected, center_index=2,
                abs_delta_steer=.2 if selected != 2 else 0,
                abs_delta_forward=.1 if selected != 2 else 0, speed_mps=3.)


def test_time_weighted_stats_exclude_collision_and_keep_missing():
    result = summarize_agent([sample(1, .1), sample(3, .3, selected=4), sample(100, .1, valid=False)])
    assert result["mean_tracking_error_m"] == pytest.approx(2.5)
    assert result["tracking_p95_m"] == 3
    assert result["valid_tracking_duration_s"] == pytest.approx(.4)
    assert result["valid_tracking_samples"] == 2
    assert result["noncenter_selection_rate"] == pytest.approx(1 / 3)
    assert result["noncenter_mean_abs_delta_steer"] == .2
    assert summarize_agent([])["mean_tracking_error_m"] is None
    assert weighted_quantile([], []) is None


def fake_world(frame, t, actual):
    location = SimpleNamespace(x=actual[0], y=actual[1], z=0)
    transform = SimpleNamespace(location=location, rotation=SimpleNamespace(yaw=0, pitch=0, roll=0))
    state = SimpleNamespace(get_transform=lambda: transform,
                            get_velocity=lambda: SimpleNamespace(x=1., y=0., z=0.))
    snap = SimpleNamespace(frame=frame, timestamp=SimpleNamespace(elapsed_seconds=t), find=lambda _: state)
    return SimpleNamespace(get_snapshot=lambda: snap, get_map=lambda: SimpleNamespace(name="Town03"))


def test_interval_endpoint_uses_actual_selected_trajectory_and_replanning_resets(tmp_path):
    inst = Instrumentation(tmp_path, 1, "critic")
    sensor = SimpleNamespace(get_collision_history=lambda: {})
    raw = SimpleNamespace(world=fake_world(10, 1., [0, 0]), _collisions={"car2": sensor},
                          _actors={"car2": SimpleNamespace(id=2, type_id="truck")},
                          _scenario_instance={"episode_index": 0}, _start_pos={}, _end_pos={})
    adapter = SimpleNamespace(env=raw, _agent_done={"car2": False},
                              config=SimpleNamespace(controlled_agents=["car2"]))
    inst.case = 0
    inst.begin(adapter)
    batch = SimpleNamespace(candidate_waypoints=torch.tensor([[[[[1., 0., 0.], [2., 0., 0.]],
                                                               [[0., 1., 0.], [0., 2., 0.]],
                                                               [[0., 0., 0.], [0., 0., 0.]]]]]),
                            candidate_backend_actions=torch.tensor([[[[.4, 0], [.6, .2], [.5, .1]]]]))
    routing = SimpleNamespace(selected_candidate_idx=torch.tensor([[1]]),
                              center_deviation=torch.tensor([[[1., 1., 0.]]]))
    inst.selected(adapter.config, SimpleNamespace(dt=.1), torch.zeros(1, 1, 4), batch, routing)
    inst.last_actions = {"car2": np.array([.6, .2])}
    raw.world = fake_world(11, 1.1, [0., 1.3])
    inst.after_step((None, None, None, None, {"car2": {}}, None))
    assert inst.rows[0]["tracking_error_m"] == pytest.approx(.3)
    assert inst.rows[0]["selected_index"] == 1
    # Next decision is a new trajectory starting from y=1.3, not continuation
    # of the previous candidate. The collision callback arrives before commit.
    new_states = torch.tensor([[[0., 1.3, 0., 1.]]])
    batch.candidate_waypoints += torch.tensor([0., 1.3, 0.])
    inst.selected(adapter.config, SimpleNamespace(dt=.1), new_states, batch, routing)
    raw.world = fake_world(12, 1.2, [0., 2.6])
    inst.after_step((None, None, None, None, {"car2": {}}, None))
    sensor.get_collision_history = lambda: {12: 1.}
    inst.commit()
    metrics = json.loads((tmp_path / "tracking_cases/case_000000_metrics.json").read_text())
    assert metrics["team"]["valid_tracking_samples"] == 1
    assert metrics["team"]["mean_tracking_error_m"] == pytest.approx(.3)
    trace = [json.loads(s) for s in (tmp_path / "tracking_cases/case_000000_trace.jsonl").read_text().splitlines()]
    assert trace[0]["tracking_valid"] and not trace[1]["tracking_valid"]
    assert trace[1]["target_xy"][1] == pytest.approx(2.3)


def test_preflight_formal_commands_share_cases_and_do_not_touch_old_entry(tmp_path):
    args = parse_args(["--critic-checkpoint", "A.pt", "--dry-run"])
    assert args.episodes == 100
    a = build_condition_command(args, "critic", tmp_path / "critic")
    b = build_condition_command(args, "center", tmp_path / "center")
    assert "--force-eval-center-candidate" not in a
    assert "--force-eval-center-candidate" in b
    assert a[a.index("--eval-start-jitter-seed") + 1] == b[b.index("--eval-start-jitter-seed") + 1]
    formal = parse_args(["--stage", "formal", "--critic-checkpoint", "A.pt", "--center-checkpoint", "B.pt"])
    assert formal.episodes == 500 and formal.base_seed != args.base_seed
    with pytest.raises(SystemExit):
        parse_args(["--critic-checkpoint", "A.pt", "--episodes", "0"])


def test_real_launcher_dry_runs_with_saved_checkpoint_without_simulator(tmp_path):
    saved = pure_config()
    a_path, b_path = tmp_path / "A.pt", tmp_path / "B.pt"
    torch.save({"config": saved, "global_step": 100}, a_path)
    torch.save({"config": center_payload_config(saved), "global_step": 100}, b_path)
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train_intersection2npc_mappo_center_ablation.py"),
                             *fake_source_assets(tmp_path), "--dry-run"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "no A checkpoint" in result.stdout
    assert "--router-selection-mode center_candidate" in result.stdout
    assert "train_intersection2npc_mappo_critic_only.py" in result.stdout
    assert not (tmp_path / "logs").exists()
    result = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py"),
                             "--stage", "formal", "--critic-checkpoint", str(a_path),
                             "--center-checkpoint", str(b_path), "--dry-run"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    protocol = json.loads(result.stdout)
    assert protocol["episodes"] == 500
    assert protocol["A_config"]["seed"] == protocol["B_config"]["seed"]


def test_child_hooks_resume_case_number_force_true_center_and_restore(tmp_path):
    atomic_json(tmp_path / "eval_run_config.json", {"episodes_completed": 3})
    raw = SimpleNamespace(world=fake_world(10, 1., [0, 0]),
                          _collisions={"car2": SimpleNamespace(get_collision_history=lambda: {})},
                          _actors={"car2": SimpleNamespace(id=2, type_id="truck")},
                          _scenario_instance={"episode_index": 3}, _start_pos={}, _end_pos={})
    class Adapter:
        config = SimpleNamespace(controlled_agents=["car2"])
        _agent_done = {"car2": False}
        env = raw
        def reset(self):
            return "reset"
        def step(self, actions):
            self.env.world = fake_world(11, 1.1, [0, .3])
            return None, None, None, None, {"car2": {}}, None
    class Model:
        def get_action_and_value(self):
            return torch.rand(2)
        def get_action_and_value_recurrent(self):
            return torch.rand(2)
    class Router:
        def evaluate(self):
            return torch.rand(2)
    write_events = []
    cli = SimpleNamespace(TJunctionAdapter=Adapter, MAPPOPolicyValueNet=Model,
                          RouteAwareDynamicsRouter=Router,
                          select_routeaware_controls=lambda *a, **kw: "unchanged_control",
                          _write_csv_compatible=lambda path, rows: write_events.append(str(path)),
                          _routing_for_evaluation_execution=lambda r, force: r)
    original_reset, original_select = Adapter.reset, cli.select_routeaware_controls
    inst = Instrumentation(tmp_path, 1, "center")
    inst.install(cli)
    try:
        adapter = Adapter()
        assert adapter.reset() == "reset" and inst.case == 3
        rng = torch.get_rng_state().clone()
        assert torch.equal(Model().get_action_and_value(), Model().get_action_and_value())
        assert torch.equal(rng, torch.get_rng_state())
        values = {f.name: torch.zeros(1, 1, 3) for f in fields(RouteAwareDynamicsBatchResult)}
        values.update(selected_candidate_idx=torch.tensor([[0]]), best_candidate_idx=torch.tensor([[0]]),
                      selected_route_score=torch.zeros(1, 1), route_scores=torch.tensor([[[9., 2., 1.]]]))
        result = RouteAwareDynamicsBatchResult(**values)
        routed = cli._routing_for_evaluation_execution(result, True)
        assert routed.selected_candidate_idx.item() == 1 and routed.selected_route_score.item() == 2
        batch = SimpleNamespace(candidate_waypoints=torch.tensor([[[[[.1, 0, 0]], [[0, .2, 0]], [[0, .1, 0]]]]]),
                                candidate_backend_actions=torch.zeros(1, 1, 3, 2))
        assert cli.select_routeaware_controls(adapter.config, SimpleNamespace(dt=.1), torch.zeros(1, 1, 4), batch, routed) == "unchanged_control"
        adapter.step({"car2": np.array([0., 0.])})
        cli._write_csv_compatible(tmp_path / "paper_metrics.csv", [{"episode": 3}])
        assert inst.committed and write_events
        data = json.loads((tmp_path / "tracking_cases/case_000003_metrics.json").read_text())
        assert data["team"]["noncenter_selection_rate"] == 0
        assert data["team"]["mean_tracking_error_m"] == pytest.approx(.1)
    finally:
        inst.uninstall()
    assert Adapter.reset is original_reset and cli.select_routeaware_controls is original_select


def start_payload(case):
    return {"case_seed": case_seed(1, case), "map": "Town03", "scenario_episode_index": case,
            "configured_start_pos": {}, "configured_end_pos": {},
            "actors": {"car2": {"blueprint": "truck", **{k: 0. for k in ("x", "y", "z", "yaw", "pitch", "roll", "vx", "vy", "vz")}}}}


def test_report_pairing_equal_case_weight_and_missing_not_zero(tmp_path):
    atomic_json(tmp_path / "ablation_protocol.json", {"episodes": 3, "stage": "formal", "base_seed": 1, "scope": "single seed"})
    for condition in ("critic", "center"):
        folder = tmp_path / condition
        folder.mkdir()
        with (folder / "paper_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["episode", "cr_flag", "npc_internal_collision_flag", "npc_lde_mean_m", "rccs_team_episode"])
            writer.writeheader()
            writer.writerows({"episode": i, "cr_flag": 1, "npc_internal_collision_flag": 0, "npc_lde_mean_m": 2, "rccs_team_episode": .5} for i in range(2))
        for i in range(2):
            atomic_json(folder / "tracking_cases" / f"case_{i:06d}_start.json", start_payload(i))
            s = summarize_agent([sample((i + 1) * (1 if condition == "critic" else 2), .1)])
            atomic_json(folder / "tracking_cases" / f"case_{i:06d}_metrics.json", {
                "case_id": i, "condition": condition, "team": s, "by_agent": {"car2": s},
                "physical_episode_duration_s": .1})
    result = analyze(tmp_path)
    assert result["valid_pairs"] == 2 and result["invalid_pairs"] == 1
    assert result["metrics"]["mean_tracking_error_m"]["critic_mean"] == 1.5
    assert result["metrics"]["mean_tracking_error_m"]["center_mean"] == 3
    assert "automatic_verdict" not in result
    changed = start_payload(0)
    changed["actors"]["car2"]["vx"] = .01
    assert start_difference(start_payload(0), changed) == "start_velocity_mismatch"
