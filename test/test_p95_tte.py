"""P95-TTE unit/integration tests without a CARLA server or torch install."""
import ast
import csv
from dataclasses import dataclass, replace
import importlib.util
import json
import math
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p95_tte", ROOT / "src/cleanrl_mappo/utils/p95_tte.py")
tte = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tte)


def stamp(frame, dt=.025):
    return dict(valid=True, frame=frame, elapsed_s=frame * dt, delta_s=dt)


def feedback(x, y, frame=11, **kwargs):
    return dict(x=x, y=y, tte_observation=stamp(frame), tte_action_executed=True, **kwargs)


def reference(points, frame=10):
    return dict(invalid=None, stamp=stamp(frame), dt=.025, waypoints=np.asarray(points, dtype=float))


def real_functions(filename, names, namespace=None):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes, type_ignores=[])
    env = dict(namespace or {})
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), env)
    return env


class TrackingErrorTests(unittest.TestCase):
    def test_applicability_matches_module_execution(self):
        for name in ('full', 'no_evaluation', 'imagenet'):
            config = NS(candidate_generation_enabled=True, variant=name)
            self.assertTrue(tte.tracking_error_applicable(config))
        direct = NS(candidate_generation_enabled=False)
        self.assertFalse(tte.tracking_error_applicable(direct))
        episode = tte.EpisodeTrackingError(['car2'], enabled=tte.tracking_error_applicable(direct))
        episode.record(None, None)
        self.assertIsNone(episode.fields()['p95_tte_m'])
        self.assertEqual(episode.fields()['tte_skipped_samples'], 0)
        self.assertIsNone(episode.fields()['tte_alignment_version'])
        self.assertFalse(tte.tracking_error_applicable(NS(), 'random_strategy'))

    def test_exact_and_one_metre_error(self):
        ref = reference([[2, 3]])
        self.assertEqual(tte.aligned_tracking_error(ref, feedback(2, 3))[0], 0.)
        self.assertEqual(tte.aligned_tracking_error(ref, feedback(3, 3))[0], 1.)

    def test_multi_tick_uses_corresponding_original_point(self):
        ref = reference([[1, 0], [2, 0], [3, 0]])
        error, reason, steps = tte.aligned_tracking_error(ref, feedback(3, 0, frame=13))
        self.assertEqual((error, reason, steps), (0., None, 3))

    def test_fractional_interval_and_horizon_are_not_approximated(self):
        ref = reference([[1, 0]])
        info = feedback(1, 0)
        info["tte_observation"]["elapsed_s"] += .0125
        self.assertEqual(tte.aligned_tracking_error(ref, info)[1], "unaligned_world_interval")
        self.assertEqual(tte.aligned_tracking_error(ref, feedback(1, 0, frame=12))[1], "prediction_horizon_exceeded")

    def test_missing_nan_inf_coordinates_are_skipped(self):
        episode = tte.EpisodeTrackingError(["car2"])
        refs = {"car2": reference([[0, 0]])}
        for invalid in [None, {}, feedback(float("nan"), 0), feedback(0, float("inf")), feedback(None, 0)]:
            episode.record(refs, {"car2": invalid})
        episode.record({"car2": reference([[float("nan"), 0]])}, {"car2": feedback(0, 0)})
        fields = episode.fields()
        self.assertIsNone(fields["p95_tte_m"])
        self.assertEqual(fields["tte_valid_samples"], 0)
        self.assertEqual(fields["tte_skipped_samples"], 6)

    def test_multiple_npcs_and_episode_mean_not_pooled_percentile(self):
        episode = tte.EpisodeTrackingError(["car2", "car3"])
        episode.record({"car2": reference([[0, 0]]), "car3": reference([[0, 0]])},
                       {"car2": feedback(0, 0), "car3": feedback(10, 0)})
        fields = episode.fields()
        self.assertAlmostEqual(fields["p95_tte_m"], 9.5)
        self.assertEqual(fields["car2_p95_tte_m"], 0)
        self.assertEqual(fields["car3_p95_tte_m"], 10)
        self.assertEqual(fields["tte_valid_samples"], 2)
        second = dict(p95_tte_m=1, tte_valid_samples=100)
        summary = tte.summarize_tte_rows([fields, second, {"episode": "legacy"}])
        self.assertAlmostEqual(summary["mean_p95_tte_m"], 5.25)
        self.assertEqual(summary["tte_valid_samples"], 102)
        self.assertEqual(summary["tte_valid_episodes"], 2)
        self.assertEqual(summary["tte_episodes_without_valid_samples"], 1)

    def test_collision_samples_are_included_but_unexecuted_and_padded_are_not(self):
        episode = tte.EpisodeTrackingError(["car2"])
        ref = {"car2": reference([[0, 0]])}
        episode.record(ref, {"car2": feedback(1, 0, collision_to_ego=1, done=True)})
        unexecuted = feedback(1, 0)
        unexecuted.pop("tte_action_executed")
        episode.record(ref, {"car2": unexecuted})
        episode.record(ref, {"car2": feedback(1, 0, padded=True)})
        self.assertEqual(episode.fields()["tte_valid_samples"], 1)
        self.assertEqual(episode.fields()["p95_tte_m"], 1)
        self.assertEqual(episode.fields()["tte_skipped_samples"], 2)

    def test_actual_center_override_from_real_evaluator(self):
        class Deviation:
            def argmin(self, dim):
                return np.array([[1]])
        @dataclass
        class Routing:
            selected_candidate_idx: object
            center_deviation: object
        fn = real_functions("src/cleanrl_mappo/cli/evaluate_routeaware.py",
                            ["_routing_for_evaluation_execution"], {"replace": replace})
        routing = Routing(np.array([[0]]), Deviation())
        executed = fn["_routing_for_evaluation_execution"](routing, True)
        batch = NS(candidate_waypoints=np.array([[[[[100, 0]], [[1, 0]], [[200, 0]]]]], dtype=float))
        source = {"car2": dict(x=0, y=0, tte_observation=stamp(10))}
        refs = tte.capture_selected_references(batch, executed, ["car2"], source,
                                              np.zeros((1, 1, 4)), {"car2": True}, .025)
        self.assertEqual(tte.aligned_tracking_error(refs["car2"], feedback(1, 0))[0], 0)
        self.assertEqual(routing.selected_candidate_idx[0, 0], 0)
        invalid = tte.capture_selected_references(batch, executed, ["car2"], source,
                                                 np.ones((1, 1, 4)), {"car2": True}, .025)
        self.assertIsNotNone(invalid["car2"]["invalid"])

    def test_non_mappo_is_na(self):
        episode = tte.EpisodeTrackingError(["car2"], enabled=False)
        episode.record(None, None)
        row = episode.fields()
        self.assertIsNone(row["p95_tte_m"])
        self.assertIsNone(row["car2_p95_tte_m"])
        self.assertEqual(row["tte_valid_samples"], 0)
        self.assertIsNone(tte.summarize_tte_rows([row])["mean_p95_tte_m"])

    def test_snapshot_sampling_is_read_only_and_disabled_in_training(self):
        class World:
            calls = 0
            def get_snapshot(self):
                self.calls += 1
                return NS(frame=10, timestamp=NS(elapsed_seconds=.25, delta_seconds=.025),
                          find=lambda actor_id: NS(get_transform=lambda: NS(location=NS(x=2., y=3.))))
        raw = NS(_p95_tte_enabled=False, _sync_server=True, world=World(), _actors={"car2": NS(id=4)})
        info = dict(x=2., y=3., old_metric=123)
        tte.stamp_tracking_observation(raw, "car2", info)
        self.assertEqual(raw.world.calls, 0)
        self.assertNotIn("tte_observation", info)
        raw._p95_tte_enabled = True
        tte.stamp_tracking_observation(raw, "car2", info)
        self.assertTrue(info["tte_observation"]["valid"])
        self.assertEqual((info["x"], info["y"], info["old_metric"]), (2., 3., 123))
        info["x"] = 99
        tte.stamp_tracking_observation(raw, "car2", info)
        self.assertFalse(info["tte_observation"]["valid"])

    def test_resume_csv_preserves_old_metrics_and_missing_p95(self):
        io = real_functions("src/cleanrl_mappo/utils/eval_metrics.py", ["write_csv"], {"csv": csv})
        fn = real_functions("src/cleanrl_mappo/cli/evaluate_routeaware.py", ["_write_csv_compatible"], io)
        old = dict(episode=0, CR=1, RC=.5, TTFC=2., LDE=3.)
        new = dict(episode=1, CR=0, RC=.7, TTFC=5., LDE=4.)
        new.update(tte.EpisodeTrackingError(["car2"]).fields())
        new.update(p95_tte_m=1., tte_valid_samples=2)
        rows = pickle.loads(pickle.dumps([old, new]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "episodes.csv"
            fn["_write_csv_compatible"](path, rows)
            with path.open(newline="") as f:
                loaded = list(csv.DictReader(f))
        self.assertEqual(loaded[0]["p95_tte_m"], "")
        for original, recovered in zip([old, new], loaded):
            for key in ("CR", "RC", "TTFC", "LDE"):
                self.assertEqual(float(recovered[key]), original[key])
        summary = tte.summarize_tte_rows(loaded)
        self.assertEqual(summary["mean_p95_tte_m"], 1.)
        self.assertEqual(summary["tte_valid_episodes"], 1)

    def test_invalid_indices_mask_and_dt(self):
        batch = NS(candidate_waypoints=np.zeros((1, 1, 3, 2, 3)))
        source = {"car2": dict(x=0, y=0, tte_observation=stamp(10))}
        for idx in [-1, 3, float("nan")]:
            refs = tte.capture_selected_references(batch, NS(selected_candidate_idx=np.array([[idx]])),
                ["car2"], source, np.zeros((1, 1, 4)), {"car2": True}, .025)
            self.assertEqual(refs["car2"]["invalid"], "invalid_executed_candidate")
        bad_dt = reference([[0, 0]])
        bad_dt["dt"] = .05
        self.assertEqual(tte.aligned_tracking_error(bad_dt, feedback(0, 0))[1], "unaligned_world_interval")

    def test_real_recovery_serialization_keeps_metric_rows(self):
        fn = real_functions("src/cleanrl_mappo/cli/evaluate_routeaware.py",
                            ["_write_evaluation_state", "_load_evaluation_state"], {"pickle": pickle})
        row = tte.EpisodeTrackingError(["car2"]).fields()
        payload = dict(version=1, signature={"unchanged": True}, episode_rows=[row])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.pkl"
            fn["_write_evaluation_state"](path, payload)
            self.assertEqual(fn["_load_evaluation_state"](path), payload)

    def test_early_collision_fill_retains_execution_proof(self):
        fn = real_functions("src/cleanrl_mappo/runtime/carla/multi_env.py", ["_fill_terminal_collision_infos"])
        raw = NS(_actors={"car2": None, "car3": None},
                 _read_observation=lambda agent: dict(x=0., y=0., tte_observation=stamp(13)))
        infos = {"car2": feedback(0, 0)}
        fn["_fill_terminal_collision_infos"](raw, infos)
        self.assertTrue(infos["car2"]["tte_action_executed"])
        self.assertNotIn("tte_action_executed", infos["car3"])
        episode = tte.EpisodeTrackingError(["car2", "car3"])
        episode.record({agent: reference([[0, 0]] * 3) for agent in ["car2", "car3"]}, infos)
        self.assertEqual(episode.fields()["tte_valid_samples"], 1)
        self.assertEqual(episode.fields()["car3_tte_valid_samples"], 0)

    def test_five_speed_summary_keeps_legacy_metrics(self):
        spec = importlib.util.spec_from_file_location("test_speed_sweep", ROOT / "scripts/evaluate_ego_initial_speed_sweep.py")
        sweep = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sweep)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            args = sweep.parse_args(["checkpoint.pt", "--output-dir", folder, "--episodes-per-speed", "2"])
            _, _, commands = sweep.build_commands(args)
            for speed, destination, _ in commands:
                destination.mkdir()
                (destination / "eval_run_config.json").write_text(json.dumps(dict(
                    status="complete", episodes_completed=2, ego_target_speed_mps=speed,
                    ego_initial_speed_mps=None)))
                rows = [dict(episode=i, ego_target_speed_requested_mps=speed,
                             ego_behavior_max_speed_kmh=speed * 3.6,
                             npc_to_ego_collision_flag=int(i == 0), npc_internal_collision_flag=0,
                             npc_lde_mean_m=2., team_rcbr=.6, rccs_team_episode=.3,
                             rccs_attacker_episode=.4, ttfc_s=1. if i == 0 else 5.,
                             ego_road_completion=.5, p95_tte_m=i * 10.,
                             car2_p95_tte_m=i * 10., tte_valid_samples=2,
                             car2_tte_valid_samples=2) for i in range(2)]
                for name in ["eval_episode_metrics.csv", "paper_metrics.csv"]:
                    sweep.write_rows(destination / name, rows)
                for name in ["eval_summary.csv", "paper_metrics_summary.csv"]:
                    sweep.write_rows(destination / name, [{"CR": .5}])
            overall = sweep.aggregate_results(output, commands, 2, speed_mode="target")
            self.assertEqual(overall["mean_p95_tte_m"], 5.)
            self.assertEqual(overall["car2_mean_p95_tte_m"], 5.)
            self.assertEqual(overall["tte_valid_episodes"], 10)
            self.assertEqual(overall["tte_valid_samples"], 20)
            self.assertEqual(overall["CR"], .5)
            self.assertEqual(overall["RC"], .5)
            self.assertEqual(overall["NPC_LDE_RMSE_m"], 2.)
            self.assertEqual(overall["TTFC_on_hit_s_mean"], 1.)
            loaded = json.loads((output / "overall_summary.json").read_text())
            self.assertEqual(loaded, overall)


if __name__ == "__main__":
    unittest.main()
