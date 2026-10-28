"""Mechanism checks for the baseline adaptation, independent of legacy runtime."""
import ast
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "research/amacollision_paper_adaptation"
sys.path.insert(0, str(ADAPTER))
from amacollision_baseline import protocol as p
from amacollision_baseline import training as t
from amacollision_baseline import evaluation as e


def info(**kwargs):
    row = dict(distance_to_goal=10., forward_speed=5., lane_departure=0.,
               collision_to_ego=0., collision_vehicles=0., collision_other=0., collision_pedestrians=0.)
    row.update(kwargs)
    return row


def test_paper_reward_credit_and_cumulative_counters():
    previous = info()
    current = info(distance_to_goal=8., forward_speed=6., collision_to_ego=1.)
    parts = p.reward_components(1, previous, current, previous, previous)
    assert sum(parts.values()) == pytest.approx(2. + .5 - 5.)
    parts = p.reward_components(2, previous, current, previous, info(lane_departure=1.))
    assert parts == pytest.approx(dict(progress=.4, speed=.5*5/9, collision_to_ego=100., npc_collision=0., ego_lane_departure=.2))
    assert p.reward_components(2, current, current, previous, previous)["collision_to_ego"] == 0.
    assert p.reward_components(2, previous, info(collision_vehicles=1), previous, previous)["npc_collision"] == -10.
    assert p.reward_components(2, previous, info(collision_other=1), previous, previous)["npc_collision"] == 0.


@pytest.mark.parametrize("speed,expected", [(0.,-.5/9),(1.,0.),(10.,.5),(12.,-1./9)])
def test_speed_reward_boundaries(speed, expected):
    assert p.reward_components(2, info(), info(forward_speed=speed), info(), info())["speed"] == pytest.approx(expected)


def test_lane_state_is_not_repeated_cumulative_sensor_events():
    previous = info(intersection_otherlane=20, lane_departure=1.)
    current = info(intersection_otherlane=20, lane_departure=1.)
    assert p.reward_components(1, previous, current, previous, current)["lane_departure"] == 0.
    assert p.reward_components(2, previous, current, previous, current)["ego_lane_departure"] == .2


@pytest.mark.parametrize("scene,ids", [("tjunction",["ego","car2","car3"]),("intersection",["ego","car2","car3"]),("roundabout",["ego","car1","car2"])])
def test_scene_and_policy_contract(scene, ids):
    cfg = p.build_env_config(scene, 2)
    assert list(cfg["actors"]) == ids
    assert cfg["env"]["fixed_delta_seconds"] == .025
    assert cfg["scenarios"]["max_steps"] == 200
    assert all(cfg["actors"][i]["reward_function"] == "paper_adversarial" for i in ids[1:])
    assert all(not cfg["actors"][i]["frame_skip"] for i in ids)
    assert all(cfg["actors"][i]["camera_type"] == "semseg" for i in ids)
    assert not cfg["env"]["using_imitation_model"] and not cfg["env"]["discrete_actions"]
    cfg["scenarios"]["actors"]["ego"]["start"][0] = -999
    assert p.profile(scene)["routes"]["ego"]["start"][0] != -999


def test_route_assignment_matches_the_intended_comparison():
    assert p.profile("tjunction")["routes"]["car2"]["start"][:2] == [147.6,62.6]
    assert p.profile("tjunction")["routes"]["car3"]["start"][:2] == [188,59]
    assert p.profile("intersection")["routes"]["car2"]["start"][:2] == [-101,-136.8]
    assert p.profile("intersection")["routes"]["car3"]["start"][:2] == [-85.2,-156]
    assert p.profile("roundabout")["vehicles"]["car1"] == "vehicle.tesla.model3"
    assert p.profile("roundabout")["vehicles"]["car2"] == "vehicle.carlamotors.carlacola"


def test_joint_action_advances_one_tick_and_reward_uses_post_tick_state():
    # Execute the actual method against a fake CARLA world, no sensor/server needed.
    tree = ast.parse((ADAPTER / "amacollision_baseline/environment.py").read_text(encoding="utf-8"))
    method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name == "step")
    ns = dict(np=np, copy=importlib.import_module("copy"),
              carla=SimpleNamespace(VehicleControl=lambda **kwargs: kwargs), reward_components=p.reward_components)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "baseline_step", "exec"), ns)
    actors = {i: SimpleNamespace(apply_control=lambda control: None) for i in ["ego","car2","car3"]}
    agents = {i: SimpleNamespace(done=lambda:False,run_step=lambda: {}) for i in actors}
    before = {i:info() for i in actors}
    after = {i:info(collision_to_controlled_npc=0.) for i in actors}
    ticked = []
    def fresh():
        assert ticked == [True]
        return after
    env = SimpleNamespace(controlled_ids=("car2","car3"), _actors=actors, _behavior_agents=agents,
                          _joint_step=0, _num_steps={}, _done_dict={}, options={}, stage=2,
                          last_infos=before, _fresh_infos=fresh, _observations=lambda frame: {},
                          _wait_for_frame=lambda frame:None,
                          world=SimpleNamespace(tick=lambda:ticked.append(True)))
    _, rewards, dones, _ = ns['step'](env,{"car2":[.2,0.],"car3":[.2,0.]})
    assert len(ticked)==1 and env._joint_step==1 and not dones["__all__"]
    env._joint_step=199
    ticked.clear()
    assert ns['step'](env,{"car2":[0.,0.],"car3":[0.,0.]})[2]["__all__"]


def test_old_madarl_checkpoints_cannot_be_evaluated(tmp_path):
    old = tmp_path / "checkpoint-100"
    old.write_bytes(b"old")
    with pytest.raises(ValueError, match="not from the paper adapter"):
        e.checkpoint_protocol(old)


def test_camera_cleanup_releases_handle_before_legacy_destructor():
    tree = ast.parse((ADAPTER / "amacollision_baseline/environment.py").read_text(encoding="utf-8"))
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_clean_world")
    class Legacy:
        def _clean_world(self):
            # The original CameraManager destructor destroys any non-None handle.
            assert all(camera.sensor is None for camera in self._cameras.values())
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "camera_cleanup", "exec"), namespace)
    adapter = type("PaperAMACollisionEnv", (Legacy,), {"_clean_world": namespace["_clean_world"]})
    namespace["PaperAMACollisionEnv"] = adapter
    calls = []
    sensor = SimpleNamespace(is_alive=True, stop=lambda:calls.append("stop"), destroy=lambda:calls.append("destroy"))
    env = adapter()
    env._cameras = {"car2":SimpleNamespace(sensor=sensor), "car3":SimpleNamespace(sensor=SimpleNamespace(is_alive=False))}
    env._clean_world()
    env._clean_world()
    assert calls == ["stop", "destroy"]


@pytest.mark.parametrize("scene", ["tjunction", "intersection", "roundabout"])
def test_spectator_covers_scene_and_does_not_advance_physics(scene):
    tree = ast.parse((ADAPTER / "amacollision_baseline/environment.py").read_text(encoding="utf-8"))
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_set_spectator_view")
    namespace = {"carla": SimpleNamespace(Location=lambda **kw:SimpleNamespace(**kw),
                Rotation=lambda **kw:kw, Transform=lambda loc, rot:(loc, rot))}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "spectator", "exec"), namespace)
    views = []
    env = SimpleNamespace(scene_profile=p.profile(scene), world=SimpleNamespace(
        get_spectator=lambda:SimpleNamespace(set_transform=views.append)))
    namespace["_set_spectator_view"](env)
    location, rotation = views[0]
    assert rotation["pitch"] == -90
    for route in env.scene_profile["routes"].values():
        for key in ("start", "end"):
            x, y = route[key][:2]
            assert abs(x-location.x) < location.z
            assert abs(y-location.y) < location.z*9/16


def test_dry_run_requires_no_carla_or_tensorflow(capsys):
    t.main(["--scene","intersection","--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["rewards"]["adversarial"]["collision_to_ego"] == 100.
    assert result["physics"]["ticks_per_joint_step"] == 1


def test_trainer_selects_tf_graph_with_ray084_options():
    tree = ast.parse((ADAPTER / "amacollision_baseline/training.py").read_text(encoding="utf-8"))
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_trainer_config")
    config = next(n.value for n in factory.body if isinstance(n, ast.Return))
    values = {key.value: value for key, value in zip(config.keys, config.values)}
    assert "framework" not in values
    assert ast.literal_eval(values["use_pytorch"]) is False
    assert ast.literal_eval(values["eager"]) is False


def test_windowed_launcher_ignores_stale_headless_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CARLA_SERVER", "/old/carla_headless_baseline.sh")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_HINT_VIDEODRIVER", "offscreen")
    assert t.parse_args(["--scene", "tjunction"]).carla_server == "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh"
    server = tmp_path / "CarlaUE4.sh"
    server.write_text("#!/bin/bash\n", encoding="utf-8")
    t.configure_windowed_carla(str(server))
    import os
    assert os.environ["CARLA_SERVER"] == str(server.resolve())
    assert "SDL_VIDEODRIVER" not in os.environ
    assert "SDL_HINT_VIDEODRIVER" not in os.environ
    wrapper = tmp_path / "carla_headless_baseline.sh"
    wrapper.write_text("#!/bin/bash\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a wrapper"):
        t.configure_windowed_carla(str(wrapper))


def test_server_window_fix_repairs_old_files_and_is_repeatable(tmp_path):
    import shutil
    import subprocess
    checkout = tmp_path / "checkout"
    shutil.copytree(str(ADAPTER), str(checkout))
    training = checkout / "amacollision_baseline/training.py"
    text = training.read_text(encoding="utf-8").replace('"use_pytorch": False, "eager": False', '"framework": "tf"')
    text = text.replace('    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")', '    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")\n    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")')
    training.write_text(text, encoding="utf-8")
    environment = checkout / "amacollision_baseline/environment.py"
    environment.write_text(environment.read_text(encoding="utf-8").replace('            camera.sensor = None\n', ''), encoding="utf-8")
    script = Path("E:/AMACollision-main/fix_amacollision_windowed.py")
    subprocess.run([sys.executable, str(script)], cwd=str(checkout), check=True, capture_output=True)
    first = training.read_bytes()
    subprocess.run([sys.executable, str(script)], cwd=str(checkout), check=True, capture_output=True)
    assert training.read_bytes() == first
    assert '"framework"' not in training.read_text(encoding="utf-8")
    assert 'os.environ.setdefault("SDL_VIDEODRIVER", "dummy")' not in training.read_text(encoding="utf-8")
    assert 'camera.sensor = None' in environment.read_text(encoding="utf-8")
    assert '-RenderOffScreen' not in (checkout / 'carla_windowed_baseline.sh').read_text(encoding="utf-8")
    assert list((checkout / 'baseline_adapter_backups').rglob('training.py'))


def test_all_adaptation_sources_parse_under_python36():
    for path in ADAPTER.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3,6))


def test_stage2_uses_additional_budget_and_complete_stage1_restore(monkeypatch, tmp_path):
    import types
    restores = []
    class FakeTrainer:
        def __init__(self, config):
            self.stage = config['env_config']['stage']
            self.steps = 0; self.episodes = 0; self.iteration = 0
            self.workers = SimpleNamespace(local_worker=lambda:SimpleNamespace(policy_map={'car2':object(),'car3':object()}))
        def restore(self, checkpoint):
            payload = json.loads(Path(checkpoint).read_text())
            self.steps, self.episodes, self.iteration = payload['steps'], payload['episodes'], payload['iteration']
            restores.append((self.stage,self.steps))
        def train(self):
            self.steps += 10; self.episodes += 1; self.iteration += 1
            return dict(timesteps_total=self.steps,episodes_total=self.episodes,training_iteration=self.iteration)
        def save(self, path):
            directory = Path(path)/('checkpoint_%d'%self.iteration)
            directory.mkdir(parents=True,exist_ok=True)
            checkpoint = directory/('checkpoint-%d'%self.iteration)
            checkpoint.write_text(json.dumps(dict(steps=self.steps,episodes=self.episodes,iteration=self.iteration)))
            return str(checkpoint)
        def stop(self): pass
    ray = types.ModuleType('ray');ray.init=lambda **kwargs:None;ray.shutdown=lambda:None
    ppo = types.ModuleType('ray.rllib.agents.ppo');ppo.PPOTrainer=FakeTrainer
    for name in ['ray.rllib','ray.rllib.agents']:
        monkeypatch.setitem(sys.modules,name,types.ModuleType(name))
    monkeypatch.setitem(sys.modules,'ray',ray)
    monkeypatch.setitem(sys.modules,'ray.rllib.agents.ppo',ppo)
    monkeypatch.setattr(t,'register_runtime',lambda:None)
    monkeypatch.setattr(t,'build_trainer_config',lambda scene,stage,*args:{'env_config':{'stage':stage},'multiagent':{'policies_to_train':['car2','car3']}})
    args=t.parse_args(['--scene','tjunction','--stage1-timesteps','20','--stage2-timesteps','30'])
    t.train(args,tmp_path)
    first=json.loads((tmp_path/'stage1_final.json').read_text())
    second=json.loads((tmp_path/'stage2_final.json').read_text())
    assert first['timesteps_total']==20
    assert second['timesteps_total']==50
    assert second['stage_base_steps']==20
    assert second['stage_timesteps']==30
    assert restores==[(2,20)]


def test_gpu_preflight_rejects_cpu_only_tensorflow(monkeypatch):
    tf = SimpleNamespace(__version__="1.15.0", __file__="cpu_tensorflow/__init__.py",
                         test=SimpleNamespace(is_built_with_cuda=lambda:False))
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    with pytest.raises(RuntimeError, match="CPU-only"):
        t.check_tensorflow_gpu()


def test_cpu_sessions_hide_gpu_without_hiding_it_from_carla(monkeypatch):
    import os
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    before = dict(os.environ)
    cpu = t.tensorflow_session_args(0)
    assert cpu["device_count"] == {"GPU": 0}
    assert cpu["gpu_options"]["allow_growth"] is True
    assert dict(os.environ) == before
    gpu = t.tensorflow_session_args(1)
    assert "device_count" not in gpu
    assert dict(os.environ) == before


@pytest.mark.parametrize("relative", [
    "intersection/threeway_intersection/Tjunction2NPC.py",
    "intersection/fourway_intersection/Intersection_3NPC.py",
    "roundabout/roundabout.py",
])
def test_official_scenes_disable_mixed_policy_planner_control(relative):
    source = Path("E:/AMACollision-main/src/macad_gym/envs") / relative
    tree = ast.parse(source.read_text(encoding="utf-8"))
    configs = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and t.attr == "configs" for t in n.targets))
    config = ast.literal_eval(configs)
    for actor, settings in config["actors"].items():
        if actor == "ego":
            continue
        assert settings.get("frame_skip", False) is False, actor
        assert settings["auto_control"] is False, actor
        assert settings["manual_control"] is False, actor


def test_official_control_branch_uses_policy_on_every_step_when_frame_skip_off():
    source = Path("E:/AMACollision-main/src/macad_gym/carla/multi_env.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and isinstance(n.test, ast.Subscript)
                  and isinstance(n.test.value, ast.Name) and n.test.value.id == "config"
                  and ast.literal_eval(n.test.slice) == "manual_control")
    code = compile(ast.Module(body=[branch], type_ignores=[]), "official_control_branch", "exec")
    applied = []
    planned_control = object()
    env = SimpleNamespace(_actors={"car1":SimpleNamespace(apply_control=applied.append)},
                          _num_steps={"car1":0})
    namespace = dict(self=env, actor_id="car1", control=planned_control,
                     throttle=.4, steer=.2, brake=0., hand_brake=False, reverse=False,
                     carla=SimpleNamespace(VehicleControl=lambda **kw:kw),
                     config=dict(manual_control=False, auto_control=False, frame_skip=False, type="vehicle_4W"))
    for step in range(20):
        env._num_steps["car1"] = step
        exec(code, namespace)
    assert len(applied) == 20
    assert all(isinstance(control, dict) and control["throttle"] == .4 for control in applied)
    applied.clear()
    namespace["config"]["frame_skip"] = True
    for step in range(10):
        env._num_steps["car1"] = step
        exec(code, namespace)
    assert all(isinstance(control, dict) for control in applied[:5])
    assert all(control is planned_control for control in applied[5:])


def test_gpu_preflight_rejects_xla_only_device(monkeypatch):
    class Graph:
        def as_default(self): return self
        def __enter__(self): return self
        def __exit__(self, *args): pass
    class Session(Graph):
        def __init__(self, **kwargs): pass
        def list_devices(self):
            return [SimpleNamespace(name="CPU:0", device_type="CPU"),
                    SimpleNamespace(name="XLA_GPU:0", device_type="XLA_GPU")]
    tf = SimpleNamespace(__version__="1.15.0", __file__="tf/__init__.py",
                         test=SimpleNamespace(is_built_with_cuda=lambda:True), Graph=Graph, Session=Session,
                         ConfigProto=lambda **kwargs:SimpleNamespace(gpu_options=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        t.check_tensorflow_gpu()
