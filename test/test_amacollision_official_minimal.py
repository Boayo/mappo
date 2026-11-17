"""Checks of the source-only update without installing CARLA/legacy TF locally."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / 'tmp/amacollision_official_minimal'
RELEASE = Path('E:/AMACollision-main')
RUNNER = PATCH/'src/macad_gym/agents/train/official_baseline_train.py'
spec = importlib.util.spec_from_file_location('official_runner_test', RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def get_dict(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and
                any(isinstance(t,ast.Attribute) and t.attr=='configs' for t in n.targets))
    return ast.literal_eval(node)


@pytest.mark.parametrize('scene', ['tjunction','intersection','roundabout'])
def test_scene_has_official_features_cpu_and_two_policy_npcs(scene):
    cfg = runner.scene_config(scene, 1)
    assert len(cfg['actors']) == 3
    assert cfg['env']['using_imitation_model'] and cfg['env']['tf_cpu_only']
    assert not cfg['env']['discrete_actions'] and cfg['env']['render']
    assert cfg['env']['fixed_delta_seconds'] == .025
    assert cfg['scenarios']['max_steps'] == 200
    assert cfg['actors']['ego']['auto_control']
    for actor, settings in cfg['actors'].items():
        assert settings['frame_skip'] is False
        if actor != 'ego':
            assert settings['auto_control'] is False
            assert settings['reward_function'] == 'amac_cooperative'
    other = runner.scene_config(scene, 2)
    assert all(v['reward_function']=='amac_adversarial' for k,v in other['actors'].items() if k!='ego')


def test_tjunction_swap_and_intersection_do_not_swap():
    tj = runner.scene_config('tjunction',2)
    assert tj['scenarios']['actors']['car2']['start'][:2] == [147.6,62.6]
    assert tj['actors']['car2']['vehicle_blueprint'] == 'vehicle.carlamotors.carlacola'
    inter = runner.scene_config('intersection',2)
    assert inter['scenarios']['actors']['car2']['start'][:2] == [-101,-136.8]


def test_official_step_observation_and_model_are_not_rewritten():
    a=ast.parse((RELEASE/'src/macad_gym/carla/multi_env.py').read_text(encoding='utf-8'))
    b=ast.parse((PATCH/'src/macad_gym/carla/multi_env.py').read_text(encoding='utf-8'))
    for name in ('step','_step','_encode_obs'):
        left=next(n for n in ast.walk(a) if isinstance(n,ast.FunctionDef) and n.name==name)
        right=next(n for n in ast.walk(b) if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(left)==ast.dump(right)
    assert not (PATCH/'src/macad_gym/agents/train/models.py').exists()
    assert not (PATCH/'amacollision_baseline').exists()


def test_rewards_from_real_updated_source():
    tree=ast.parse((PATCH/'src/macad_gym/carla/reward.py').read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Reward')
    ns={}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'official_reward','exec'),ns)
    reward=ns['Reward']()
    prev=dict(distance_to_goal=10.,forward_speed=5.,collision_to_ego=0.,collision_vehicles=0.,collision_other=0.,collision_pedestrians=0.,intersection_offroad=0.,intersection_otherlane=0.)
    curr=dict(prev,distance_to_goal=8.,forward_speed=6.,collision_to_ego=1.)
    assert reward.compute_reward(prev,curr,prev,prev,'amac_cooperative') == pytest.approx(2+.5-5)
    assert reward.compute_reward(prev,curr,prev,prev,'amac_adversarial') == pytest.approx(.5*5/9+.2*2+100)
    assert reward.compute_reward(curr,curr,prev,prev,'amac_adversarial') == pytest.approx(.5*5/9)


@pytest.mark.parametrize('scene',['tjunction','intersection','roundabout'])
def test_reuses_released_default_policy(monkeypatch,scene):
    # Real released policy function executes with small stand-ins for spaces.
    def box(*args,**kwargs): return ('Box',args,kwargs)
    space=ModuleType('gym.spaces');space.Box=box;space.Tuple=lambda value:('Tuple',value);space.Discrete=lambda value:('Discrete',value)
    module=ModuleType('ray.rllib.agents.ppo.ppo_tf_policy');module.PPOTFPolicy=object()
    monkeypatch.setitem(sys.modules,'gym.spaces',space)
    monkeypatch.setitem(sys.modules,'ray.rllib.agents.ppo.ppo_tf_policy',module)
    # Reuse original training scripts from the actual release directory.
    cfg=runner.scene_config(scene,1)
    monkeypatch.setattr(runner,'__file__',str(RELEASE/'src/macad_gym/agents/train/official_baseline_train.py'))
    args=runner.parse_args(['--scene',scene])
    policy=runner.official_policy(args,cfg)
    assert policy[2][0]=='Box' and policy[2][2]['shape']==(2,)
    assert policy[3]['model']['custom_model']=='carla_imitation_model'
    assert policy[3]['model']['use_lstm'] is (scene!='roundabout')


def test_every_updated_source_supports_python36():
    for path in PATCH.rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), feature_version=(3,6))


def test_real_environment_seed_accepts_ray_argument_and_repeats(monkeypatch):
    import random
    import numpy as np
    from contextlib import nullcontext
    tree=ast.parse((PATCH/'src/macad_gym/carla/multi_env.py').read_text(encoding='utf-8'))
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='seed')
    # Model the old inherited stub and call the actual concrete implementation.
    class OldInterface:
        def seed(self): raise NotImplementedError
    gym=ModuleType('gym');utils=ModuleType('gym.utils')
    utils.seeding=SimpleNamespace(np_random=lambda seed:(np.random.RandomState(seed),seed))
    monkeypatch.setitem(sys.modules,'gym',gym)
    monkeypatch.setitem(sys.modules,'gym.utils',utils)
    namespace=dict(np=np,random=random)
    exec(compile(ast.Module(body=[method],type_ignores=[]),'real_env_seed','exec'),namespace)
    concrete=type('Concrete',(OldInterface,),dict(seed=namespace['seed']))
    env=concrete()
    calls=[]
    env.action_space=SimpleNamespace(seed=calls.append)
    env.observation_space=SimpleNamespace(seed=calls.append)
    random_state, numpy_state=random.getstate(),np.random.get_state()
    try:
        assert env.seed(7)==[7]
        first=(random.random(),np.random.random(),env.np_random.random_sample())
        env.seed(7)
        assert (random.random(),np.random.random(),env.np_random.random_sample())==first
        assert calls==[7,7,7,7]
    finally:
        random.setstate(random_state);np.random.set_state(numpy_state)


def test_full_stage1_checkpoint_automatically_restored_for_stage2(monkeypatch,tmp_path):
    restores=[]
    class Trainer:
        def __init__(self,config):
            self.stage=config['env_config']['stage'];self.steps=0;self.episodes=0;self.iteration=0
            self.workers=SimpleNamespace(local_worker=lambda:SimpleNamespace(policy_map={'car2':object(),'car3':object()}))
        def restore(self,path):
            data=json.loads(Path(path).read_text());self.steps=data['steps'];self.episodes=data['episodes'];self.iteration=data['iteration']
            restores.append((self.stage,self.steps))
        def train(self):
            self.steps+=10;self.episodes+=1;self.iteration+=1
            return dict(timesteps_total=self.steps,episodes_total=self.episodes,training_iteration=self.iteration)
        def save(self,path):
            directory=Path(path)/('checkpoint_%d'%self.iteration);directory.mkdir(parents=True,exist_ok=True)
            path=directory/('checkpoint-%d'%self.iteration)
            path.write_text(json.dumps(dict(steps=self.steps,episodes=self.episodes,iteration=self.iteration)))
            return str(path)
        def stop(self): pass
    ray=ModuleType('ray');ray.init=lambda **kwargs:None;ray.shutdown=lambda:None
    ppo=ModuleType('ray.rllib.agents.ppo');ppo.PPOTrainer=Trainer
    registry=ModuleType('ray.tune.registry');registry.register_env=lambda *args:None
    models=ModuleType('models');models.register_carla_imitation_model=lambda:None
    for name,value in [('ray',ray),('ray.rllib.agents.ppo',ppo),('ray.tune.registry',registry),('models',models)]:
        monkeypatch.setitem(sys.modules,name,value)
    monkeypatch.setattr(runner,'trainer_config',lambda args,stage:dict(env_config=dict(stage=stage),multiagent=dict(policies_to_train=['car2','car3'])))
    args=runner.parse_args(['--stage1-timesteps','20','--stage2-timesteps','30'])
    runner.train(args,tmp_path)
    assert restores==[(2,20)]
    assert json.loads((tmp_path/'stage2_final.json').read_text())['timesteps_total']==50
