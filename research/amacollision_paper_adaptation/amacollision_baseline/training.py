"""Auditable two-stage PPO runner; imports CARLA/Ray only after --dry-run."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from . import VERSION
from .protocol import MODEL_SPEC, REWARD_NAMES, REWARD_SPEC, fingerprint, profile

DEFAULT_CARLA_SERVER = "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh"


def check_tensorflow_gpu():
    """Require real CUDA execution; XLA_GPU and CPU fallback do not qualify."""
    import tensorflow as tf
    report = {"tensorflow_version": tf.__version__, "tensorflow_path": tf.__file__,
              "cuda_build": bool(tf.test.is_built_with_cuda()),
              "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
              "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", "<unset>")}
    print("TensorFlow GPU preflight:", json.dumps(report, sort_keys=True), flush=True)
    if not report["cuda_build"]:
        raise RuntimeError("--num-gpus > 0 requires a CUDA-enabled TensorFlow build. This TensorFlow is CPU-only; training has not started.")
    graph = tf.Graph()
    config = tf.ConfigProto(allow_soft_placement=False)
    config.gpu_options.allow_growth = True
    with graph.as_default(), tf.Session(graph=graph, config=config) as session:
        devices = [{"name": d.name, "type": d.device_type} for d in session.list_devices()]
        print("TensorFlow visible devices:", json.dumps(devices), flush=True)
        if not any(d["type"] == "GPU" for d in devices):
            raise RuntimeError("TensorFlow exposes no CUDA GPU (XLA_GPU does not count). Check CUDA/cuDNN loading and GPU visibility; training has not started.")
        with tf.device("/gpu:0"):
            image = tf.ones([2, 16, 16, 3], dtype=tf.float32)
            kernel = tf.ones([3, 3, 3, 8], dtype=tf.float32)
            output = tf.nn.conv2d(image, kernel, strides=[1, 1, 1, 1], padding="VALID")
            gradient = tf.gradients(tf.reduce_sum(output), kernel)[0]
        session.run([output, gradient])
    print("TensorFlow GPU convolution forward/backward passed (CPU fallback disabled)", flush=True)


def configure_windowed_carla(server):
    path = Path(server).resolve()
    if not path.is_file():
        raise ValueError("CARLA launcher does not exist: %s" % path)
    if path.name not in ("CarlaUE4.sh", "CarlaUE4.exe"):
        raise ValueError("Windowed baseline requires the original CarlaUE4 launcher, not a wrapper: %s" % path)
    # Never inherit an earlier headless wrapper or dummy display setting.
    os.environ["CARLA_SERVER"] = str(path)
    for key in ("SDL_VIDEODRIVER", "SDL_HINT_VIDEODRIVER"):
        if os.environ.get(key, "").lower() in ("dummy", "offscreen"):
            os.environ.pop(key, None)
    print("CARLA windowed launcher:", path, flush=True)


def tensorflow_session_args(gpus):
    options = {"gpu_options": {"allow_growth": True}, "allow_soft_placement": True}
    if gpus <= 0:
        # Session-local restriction: CARLA subprocess still sees its GPU.
        options["device_count"] = {"GPU": 0}
    return options


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
    temporary.replace(str(path))


def cleanup_recorded_carla(directory):
    """Clean only recorded processes still identifiable as CarlaUE4."""
    import psutil
    for record in Path(directory).glob("carla_*.json"):
        try:
            pid = int(json.loads(record.read_text(encoding="utf-8"))["pid"])
            process = psutil.Process(pid)
            identity = " ".join([process.name()] + process.cmdline())
            if "CarlaUE4" in identity:
                for child in process.children(recursive=True):
                    child.kill()
                process.kill()
                process.wait(timeout=10)
        except psutil.NoSuchProcess:
            pass
        except Exception as exc:
            print("CARLA cleanup warning:", str(exc), flush=True)
            continue
        record.unlink()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("tjunction", "intersection", "roundabout"), required=True)
    parser.add_argument("--stage", choices=("both", "1", "2"), default="both")
    parser.add_argument("--stage1-episodes", type=int, default=3000)
    parser.add_argument("--stage2-episodes", type=int, default=1200)
    parser.add_argument("--stage1-timesteps", type=int, help="Optional stage1 timestep budget instead of episode count")
    parser.add_argument("--stage2-timesteps", type=int, help="Optional ADDITIONAL stage2 timesteps, excluding stage1")
    parser.add_argument("--resume-checkpoint", help="Stage1 checkpoint for starting --stage 2")
    parser.add_argument("--resume", action="store_true", help="Recover this run from its recorded checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--num-gpus", type=float, default=0.0)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--max-auto-restarts", type=int, default=5)
    parser.add_argument("--carla-server", default=DEFAULT_CARLA_SERVER)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for name in ("stage1_episodes", "stage2_episodes", "checkpoint_interval"):
        if getattr(args, name) < 1:
            parser.error(name + " must be positive")
    for name in ("stage1_timesteps", "stage2_timesteps"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(name + " must be positive")
    if args.num_workers < 0 or args.num_gpus < 0 or args.max_auto_restarts < 0:
        parser.error("worker, GPU and restart counts must be nonnegative")
    if args.stage == "2" and not (args.resume_checkpoint or args.resume):
        parser.error("--stage 2 requires a recorded stage1 checkpoint or --resume")
    if args.resume and not args.output_dir:
        parser.error("--resume requires the original --output-dir")
    return args


def experiment_spec(args):
    return {"version": VERSION, "scene": args.scene, "scene_profile": profile(args.scene),
            "seed": args.seed, "rewards": REWARD_SPEC, "model": MODEL_SPEC,
            "physics": {"fixed_delta_seconds": 0.025, "ticks_per_joint_step": 1, "max_episode_steps": 200},
            "training": {"lr": 0.0005, "gamma": 0.99, "clip_param": 0.3,
                         "train_batch_size": 256, "sgd_minibatch_size": 256,
                         "num_sgd_iter": 4, "entropy_coeff": 0.1, "max_seq_len": 32},
            "stage_budgets": {str(stage): {"episodes": getattr(args, "stage%d_episodes" % stage),
                                           "timesteps_instead_of_episodes": getattr(args, "stage%d_timesteps" % stage)} for stage in (1, 2)},
            "notes": ["Heterogeneous comparison protocol, not a bit-identical reproduction of the JSS experiment",
                      "Paper exploration rate and target update interval do not have an unambiguous RLlib PPO equivalent; retain stochastic PPO, do not substitute checkpoint interval for policy updates",
                      "Stage2 static-object/pedestrian collisions receive zero event reward; only other-NPC collisions receive -10",
                      "Stage1 lane penalty is a map-based departure onset; stage2 Ego lane reward is per-step departure state",
                      "Ego is BehaviorAgent cautious, max_speed 15 km/h; NPC control has no PID override or candidate router"]}


def build_trainer_config(scene, stage, seed, workers, gpus, evaluation=False, **env_overrides):
    from gym.spaces import Box, Tuple
    import numpy as np
    ids = [i for i in profile(scene)["vehicles"] if i != "ego"]
    observation = Tuple((Box(0.0, 1.0, shape=(88, 200, 3), dtype=np.float32),
                         Box(-1.0, 1.0, shape=(10,), dtype=np.float32)))
    actions = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    env = dict(scene=scene, stage=stage, seed=seed, evaluation=evaluation)
    env.update(env_overrides)
    # Ray 0.8.4 selects TensorFlow through use_pytorch/eager, not framework.
    return {"env": "AMACollisionPaperAdapted-v1", "env_config": env, "use_pytorch": False, "eager": False, "seed": seed,
            "num_workers": workers, "num_gpus": gpus, "num_envs_per_worker": 1,
            "rollout_fragment_length": 128, "train_batch_size": 256,
            "sgd_minibatch_size": 256, "num_sgd_iter": 4,
            "lr": 0.0005, "gamma": 0.99, "lambda": 1.0, "clip_param": 0.3,
            "kl_coeff": 0.3, "kl_target": 0.03, "vf_loss_coeff": 1.0, "vf_clip_param": 10.0,
            "entropy_coeff": 0.1, "batch_mode": "complete_episodes", "observation_filter": "NoFilter",
            "tf_session_args": tensorflow_session_args(gpus),
            "local_tf_session_args": tensorflow_session_args(gpus),
            "horizon": 200, "model": {"custom_model": "amacollision_paper_model_v1", "max_seq_len": 32,
                                      "use_lstm": False, "vf_share_layers": True},
            "multiagent": {"policies": {i: (None, observation, actions, {}) for i in ids},
                           "policy_mapping_fn": lambda agent_id: agent_id, "policies_to_train": ids},
            "log_level": "WARN"}


def register_runtime():
    import ray
    if ray.__version__ != "0.8.4":
        raise RuntimeError("This adapter targets Ray 0.8.4, got %s. Use a separate legacy baseline environment." % ray.__version__)
    from ray.rllib.models import ModelCatalog
    from ray.tune.registry import register_env
    from .model import AMAPaperModel
    from .environment import PaperAMACollisionEnv
    from macad_gym.carla import multi_env as legacy_runtime
    # Keep the actual legacy Popen target consistent, including cached imports.
    legacy_runtime.SERVER_BINARY = os.environ["CARLA_SERVER"]
    ModelCatalog.register_custom_model("amacollision_paper_model_v1", AMAPaperModel)
    register_env("AMACollisionPaperAdapted-v1", lambda options: PaperAMACollisionEnv(options))


def train(args, output):
    import faulthandler
    import ray
    from ray.rllib.agents.ppo import PPOTrainer
    if args.num_gpus > 0:
        check_tensorflow_gpu()
    register_runtime()
    spec = experiment_spec(args)
    spec_hash = fingerprint(spec)
    state_path = output / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if args.resume and state_path.is_file() else None
    if state is not None and state["spec_hash"] != spec_hash:
        raise ValueError("Resume protocol differs from saved run; refusing to mix experiments")
    stages = [1, 2] if args.stage == "both" else [int(args.stage)]
    checkpoint = args.resume_checkpoint
    if checkpoint:
        parent = Path(checkpoint).parent
        candidates = [parent / "baseline_checkpoint.json", parent.parent / "baseline_checkpoint.json"]
        metadata = next((p for p in candidates if p.is_file()), None)
        if metadata is None:
            raise ValueError("Stage2 requires baseline_checkpoint.json from this adapter, not a MAD-ARL checkpoint")
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved["scene"] != args.scene or saved["stage"] != 1 or saved["spec_hash"] != spec_hash:
            raise ValueError("Stage1 checkpoint scene/protocol mismatch")
    if state:
        checkpoint = state["checkpoint"]
        stages = [s for s in stages if s > state["stage"] or (s == state["stage"] and not state["stage_complete"])]
    ray.init(num_cpus=max(2, args.num_workers + 1), num_gpus=args.num_gpus)
    try:
        for stage in stages:
            config = build_trainer_config(args.scene, stage, args.seed, args.num_workers, args.num_gpus)
            print("[stage%d] Initializing PPOTrainer; TensorFlow session GPUs: %s" % (
                stage, "disabled (CPU training)" if args.num_gpus <= 0 else str(args.num_gpus)), flush=True)
            faulthandler.dump_traceback_later(120, repeat=True)
            try:
                trainer = PPOTrainer(config=config)
            finally:
                faulthandler.cancel_dump_traceback_later()
            print("[stage%d] PPOTrainer initialized" % stage, flush=True)
            try:
                if checkpoint:
                    trainer.restore(checkpoint)
                continuing = state is not None and state["stage"] == stage and not state["stage_complete"]
                base_steps = state["stage_base_steps"] if continuing else int(getattr(trainer, "_timesteps_total", 0) or 0)
                base_episodes = state["stage_base_episodes"] if continuing else int(getattr(trainer, "_episodes_total", 0) or 0)
                # RLlib trainer counters are retained by restore; the first result
                # is checked against saved checkpoint metadata below.
                if checkpoint and not continuing:
                    previous = json.loads((Path(checkpoint).parent / "baseline_checkpoint.json").read_text(encoding="utf-8"))
                    base_steps, base_episodes = previous["timesteps_total"], previous["episodes_total"]
                policy_map = trainer.workers.local_worker().policy_map
                ids = config["multiagent"]["policies_to_train"]
                if policy_map[ids[0]] is policy_map[ids[1]]:
                    raise RuntimeError("NPC policies must be independent")
                with (output / ("stage%d_training.jsonl" % stage)).open("a", encoding="utf-8") as log:
                    while True:
                        print("[stage%d] Collecting CARLA samples and updating PPO" % stage, flush=True)
                        result = trainer.train()
                        steps, episodes = int(result["timesteps_total"]), int(result["episodes_total"])
                        if steps < base_steps or episodes < base_episodes:
                            raise RuntimeError("Restore lost cumulative counters")
                        budget = getattr(args, "stage%d_timesteps" % stage)
                        done = steps - base_steps >= budget if budget is not None else episodes - base_episodes >= getattr(args, "stage%d_episodes" % stage)
                        record = {"stage": stage, "reward_function": REWARD_NAMES[stage], "timesteps_total": steps,
                                  "agent_timesteps_total": result.get("agent_timesteps_total"), "episodes_total": episodes,
                                  "stage_timesteps": steps - base_steps, "stage_episodes": episodes - base_episodes,
                                  "training_iteration": result["training_iteration"],
                                  "policy_reward_mean": result.get("policy_reward_mean"),
                                  "episode_len_mean": result.get("episode_len_mean"),
                                  "episode_reward_mean": result.get("episode_reward_mean")}
                        log.write(json.dumps(record, default=str) + "\n"); log.flush()
                        print(json.dumps(record, default=str), flush=True)
                        if done or int(result["training_iteration"]) % args.checkpoint_interval == 0:
                            checkpoint = trainer.save(str(output / ("stage%d_checkpoints" % stage)))
                            metadata = dict(record, checkpoint=checkpoint, scene=args.scene, spec_hash=spec_hash,
                                            stage_base_steps=base_steps, stage_base_episodes=base_episodes,
                                            stage_complete=bool(done))
                            write_json(Path(checkpoint).parent / "baseline_checkpoint.json", metadata)
                            write_json(state_path, metadata)
                            if done:
                                write_json(output / ("stage%d_final.json" % stage), metadata)
                        if done:
                            state = metadata
                            break
            finally:
                trainer.stop()
    finally:
        ray.shutdown()


def main(argv=None):
    args = parse_args(argv)
    spec = experiment_spec(args)
    if args.dry_run:
        print(json.dumps(spec, indent=2, sort_keys=True))
        return
    configure_windowed_carla(args.carla_server)
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    output = Path(args.output_dir or ("ray_results/AMACollision-PaperAdapted/%s_%s" % (
        args.scene, datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))).resolve()
    config_path = output / "baseline_protocol.json"
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    if config_path.exists():
        if not (args.resume or args.child):
            raise FileExistsError("Run exists; use --resume or a new output directory")
        if json.loads(config_path.read_text(encoding="utf-8")) != spec:
            raise ValueError("Existing run has a different protocol")
        if json.loads((output / "source_hashes.json").read_text(encoding="utf-8")) != sources:
            raise ValueError("Adapter source changed since this run; restore the original code before resuming")
    else:
        if args.resume:
            raise FileNotFoundError("No saved protocol to resume")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Output directory is not empty")
        write_json(config_path, spec)
        write_json(output / "source_hashes.json", sources)
    print("Run directory:", output, flush=True)
    os.environ["AMACOLLISION_CARLA_STATE_DIR"] = str(output / "carla_processes")
    if args.child:
        import faulthandler
        faulthandler.enable()
        train(args, output)
        return
    command = [sys.executable, str(Path(__file__).parents[1] / "train_amacollision_baseline.py")] + list(sys.argv[1:] if argv is None else argv)
    if "--output-dir" not in command:
        command += ["--output-dir", str(output)]
    command.append("--child")
    for restart in range(args.max_auto_restarts + 1):
        cleanup_recorded_carla(output / "carla_processes")
        code = subprocess.call(command)
        cleanup_recorded_carla(output / "carla_processes")
        if code == 0:
            return
        if restart >= args.max_auto_restarts or not (output / "run_state.json").is_file():
            raise RuntimeError("Training failed (exit %d); no recoverable checkpoint or restart budget exhausted. Run: %s" % (code, output))
        if "--resume" not in command:
            command.append("--resume")
        print("Recovering from recorded checkpoint, attempt %d/%d" % (restart + 1, args.max_auto_restarts), flush=True)
        time.sleep(5)
