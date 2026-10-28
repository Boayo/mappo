"""Local static/reward checks; --model additionally runs TF1/Ray forward/backward."""
import argparse
import ast
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from amacollision_baseline.protocol import MODEL_SPEC, build_env_config, profile, reward_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="Require CUDA GPU convolution forward/backward without starting CARLA")
    args = parser.parse_args()
    for path in (ROOT / "amacollision_baseline").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"))
    previous = {"distance_to_goal": 10.0, "forward_speed": 5.0, "lane_departure": 0.0}
    current = dict(previous, collision_to_ego=1.0)
    parts = reward_components(2, previous, current, previous, previous)
    assert parts["collision_to_ego"] == 100.0
    assert reward_components(2, previous, dict(previous, collision_vehicles=1), previous, previous)["npc_collision"] == -10.0
    assert reward_components(1, previous, current, previous, previous)["collision"] == -5.0
    assert reward_components(2, previous, dict(previous, forward_speed=12), previous, previous)["speed"] < 0
    for scene in ("tjunction", "intersection", "roundabout"):
        config = build_env_config(scene, 2)
        assert len(config["actors"]) == 3 and not config["env"]["discrete_actions"]
        assert config["scenarios"]["max_steps"] == 200
        print(scene, profile(scene)["vehicles"], "paper_adversarial; 200 x 0.025s")
    height, width = MODEL_SPEC["image_shape"][:2]
    for kernel, stride in zip(MODEL_SPEC["conv_kernels"], MODEL_SPEC["conv_strides"]):
        height, width = (height - kernel) // stride + 1, (width - kernel) // stride + 1
        assert min(height, width) > 0
    print("Static and reward checks passed; encoder final spatial size:", height, width)
    if args.gpu:
        from amacollision_baseline.training import check_tensorflow_gpu
        check_tensorflow_gpu()
    if not args.model:
        return
    import numpy as np
    from gym.spaces import Box, Tuple
    from amacollision_baseline.model import AMAPaperModel, tf
    from amacollision_baseline.training import build_trainer_config
    from ray.rllib.agents.ppo import PPOTrainer
    from ray.rllib.agents.ppo.ppo import DEFAULT_CONFIG
    for scene in ("tjunction", "intersection", "roundabout"):
        for stage in (1, 2):
            config = build_trainer_config(scene, stage, 1, 0, 0)
            PPOTrainer.merge_trainer_configs(DEFAULT_CONFIG, config)
        config = build_trainer_config(scene, 2, 1, 0, 0, evaluation=True)
        PPOTrainer.merge_trainer_configs(DEFAULT_CONFIG, config)
    print("Ray PPO training/evaluation config merge passed for all three scenes")
    tf.reset_default_graph()
    tf.set_random_seed(1)
    observation = Tuple((Box(0., 1., shape=(88, 200, 3)), Box(-1., 1., shape=(10,))))
    with tf.Session(config=tf.ConfigProto(device_count={"GPU": 0})) as session:
        model = AMAPaperModel(observation, Box(-1., 1., shape=(2,)), 4, {}, "test_model")
        images = tf.placeholder(tf.float32, (None, 88, 200, 3))
        measured = tf.placeholder(tf.float32, (None, 10))
        state = [tf.placeholder(tf.float32, (None, 64)) for _ in range(4)]
        lengths = tf.placeholder(tf.int32, (None,))
        logits, next_state = model.forward({"obs": (images, measured)}, state, lengths)
        values = model.value_function()
        loss = tf.reduce_mean(tf.square(logits)) + tf.reduce_mean(tf.square(values - 1.0))
        train_op = tf.train.AdamOptimizer(1e-4).minimize(loss, var_list=model.trainable_variables())
        session.run(tf.global_variables_initializer())
        feed = {images: np.ones((6, 88, 200, 3), np.float32) * 0.3,
                measured: np.ones((6, 10), np.float32) * 0.1, lengths: [3, 1]}
        feed.update({s: np.zeros((2, 64), np.float32) for s in state})
        out, val, states = session.run([logits, values, next_state], feed_dict=feed)
        assert out.shape == (6, 4) and val.shape == (6,)
        assert all(v.shape == (2, 64) for v in states)
        assert np.isfinite(out).all() and np.isfinite(val).all()
        before = session.run(model.trainable_variables())
        session.run(train_op, feed_dict=feed)
        after = session.run(model.trainable_variables())
        assert any(not np.array_equal(a, b) for a, b in zip(before, after))
    print("TF model forward, four recurrent states, padded sequences and backward update passed")


if __name__ == "__main__":
    main()
