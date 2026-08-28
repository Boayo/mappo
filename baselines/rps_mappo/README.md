# RPS-MAPPO baseline

This directory contains an isolated recurrent parameter-sharing MAPPO baseline.
It adds no route candidates, Router, Router-follow loss, feasibility filter, or
offline feasibility critic. Existing project files are not modified.

## Architecture

- Shared frozen ResNet18 backbone with a rolling three-frame feature cache.
- Independent actor and critic projection/vector/fusion branches.
- One shared GRU actor; each NPC owns an independent hidden state.
- One recurrent centralized critic over the concatenated two-NPC features.
- Direct tanh-squashed `[forward, steer]` control. Positive `forward` is CARLA
  throttle and negative `forward` is CARLA brake.

## Formal Intersection training

From the repository root:

```bash
python baselines/rps_mappo/train_intersection2npc.py
```

Right-click execution uses 800,000 environment steps and writes to:

```text
logs/baselines/rps_mappo/intersection2npc_<timestamp>/
```

The baseline restores its own 512-step episode horizon after every reset. This
is local to RPS-MAPPO; the legacy Intersection scenario's shorter default is
not edited.

To continue the same run, set `RIGHT_CLICK_RESUME_CHECKPOINT` in
`train_intersection2npc.py` or pass:

```bash
python baselines/rps_mappo/train_intersection2npc.py \
  --resume /path/to/run/checkpoints/latest.pt
```

The launcher keeps metrics and checkpoints in the checkpoint's original run
directory. It can recover up to five fatal CARLA worker exits. It does not use
episode-count preventive restarts. On recovery, metric rows newer than
`latest.pt` are removed before appending, so rolled-back worker progress cannot
create duplicate or non-monotonic curves.

Use `--dry-run` to validate the resolved assets and print the complete config
without starting CARLA.

## Smoke evaluation

Set `RIGHT_CLICK_CHECKPOINT` in `evaluate_intersection2npc.py`, or run:

```bash
python baselines/rps_mappo/evaluate_intersection2npc.py \
  --checkpoint /path/to/run/checkpoints/latest.pt
```

The default smoke protocol is 20 stochastic episodes on CUDA, collision
termination enabled, and start jitter of 5.0 m longitudinal, 0.4 m lateral,
and 5 degrees yaw. This is a plumbing/behavior check, not the 500-episode paper
evaluation.

## Tests

```bash
pytest -q baselines/rps_mappo/tests
```

The tests do not start CARLA and inject a dummy image backbone, so they do not
download torchvision weights.
