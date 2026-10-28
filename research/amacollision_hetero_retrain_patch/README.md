# AMACollision-Hetero-Retrained patch

This patch adds a fixed-vehicle, two-stage retraining path without changing
the official `MADARLINTE2NPCTown03-v0` environment.

The new environments are:

- `MADARLINTE2NPCHeteroTown03-v0`: Town03, Tesla/CarlaCola/Tesla, stage 2
  (`madarl` reward).
- `MADARLINTE2NPCHeteroTown03Stage1-v0`: the same scene and actors, stage 1
  (`corl2017` normal-driving/cooperative reward).

The vehicle blueprint is configured per actor. If an actor has no
`vehicle_blueprint` entry, the original random-pool behavior remains active;
the original ego Lincoln override also remains active in that case.

## Apply

From the root of the server checkout (`D:\multi-carla-master`), apply
`amacollision_hetero_apply.patch` with
`git apply --ignore-space-change --ignore-whitespace`. The patch contains only the
environment registration/spawn changes and new training/environment files.

Apply the collision-accounting patch separately:

```text
git apply --ignore-space-change --ignore-whitespace collision_patch/collision_apply.patch
```

It adds an ego-side count for collisions with the controlled NPC actor IDs and
exposes `valid_collision` in the environment measurements. It does not change
the reward function or episode termination rules.

The new training entry point is
`src/macad_gym/agents/train/MADARL_intersection_2npc_hetero_train.py`.
It uses the same PPO policy class, custom network, observation/action spaces,
and independent `car2`/`car3` policies as the official script. It runs one
stage per invocation and uses the cumulative `timesteps_total` target. The
formal run uses one fixed training seed (`1`); the 500 evaluation cases retain
their separate fixed evaluation seeds.

Example protocol:

```text
stage 1: --stage 1 --stop-timesteps 280000
stage 2: --stage 2 --resume-checkpoint <stage-1-final-checkpoint> --stop-timesteps 800000
```

`--stop-timesteps` is the cumulative RLlib `timesteps_total` target. The
stage-2 command therefore trains approximately 520,000 additional environment
steps after a 280,000-step stage-1 checkpoint. Checkpoint milestone metadata is
written at 200k, 400k, 600k, and 800k (the actual RLlib counter at the first
training result reaching each milestone is recorded).

The baseline-side evaluator is
`src/macad_gym/agents/inference/evaluate_hetero_retrained.py`. Generate the
shared manifest with `generate_eval_manifest.py`, then run one evaluator per
checkpoint. It writes one row per case and reports `CR@2.5s`, `CR@5s`, TTFC in
seconds, LDE, NPC-NPC collisions, and out-of-lane events. The MAPPO evaluator
must consume the same manifest and use the same column definitions before the
two episode tables are joined.

LDE is linearly resampled to a 0.1-second grid before its RMS is computed and
is truncated at the first valid NPC-ego collision, first goal, or evaluation
window. The evaluator also writes `summary.json` with overall and per-speed
means.

The evaluator is supplied as `evaluate_hetero_retrained.py` and as the additive
`evaluator_apply.patch`; copy/apply it after the two patches above. It fails
fast if a reset does not produce the required Tesla/CarlaCola/Tesla actor IDs or
if the manifest is not exactly 500 cases (100 at each target speed).

Before a long run, perform the checks in `validation_checklist.md` and run
the fixed-manifest generator. Do not treat the original random-vehicle
checkpoint as the formal heterogeneous baseline.

For Windows, training and evaluation have separate right-click launchers:

- `run_hetero_train_stage1.bat`: cooperative training to 280k timesteps.
- `run_hetero_train_stage2.bat`: restore stage 1 and continue with `madarl` to
  800k cumulative timesteps.
- `run_hetero_evaluate.bat`: evaluate the completed stage-2 checkpoint on the
  fixed 500-case manifest.

They ask for `CARLA_SERVER` when it is not already set, expect the manifest at
`D:\\multi-carla-master\\evaluation_manifest.csv`, and store outputs below
`ray_results\\AMACollision-Hetero-Retrained\\fixed-seed-1`.

The paper calls the first reward `R_cooperation`. In this server checkout,
`corl2017` is the existing normal-driving reward with destination progress,
velocity change, collision penalty, and lane-departure penalty. The paper's
reported lane-penalty coefficient differs from the checked-in implementation;
this discrepancy must be recorded rather than silently changing the baseline.
