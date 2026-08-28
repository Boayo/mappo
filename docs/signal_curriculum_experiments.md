# Signalized parameterized-scenario experiment protocol

## Frozen scope

The formal method is **signalized parameterized scenarios + fixed curriculum +
realism evaluation**. It uses the original Tesla Model 3, CarlaCola and their
legacy per-vehicle offline critics. Team-reward weights are fixed to zero. New
vehicle calibration, dynamics conditioning and the unified critic are excluded.

The legacy path is isolated: `MAPPOConfig` defaults to the original unsignalized
four-way environment with signal observation, signal penalty and curriculum
jitter disabled. E1--E4 opt in only through the dedicated signal environment ID
and runner, so existing checkpoints and results remain valid baselines.

Actor signal input contains a four-state one-hot vector (red/yellow/green/unknown)
and normalized distance. Exact remaining phase time is appended only to the
centralized critic.

## Train E1--E4

Set `SCRIPT_EXPERIMENT` in `scripts/run_signal_curriculum_experiment.py`, or run:

```powershell
python scripts/run_signal_curriculum_experiment.py --experiment E1
python scripts/run_signal_curriculum_experiment.py --experiment E2
python scripts/run_signal_curriculum_experiment.py --experiment E3
```

- E1: fixed signalized scene, L0, 600k total environment steps.
- E2: Direct-L2 from scratch, 600k total environment steps.
- E3: L0 200k, resume L1 to 350k, resume L2 to 600k
  (stage budgets: 200k + 150k + 250k).
- E4: optional E3 ablation with red-light penalty set to zero.

Use `--dry-run` to inspect commands without starting CARLA. Episode-level
`episode_metrics.csv` records the curriculum level, seed, per-agent longitudinal
position offsets, per-agent speed offsets and sampled phase offset.

## Evaluate

Evaluate each new checkpoint on the same 200 L2 episodes:

```powershell
python scripts/evaluate_signal_curriculum_experiment.py --experiment E1
python scripts/evaluate_signal_curriculum_experiment.py --experiment E2
python scripts/evaluate_signal_curriculum_experiment.py --experiment E3
```

For the existing unsignalized E0 checkpoint, provide its path explicitly. E0 is
evaluated at L0 because it is the original fixed-scene reference:

```powershell
python scripts/evaluate_signal_curriculum_experiment.py --experiment E0 `
  --checkpoint PATH_TO_EXISTING_BASELINE.pt
```

Evaluation writes episode CSVs, summaries, collision positions, geometric
collision categories, fixed-grid coverage, category entropy, red-light proxy
violations, off-road/other-lane events, NPC-internal collisions, jerk, steering
change, constant-velocity TTC proxy, TTFC and bootstrap 95% confidence intervals.

The Town03 collision grid is frozen to x=[-110,-50), y=[-165,-100), with 5 m
cells. Change it only before any formal evaluation, then keep it identical for
all methods.

## Training-efficiency summary

```powershell
python scripts/analyze_signal_training_efficiency.py `
  --curve Direct-L2=logs/cleanrl_mappo/E2_direct_L2_seed1/metrics.csv `
  --curve Curriculum=logs/cleanrl_mappo/E3_curriculum_seed1/metrics.csv
```

The output reports normalized collision-rate curve AUC, first steps reaching
20/30/40%, final rate, accumulated update time and throughput. A threshold is
reported as null when it was not reached.

## Interpretation limits

- `red_light_motion_violation` is a reproducible proxy: red trigger-region
  occupancy with speed above 0.5 m/s. It is not a legal stop-line detector.
- CARLA 0.9.13 has no portable phase-clock offset setter. The sampled ±2 s value
  deterministically selects the initial signal pattern and is logged, after
  which CARLA resumes its normal cycle. Describe this as initial-phase
  randomization rather than an exact physical clock shift.
- Collision geometry uses final vehicle poses and is a geometric category, not
  a reconstructed physical contact manifold.
- The constant-velocity TTC is an evaluation proxy and is separate from the
  environment reward.
