# Town03 shared-PPO formal assets v1

These assets are deliberately generated in protocol order. A later stage
refuses to run when the SHA-256 values from an earlier stage do not match.

1. Run `scripts/build_shared_ppo_route_bank.py` against CARLA 0.9.13 Town03.
   It writes `town03_route_bank_v1.json`, `town03_route_anchors_v1.json`, and
   the visual/live acceptance report under `artifacts/shared_ppo_v1/`.
2. Run `scripts/calibrate_vehicle_dynamics.py`. It calibrates the frozen
   14-blueprint pool and writes the strict v3 manifest plus raw repeat traces.
3. Run `scripts/freeze_shared_ppo_vehicle_split.py`. The deterministic
   algorithm writes the frozen 8/2/4 split and binds it to the route and
   dynamics hashes.
4. Run `scripts/train_shared_waypoint_ppo.py` in its default `pilot` mode for
   200k decision steps. After accepting the pilot, change `SCRIPT_MODE` to
   `formal` and run the fixed 2M-step shared PPO experiment.
5. Run `scripts/collect_shared_ppo_behavior_validation.py`. Right-click mode
   automatically selects the newest complete formal checkpoint. The v8
   collector freezes each initial 96-point candidate, replays its first 80
   physics ticks with the same `select_routeaware_controls()` entry point used
   by MAPPO, and discards BehaviorAgent PID output. The Critic reads the
   per-tick predicted speed profile from `candidate_states[...,3]`, while the
   executor retains its scalar target-speed setpoint. It writes
   `behavior_route_only_validation_formal_executor_v8.csv` with exactly 2,520
   paired candidate rows. Each fresh replay actor first registers its
   drivetrain for 20 physics ticks with the calibrated launch throttle; this
   prevents CARLA's chassis-only `set_target_velocity()` state from collapsing
   on the first formal-control tick. The 56-row nominal/no-perturbation
   center-candidate preflight now checks only data integrity, finite features,
   hashes, candidate length, and first-tick state restoration. Candidate
   performance never stops the full collection.
   During the full collection, the CSV is atomically updated after every 10
   complete paired groups (50 rows) by default. A rerun with the same output
   resumes from complete groups already on disk; at most the last unflushed
   batch is repeated after interruption. Use `--flush-every-groups N` to
   change the interval, or `--restart` only when intentionally discarding the
   existing v8 CSV.
   The primary validation target is the two-second realized tracking return
   sampled at the same `3,7,...,79` indices used by the shared-PPO Critic.
   The v8 CSV additionally records waypoint hit rates at 1.0, 1.5, and 2.0 m,
   the non-catastrophic rate, mean tracking error, and route progress. The
   legacy 1.5 m maximum-error label is retained for comparability, while the
   continuous and hit-rate metrics are the primary descriptive evaluation.
6. Run `scripts/calibrate_shared_ppo_critic.py`. In right-click mode it
   automatically matches the validation CSV's `checkpoint_sha256` to the
   corresponding formal shared-PPO manifest. `SCRIPT_MANIFEST` remains an
   optional override when the training run is stored outside the default
   artifacts directory.
   Calibration uses complete five-candidate groups whose center target speed
   lies in 1--4 m/s. Router acceptance depends on within-group
   value/realized-return ranking. The calibrated manifest normalizes the value
   and uses it as a continuous Router score, matching the legacy Critic
   semantics; shared-PPO mode does not apply an absolute `V_min` mask by
   default. The diagnostic low-value threshold and bottom-1 removal metrics are
   still reported for separate ablations, but neither can block manifest
   generation or silently remove candidates in the main method. An absolute
   score gate is only enabled by the explicit `--route-score-gate-enabled`
   option. Critic-top-1 performance and the old 80% progress gate also remain
   diagnostics rather than deployment requirements.

The route bank, dynamics values, frozen split, and validation CSV cannot be
pre-populated without a live CARLA 0.9.13 run and the trained PPO checkpoint.
The checked-in vehicle pool and CSV schema are the immutable inputs for those
runs.
