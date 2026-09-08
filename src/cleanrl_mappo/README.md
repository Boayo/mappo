# CleanRL MAPPO T-junction

`cleanrl_mappo` is the active CleanRL implementation in this repository.
It keeps the public import surface stable while the internals are split by responsibility.

## Package structure
- `core/`: config, buffer, feature extraction, networks, candidate generation, routing, exported critic loader
- `integrations/`: backend protocol, backend registry, and optional env integrations
- `integrations/macad/`: backend wrapper and compatibility adapter over the in-repo runtime
- `cli/`: `train` and `evaluate` entrypoints
- `utils/`: checkpointing, metrics, and IO helpers

## Supported entrypoints
Run from the repo root with `PYTHONPATH=src`:
- `python -m cleanrl_mappo.cli.train`
- `python -m cleanrl_mappo.cli.evaluate`
- `python -m cleanrl_mappo.cli.dt_alignment --help`
- `python -m cleanrl_mappo.cli.check_3090_env --help`
- `python -m cleanrl_mappo.cli.validate_server_run --help`
- `python scripts/train_mappo.py`
- `python scripts/evaluate_mappo.py`

## Notes
- The training core now uses the in-package `cleanrl_mappo.runtime` runtime layer directly.
- The main MAPPO actor and centralized critic are recurrent by default. Each
  visual/state fusion vector is passed through a single-layer 64-unit LSTM,
  matching the placement used by AMACollision after its observation encoder.
  Rollouts retain `(h, c)` across environment steps, reset state at episode or
  agent boundaries, and train on contiguous 32-step sequences.
- `MACADAdapter` is backend-agnostic; `TJunctionAdapter` remains as a compatibility alias and still supports `env_factory` injection for tests.
- `cleanrl_mappo.integrations.register_env_backend(env_id, factory)` lets you bind an existing `env_id` to a custom backend without changing the CLI or checkpoint format.
- `research/offline_critic_pretrain` remains the source of exported critic assets and shared dynamics constants.
- `dt_alignment` samples real rollout steps from a checkpoint, then compares routing outputs under the online candidate dt and a reference dt. It writes `dt_alignment_rows.csv` and `dt_alignment_summary.json`.

## Server migration flow
- Use command-line entrypoints on a second machine. The right-click convenience wrappers live in `scripts/train_mappo.py` and `scripts/evaluate_mappo.py`.
- The fresh server training path is:
  - `advrs_hybrid`
  - `resnet18_frozen`
  - `frame_stack=3`
- The repo includes helper scripts for the server workflow:
  - `bash tools/setup_cleanrl_mappo_server.sh`
  - `source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh`
  - `bash tools/warm_resnet18_cache.sh`
  - `bash tools/smoke_test_cleanrl_mappo_server.sh`
  - `bash tools/run_cleanrl_mappo_server_fresh.sh`
- After the first checkpoint is produced, validate the run with:
  - `PYTHONPATH=src python -m cleanrl_mappo.cli.validate_server_run`
- `check_3090_env` remains the preflight for legacy resume-style workflows.
- Do not use the historical `logs/cleanrl_mappo/tjunction2npc_advrs_hybrid_mappo_20260405_231153/checkpoints/latest.pt` checkpoint as the ResNet migration source; it is an older `scratch_cnn` run.
