# AMACollision CleanRL Layout

This repository now treats `src/cleanrl_mappo` as the active CleanRL training package.
`cleanrl_mappo.runtime` now owns the in-repo CARLA environment runtime used by the active training pipeline.

## Active package layout
- `src/cleanrl_mappo/core`: algorithm, model, routing, candidate generation, critic loading
- `src/cleanrl_mappo/integrations/macad`: MACAD env factory and adapter
- `src/cleanrl_mappo/cli`: training and evaluation entrypoints
- `src/cleanrl_mappo/utils`: checkpointing, metrics, and IO helpers

## Compatibility
The public package name stays `cleanrl_mappo`.
These commands remain the supported entrypoints from the repo root:
- `PYTHONPATH=src python -m cleanrl_mappo.cli.train`
- `PYTHONPATH=src python -m cleanrl_mappo.cli.evaluate`
- `PYTHONPATH=src python -m cleanrl_mappo.cli.validate_server_run`
- `PYTHONPATH=src python -m cleanrl_mappo.cli.dt_alignment --help`
- `PYTHONPATH=src python scripts/train_mappo.py`
- `PYTHONPATH=src python scripts/evaluate_mappo.py`

## Legacy material
Historical experiment outputs and non-source assets are being moved under `artifacts/legacy/`.
`research/offline_critic_pretrain` now holds the exported critic assets and shared dynamics helpers for the active MAPPO pipeline.
