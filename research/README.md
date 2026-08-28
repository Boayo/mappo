# Research Assets

This directory holds experiment-side assets that are not part of the active
`cleanrl_mappo` runtime path.

- `offline_critic_pretrain/`: exported critic assets, shared phase-2 helpers,
  and supporting scripts used by the current MAPPO pipeline.
- `legacy_macad_agents/`: archived training, inference, RLlib, and imitation
  learning code from the older `macad_gym.agents` stack.

The active training/evaluation entrypoints live under:

- `scripts/`
- `src/cleanrl_mappo/`
- `src/macad_gym/`
