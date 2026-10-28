# Validation checklist

Run these checks on the server before accepting a seed as a formal result.

1. Reset `MADARLINTE2NPCHeteroTown03-v0` ten times and record the blueprint
   IDs for `ego`, `car2`, and `car3`. They must be
   `vehicle.tesla.model3`, `vehicle.carlamotors.carlacola`, and
   `vehicle.tesla.model3` respectively.
2. Reset the original `MADARLINTE2NPCTown03-v0` ten times. Its random pool and
   Lincoln ego behavior must be unchanged.
3. Inspect the local worker policy map after trainer construction. `car2` and
   `car3` must both exist, be in `policies_to_train`, and be different policy
   objects.
4. Stage 1 logs must identify `corl2017`; stage 2 logs must identify `madarl` and
   include the stage-1 checkpoint path. The first stage-2 result must have a
   cumulative `timesteps_total` no smaller than the stage-1 final result.
5. The training JSONL must contain `timesteps_total`,
   `agent_timesteps_total` (when supplied by the installed RLlib),
   `training_iteration`, and `episodes_total` for every iteration.
6. The saved milestone metadata must report the actual counter used to stop or
   save. Do not infer an environment-step budget from `training_iteration`.

7. For the collision-accounting smoke test, force one NPC-ego collision, one
   NPC-NPC collision, and one static-object collision in isolated episodes.
   Only the NPC-ego episode may set `valid_collision=1`; the NPC-NPC episode
   may set `npc_npc_collision=1`, and the static-object episode must leave both
   flags at zero.
8. Run the evaluator against each accepted checkpoint with the fixed manifest.
   The output CSV must contain exactly 500 data rows, with 100 rows for each
   target speed (4, 5, 6, 7, and 8 m/s). Verify `dt_seconds`, `ttfc_seconds`,
   `cr_at_2p5s`, and `cr_at_5s` before aggregating results.
9. Confirm that LDE is computed on the common 0.1-second resampling grid and
   is truncated at the earliest of valid collision, goal, or the five-second
   evaluation window.

The formal run uses one fixed training seed (`1`). Consequently, report paired
uncertainty over the 500 evaluation cases, but do not report variance across
training seeds. The checklist deliberately does not claim that the old checkpoint is valid
for Tesla/CarlaCola/Tesla; it is only a diagnostic artifact.
