# Archived dynamics-generalization branch

Vehicle generalization and the unified offline critic are not part of the
frozen signal-curriculum paper protocol.  The implementation remains available
for later work, but formal experiments must not collect new-vehicle datasets or
select `offline_critic_mode=unified`.

The current paper uses only the original Tesla Model 3 and CarlaCola agents with
the existing per-vehicle critics.  See `signal_curriculum_experiments.md`.
