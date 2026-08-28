#continuous action, use-lstm, ppo, shared-layer fixed-delta-tick
#!/usr/bin/env python

from cleanrl_mappo.runtime.carla.multi_env import MultiCarlaEnv
from cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPC import build_tjunction2npc_configs


class TJunction2NPCCar2Assist(MultiCarlaEnv):
    """T-junction variant that gives car2 an earlier support window."""

    def __init__(self):
        self.configs = build_tjunction2npc_configs("SSUI3C_TOWN3_CAR2_ASSIST")
        super(TJunction2NPCCar2Assist, self).__init__(self.configs)
