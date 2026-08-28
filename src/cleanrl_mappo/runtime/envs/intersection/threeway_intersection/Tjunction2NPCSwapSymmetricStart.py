#continuous action, use-lstm, ppo, shared-layer fixed-delta-tick
#!/usr/bin/env python

from cleanrl_mappo.runtime.carla.multi_env import MultiCarlaEnv
from cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPC import build_tjunction2npc_configs


class TJunction2NPCSwapSymmetricStart(MultiCarlaEnv):
    """T-junction variant that swaps car2/car3 onto the other's original lane geometry."""

    def __init__(self):
        self.configs = build_tjunction2npc_configs("SSUI3C_TOWN3_SWAP_SYMMETRIC_START")
        super(TJunction2NPCSwapSymmetricStart, self).__init__(self.configs)
