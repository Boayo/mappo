"""Fixed-vehicle variants of the official two-NPC intersection environment."""

from macad_gym.envs.intersection.fourway_intersection.MAD_ARL_INTESECTION import (
    MADARLINTE2NPCTown03,
)


HETERO_BLUEPRINTS = {
    "ego": "vehicle.tesla.model3",
    "car2": "vehicle.carlamotors.carlacola",
    "car3": "vehicle.tesla.model3",
}


class MADARLINTE2NPCHeteroTown03(MADARLINTE2NPCTown03):
    """Stage-2 heterogeneous environment (`madarl` NPC reward)."""

    def __init__(self, stage=2):
        if stage != 2:
            raise ValueError("stage-1 uses MADARLINTE2NPCHeteroTown03Stage1")
        super(MADARLINTE2NPCHeteroTown03, self).__init__(
            vehicle_blueprints=HETERO_BLUEPRINTS,
            npc_reward_function="madarl",
        )
        self.stage = stage


class MADARLINTE2NPCHeteroTown03Stage1(MADARLINTE2NPCTown03):
    """Stage-1 heterogeneous environment (`corl2017` cooperative reward)."""

    def __init__(self, stage=1):
        if stage != 1:
            raise ValueError("stage-2 uses MADARLINTE2NPCHeteroTown03")
        super(MADARLINTE2NPCHeteroTown03Stage1, self).__init__(
            vehicle_blueprints=HETERO_BLUEPRINTS,
            npc_reward_function="corl2017",
        )
        self.stage = stage


__all__ = [
    "HETERO_BLUEPRINTS",
    "MADARLINTE2NPCHeteroTown03",
    "MADARLINTE2NPCHeteroTown03Stage1",
]
