"""Independent recurrent parameter-sharing MAPPO baseline.

The package deliberately reuses only the public CARLA adapter, observation
encoders, and utility layers from :mod:`cleanrl_mappo`.  It does not import the
route candidate generator, Router, or offline feasibility critic.
"""

from .config import ALGORITHM_NAME, ARCHITECTURE_VERSION, RPSMAPPOConfig
from .networks import RPSMAPPOPolicy

__all__ = [
    "ALGORITHM_NAME",
    "ARCHITECTURE_VERSION",
    "RPSMAPPOConfig",
    "RPSMAPPOPolicy",
]
