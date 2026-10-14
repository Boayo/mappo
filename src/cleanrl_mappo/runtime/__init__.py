import logging
import os
from pathlib import Path

from gym.envs.registration import register, registry

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "yes please"
LOG_DIR = os.path.join(os.getcwd(), "logs")
if not os.path.isdir(LOG_DIR):
    os.mkdir(LOG_DIR)

logging.basicConfig(filename=os.path.join(LOG_DIR, "cleanrl-runtime.log"), level=logging.DEBUG)

_RUNTIME_DIR = Path(__file__).resolve().parent
_PYTHON_API_DIR = _RUNTIME_DIR / "carla" / "PythonAPI"

# Declare only the envs used by the active CleanRL MAPPO pipeline.
_AVAILABLE_ENVS = {
    "Town03I3C2_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I3C2_measure_continuous",
        "description": "Observable 3 way intersection with 2 NPCs in Town03, continuous action",
    },
    "Town03I3C2_swaproutes_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I3C2_swaproutes_measure_continuous",
        "description": "Current T-junction geometry with only NPC start/end routes exchanged",
    },
    "Town03I3C2_car2assist_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I3C2_car2assist_measure_continuous",
        "description": "Observable 3 way intersection with 2 NPCs in Town03, car2 assist geometry",
    },
    "Town03I3C2_swapsym_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I3C2_swapsym_measure_continuous",
        "description": "Observable 3 way intersection with 2 NPCs in Town03, swapped NPC lane geometry",
    },
    "Town03I4C2_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I4C2_measure_continuous",
        "description": "Observable 4 way intersection with 2 NPCs in Town03, continuous action",
    },
    "Town03I4C2_signal_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I4C2_signal_measure_continuous",
        "description": "Signalized 4-way intersection with 2 NPCs in Town03",
    },
    "Town03I3C2_signal_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I3C2_signal_measure_continuous",
        "description": "Signalized T-junction with 2 NPCs in Town03",
    },
    "Town03I4C3_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03I4C3_measure_continuous",
        "description": "Observable 4 way intersection with 3 NPCs in Town03, continuous action",
    },
    "Town03Roundabout2NPC_measure_continuous-v0": {
        "entry_point": "cleanrl_mappo.runtime.envs:Town03Roundabout2NPC_measure_continuous",
        "description": "Observable roundabout with 2 NPCs in Town03, continuous action",
    },
}

for env_id, val in _AVAILABLE_ENVS.items():
    registered_specs = getattr(registry, "env_specs", registry)
    if env_id not in registered_specs:
        register(id=env_id, entry_point=val["entry_point"])


def list_available_envs():
    print("Environment-ID: Short-description")
    import pprint

    pprint.pprint({env_id: val["description"] for env_id, val in _AVAILABLE_ENVS.items()})
