from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenePreset:
    key: str
    env_id: str
    label: str


SCENE_PRESETS = {
    "tjunction2npc": ScenePreset(
        key="tjunction2npc",
        env_id="Town03I3C2_measure_continuous-v0",
        label="T-junction 2NPC",
    ),
    "tjunction2npc_swaproutes": ScenePreset(
        key="tjunction2npc_swaproutes",
        env_id="Town03I3C2_swaproutes_measure_continuous-v0",
        label="T-junction 2NPC (only NPC routes exchanged)",
    ),
    "tjunction2npc_car2assist": ScenePreset(
        key="tjunction2npc_car2assist",
        env_id="Town03I3C2_car2assist_measure_continuous-v0",
        label="T-junction 2NPC (car2 assist geometry)",
    ),
    "tjunction2npc_swapsym": ScenePreset(
        key="tjunction2npc_swapsym",
        env_id="Town03I3C2_swapsym_measure_continuous-v0",
        label="T-junction 2NPC (swapped NPC lane geometry)",
    ),
    "intersection2npc": ScenePreset(
        key="intersection2npc",
        env_id="Town03I4C2_measure_continuous-v0",
        label="4-way intersection 2NPC",
    ),
    "intersection2npc_signal": ScenePreset(
        key="intersection2npc_signal",
        env_id="Town03I4C2_signal_measure_continuous-v0",
        label="Signalized 4-way intersection 2NPC",
    ),
    "tjunction2npc_signal": ScenePreset(
        key="tjunction2npc_signal",
        env_id="Town03I3C2_signal_measure_continuous-v0",
        label="Signalized T-junction 2NPC",
    ),
    "intersection3npc": ScenePreset(
        key="intersection3npc",
        env_id="Town03I4C3_measure_continuous-v0",
        label="4-way intersection 3NPC",
    ),
    "roundabout2npc": ScenePreset(
        key="roundabout2npc",
        env_id="Town03Roundabout2NPC_measure_continuous-v0",
        label="Roundabout 2NPC",
    ),
}


def resolve_scene_preset(scene_key: str) -> ScenePreset:
    preset = SCENE_PRESETS.get(scene_key)
    if preset is None:
        raise ValueError(
            "Unknown SCRIPT_SCENE_KEY={!r}. Available presets: {}".format(
                scene_key,
                ", ".join(sorted(SCENE_PRESETS)),
            )
        )
    return preset
