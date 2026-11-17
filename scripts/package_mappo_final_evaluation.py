"""Build a portable upload archive for the three final MAPPO evaluations."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "outputs/upload" / ("mappo_eval_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".zip")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    selected = set()
    for folder in ("src", "scripts", "configs", "tools", "research"):
        for p in (ROOT / folder).rglob("*"):
            if not p.is_file() or p.is_symlink():
                continue
            if any(part in ("__pycache__", ".pytest_cache", ".ipynb_checkpoints") for part in p.parts):
                continue
            if p.suffix.lower() in (".pyc", ".pyo", ".lnk", ".jpg", ".jpeg", ".png", ".ipynb"):
                continue
            if p.name.endswith("_gg_log.csv"):
                continue
            selected.add(p)
    for relative in (
        "requirements.txt", "setup.py", "readme.md", "AGENTS.md",
        "docs/paper_research_memory.md", "docs/mappo_final_target_speed_rerun.md",
        "logs/cleanrl_mappo/intersection2npc-final/checkpoints/latest.pt",
        "logs/cleanrl_mappo/roundabout2npc-final/checkpoints/mappo_step_494080.pt",
        "logs/cleanrl_mappo/tjunction2npc-final/checkpoints/mappo_step_345600.pt",
        "artifacts/resnet_finetune/intersection2npc_resnet18_photoaug/best.pt",
        "artifacts/shared_ppo_v1/calibration/shared_ppo_no_dynamics_manifest_formal_executor_v8_calibrated.json",
        "artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json",
        "artifacts/shared_ppo_v1/shared_ppo_no_dynamics_formal_v2_seed1_20260727_220526/shared_ppo_step_2000000.pt",
        "artifacts/shared_ppo_v1/vehicle_split_8_2_4_v1.json",
        "logs/vehicle_dynamics/town03_default_calibration/calibrated_vehicle_dynamics.json",
    ):
        p = ROOT / relative
        if not p.is_file():
            raise FileNotFoundError(p)
        selected.add(p)
    for scene in ("intersection2npc", "roundabout2npc", "tjunction2npc"):
        selected.add(ROOT / "logs/cleanrl_mappo" / (scene + "-final") / "config (1).json")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for p in sorted(selected):
            relative = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            manifest.append({"path": relative, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            archive.writestr("mappo_eval/" + relative, data)
        archive.writestr("mappo_eval/UPLOAD_MANIFEST.json", json.dumps({
            "purpose": "three final MAPPO checkpoints, target-speed evaluation",
            "carla_server_included": False, "files": manifest,
        }, ensure_ascii=False, indent=2))
    print(json.dumps({"archive": str(output), "files": len(manifest),
                      "archive_MiB": round(output.stat().st_size / 1024**2, 2),
                      "source_MiB": round(sum(f["bytes"] for f in manifest) / 1024**2, 2)}, indent=2))


if __name__ == "__main__":
    main()
