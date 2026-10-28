"""Install only additive baseline files; verify released src files stay unchanged."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
FILES = ["train_amacollision_baseline.py", "evaluate_amacollision_baseline.py",
         "check_amacollision_baseline.py", "README_BASELINE_ADAPTATION.md", "carla_headless_baseline.sh",
         "carla_windowed_baseline.sh"]


def source_hashes(target):
    return {str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (target/"src").rglob("*.py")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",required=True)
    args=parser.parse_args()
    target=Path(args.target).resolve()
    marker=target/"src/macad_gym/agents/train/Tjunction_ppo_train.py"
    if not marker.is_file():
        raise ValueError("Target is not an AMACollision checkout: %s"%target)
    before=source_hashes(target)
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    files=list(FILES)+[str(p.relative_to(ROOT)) for p in (ROOT/"amacollision_baseline").glob("*") if p.is_file() and p.suffix in (".py",".json")]
    for relative in files:
        source=ROOT/relative;destination=target/relative
        if source.resolve()==destination.resolve():
            continue
        if destination.exists() and destination.read_bytes()!=source.read_bytes():
            backup=target/"baseline_adapter_backups"/stamp/relative
            backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(str(destination),str(backup))
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(str(source),str(destination))
    after=source_hashes(target)
    if before!=after:
        raise RuntimeError("Released src changed unexpectedly")
    record={"installed_at":stamp,"target":str(target),"installed_files":files,
            "released_src_unchanged":True,"released_src_hashes":before}
    (target/"baseline_adapter_installation.json").write_text(json.dumps(record,indent=2,sort_keys=True),encoding="utf-8")
    print("Installed %d adapter files into %s; all %d released Python source files unchanged"%(len(files),target,len(before)))


if __name__=="__main__":
    main()
