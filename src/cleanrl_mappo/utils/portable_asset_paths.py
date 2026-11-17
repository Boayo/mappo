"""Resolve relocated evaluation resources without modifying saved checkpoints."""
from pathlib import Path, PurePosixPath, PureWindowsPath

RESOURCE_ROOTS = ("artifacts", "research", "logs", "configs")


def resolve_project_resource(value, repo_root=None):
    """Prefer this project's exact resource suffix over an old absolute file."""
    repo = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    text = str(value)
    candidate = Path(text).expanduser()
    absolute = (candidate.is_absolute() or PureWindowsPath(text).is_absolute()
                or PurePosixPath(text).is_absolute())
    if not absolute:
        return str((repo / candidate).resolve())
    parts = PurePosixPath(text.replace(chr(92), "/")).parts
    matches = set()
    for index, part in enumerate(parts):
        if part in RESOURCE_ROOTS:
            rebased = (repo / Path(*parts[index:])).resolve()
            try:
                rebased.relative_to(repo.resolve())
            except ValueError:
                continue
            if rebased.is_file():
                matches.add(rebased)
    if len(matches) > 1:
        raise ValueError("Ambiguous relocated resource: {} -> {}".format(text, sorted(map(str, matches))))
    if matches:
        return str(matches.pop())
    if absolute and candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("Resource not found: {}. Upload its matching artifacts/research/logs/configs file under {}.".format(text, repo))


def relocate_config_resources(saved, repo_root=None):
    """Return a copy; only resource locations change, never evaluation settings."""
    result = dict(saved)
    for key, value in saved.items():
        if isinstance(value, str) and value and (
            key.endswith(("_manifest", "_weights", "_meta"))
            or key == "resnet_pretrained_checkpoint"
        ):
            result[key] = resolve_project_resource(value, repo_root)
    return result
