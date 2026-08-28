from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.core.pretrained_feature_extractor import PretrainedImageFeatureExtractor  # noqa: E402


FUTURE_OFFSETS = (4, 8, 16)
PHOTO_AUGMENTATION_VERSION = "photo_v1"


def _coin(probability: float) -> bool:
    return bool(torch.rand((), dtype=torch.float32).item() < probability)


def _uniform(low: float, high: float) -> float:
    return float(torch.empty((), dtype=torch.float32).uniform_(low, high).item())


def _adjust_hue_rgb(frames: torch.Tensor, hue_shift: float) -> torch.Tensor:
    """Apply one hue shift to a [N, 3, H, W] tensor in [0, 1]."""
    red, green, blue = frames[:, 0], frames[:, 1], frames[:, 2]
    max_value, max_index = frames.max(dim=1)
    min_value = frames.min(dim=1).values
    delta = max_value - min_value
    safe_delta = delta.clamp_min(1e-6)
    hue = torch.zeros_like(max_value)
    valid = delta > 1e-6
    red_max = (max_index == 0) & valid
    green_max = (max_index == 1) & valid
    blue_max = (max_index == 2) & valid
    hue = torch.where(red_max, torch.remainder((green - blue) / safe_delta, 6.0), hue)
    hue = torch.where(green_max, (blue - red) / safe_delta + 2.0, hue)
    hue = torch.where(blue_max, (red - green) / safe_delta + 4.0, hue)
    hue = torch.remainder(hue / 6.0 + hue_shift, 1.0)
    saturation = torch.where(max_value > 1e-6, delta / max_value.clamp_min(1e-6), torch.zeros_like(delta))
    value = max_value
    chroma = value * saturation
    hue_sector = hue * 6.0
    x = chroma * (1.0 - torch.abs(torch.remainder(hue_sector, 2.0) - 1.0))
    zeros = torch.zeros_like(chroma)
    sector = torch.floor(hue_sector).long() % 6
    out_r = torch.where(sector == 0, chroma, torch.where(sector == 1, x, torch.where(sector == 2, zeros, torch.where(sector == 3, zeros, torch.where(sector == 4, x, chroma)))))
    out_g = torch.where(sector == 0, x, torch.where(sector == 1, chroma, torch.where(sector == 2, chroma, torch.where(sector == 3, x, torch.where(sector == 4, zeros, zeros)))))
    out_b = torch.where(sector == 0, zeros, torch.where(sector == 1, zeros, torch.where(sector == 2, x, torch.where(sector == 3, chroma, torch.where(sector == 4, chroma, x)))))
    minimum = value - chroma
    return torch.stack((out_r + minimum, out_g + minimum, out_b + minimum), dim=1)


def _apply_photo_augmentation(image: torch.Tensor) -> torch.Tensor:
    """Apply label-preserving photometric augmentation to a 3-frame stack.

    The same random operation and parameters are used for all three frames so
    temporal cues remain consistent. Geometry is never changed.
    """
    if image.ndim != 3 or image.shape[0] % 3 != 0:
        return image
    frames = image.reshape(-1, 3, image.shape[-2], image.shape[-1]).clamp(0.0, 1.0)

    if _coin(0.80):
        frames = frames * _uniform(0.75, 1.25)
    if _coin(0.80):
        factor = _uniform(0.80, 1.20)
        mean = frames.mean(dim=(1, 2, 3), keepdim=True)
        frames = (frames - mean) * factor + mean
    if _coin(0.40):
        factor = _uniform(0.80, 1.20)
        luminance = (frames[:, 0:1] * 0.299 + frames[:, 1:2] * 0.587 + frames[:, 2:3] * 0.114)
        frames = luminance + (frames - luminance) * factor
    if _coin(0.20):
        frames = _adjust_hue_rgb(frames, _uniform(-0.03, 0.03))
    if _coin(0.30):
        frames = frames.clamp(0.0, 1.0).pow(_uniform(0.85, 1.15))
    if _coin(0.10):
        luminance = (frames[:, 0:1] * 0.299 + frames[:, 1:2] * 0.587 + frames[:, 2:3] * 0.114)
        frames = luminance.expand_as(frames)
    if _coin(0.15):
        frames = nn.functional.avg_pool2d(frames, kernel_size=3, stride=1, padding=1)
    if _coin(0.20):
        frames = frames + torch.randn_like(frames) * _uniform(0.0, 0.02)
    return frames.clamp(0.0, 1.0).reshape_as(image)


class ResNetFinetuneDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str, augmentation: str = "none") -> None:
        if augmentation not in ("none", "photo"):
            raise ValueError("augmentation must be 'none' or 'photo'")
        self.dataset_dir = dataset_dir
        self.split = split
        self.augmentation = augmentation
        with open(dataset_dir / "manifest.json", "r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        episode_ids = set(int(value) for value in self.manifest["splits"][split])
        episodes = [row for row in self.manifest["episodes"] if int(row["episode_id"]) in episode_ids]
        self.episodes: List[Dict[str, object]] = []
        self.index: List[Tuple[int, int, int]] = []
        self._cache_episode_idx: Optional[int] = None
        self._cache_payload: Optional[Dict[str, np.ndarray]] = None
        for episode_idx, row in enumerate(episodes):
            path = dataset_dir / str(row["path"])
            with np.load(path) as payload:
                steps = int(payload["images"].shape[0])
                num_agents = int(payload["images"].shape[1])
            self.episodes.append({"path": path, "steps": steps, "num_agents": num_agents})
            for step in range(steps):
                for agent_idx in range(num_agents):
                    self.index.append((episode_idx, step, agent_idx))

    def __len__(self) -> int:
        return len(self.index)

    def _load_episode(self, episode_idx: int) -> Dict[str, np.ndarray]:
        if self._cache_episode_idx != episode_idx:
            path = Path(self.episodes[episode_idx]["path"])
            with np.load(path) as payload:
                # These are the only arrays consumed by __getitem__.  Avoid
                # decompressing the actor/critic observations that are stored
                # for downstream MAPPO but unused during visual pre-training.
                self._cache_payload = {
                    key: payload[key]
                    for key in ("images", "relative_state", "states", "env_control")
                }
            self._cache_episode_idx = episode_idx
        assert self._cache_payload is not None
        return self._cache_payload

    @staticmethod
    def _future_relative_positions(states: np.ndarray, step: int, agent_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        labels = np.zeros((len(FUTURE_OFFSETS), 2), dtype=np.float32)
        mask = np.zeros((len(FUTURE_OFFSETS),), dtype=np.float32)
        for horizon_idx, offset in enumerate(FUTURE_OFFSETS):
            future_step = step + offset
            if future_step >= states.shape[0]:
                continue
            rel = _local_relative_state(states[future_step])[agent_idx]
            labels[horizon_idx] = rel[:2]
            mask[horizon_idx] = 1.0
        return labels.reshape(-1), mask

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        episode_idx, step, agent_idx = self.index[item]
        payload = self._load_episode(episode_idx)
        image = payload["images"][step, agent_idx].astype(np.float32) * (1.0 / 255.0)
        image_tensor = torch.from_numpy(image)
        if self.augmentation == "photo":
            image_tensor = _apply_photo_augmentation(image_tensor)
        rel_state = payload["relative_state"][step, agent_idx].astype(np.float32)
        future_pos, future_mask = self._future_relative_positions(payload["states"], step, agent_idx)
        control = payload["env_control"][step, agent_idx].astype(np.float32)
        return {
            "image": image_tensor,
            "relative_state": torch.from_numpy(rel_state),
            "future_pos": torch.from_numpy(future_pos),
            "future_mask": torch.from_numpy(future_mask),
            "control": torch.from_numpy(control),
        }


class EpisodeGroupedRandomSampler(Sampler[int]):
    """Shuffle episodes and samples within each episode without cache thrashing."""

    def __init__(self, dataset: ResNetFinetuneDataset, seed: int) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.indices_by_episode: List[np.ndarray] = []
        for episode_idx in range(len(dataset.episodes)):
            indices = [
                item_idx
                for item_idx, (item_episode_idx, _, _) in enumerate(dataset.index)
                if item_episode_idx == episode_idx
            ]
            self.indices_by_episode.append(np.asarray(indices, dtype=np.int64))

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for episode_idx in rng.permutation(len(self.indices_by_episode)):
            indices = self.indices_by_episode[int(episode_idx)].copy()
            rng.shuffle(indices)
            yield from (int(index) for index in indices)

    def __len__(self) -> int:
        return len(self.dataset)


def _local_relative_state(states: np.ndarray) -> np.ndarray:
    result = np.zeros((states.shape[0], 4), dtype=np.float32)
    for idx in range(states.shape[0]):
        other_idx = 1 - idx
        x, y, yaw, speed = [float(v) for v in states[idx]]
        ox, oy, oyaw, ospeed = [float(v) for v in states[other_idx]]
        dx = ox - x
        dy = oy - y
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        dx_local = dx * cos_yaw + dy * sin_yaw
        dy_local = -dx * sin_yaw + dy * cos_yaw
        yaw_diff = np.arctan2(np.sin(oyaw - yaw), np.cos(oyaw - yaw))
        result[idx] = np.asarray([dx_local / 50.0, dy_local / 50.0, (ospeed - speed) / 10.0, yaw_diff / np.pi])
    return result


class ResNetAuxModel(nn.Module):
    def __init__(self, image_channels: int = 9, feature_dim: int = 256) -> None:
        super().__init__()
        self.image_encoder = PretrainedImageFeatureExtractor(
            image_channels,
            feature_dim,
            freeze_backbone=True,
            resize_height=128,
            resize_width=320,
            freeze_batchnorm=True,
        )
        self.relative_head = nn.Linear(feature_dim, 4)
        self.future_head = nn.Linear(feature_dim, len(FUTURE_OFFSETS) * 2)
        self.control_head = nn.Linear(feature_dim, 2)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.image_encoder(images)
        return {
            "relative_state": self.relative_head(features),
            "future_pos": self.future_head(features),
            "control": self.control_head(features),
        }


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.repeat_interleave(2, dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * mask).sum() / denom


def _run_epoch(
    model: ResNetAuxModel,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_count = 0
    for batch in loader:
        images = batch["image"].to(device=device, dtype=torch.float32)
        relative_state = batch["relative_state"].to(device=device, dtype=torch.float32)
        future_pos = batch["future_pos"].to(device=device, dtype=torch.float32)
        future_mask = batch["future_mask"].to(device=device, dtype=torch.float32)
        control = batch["control"].to(device=device, dtype=torch.float32)
        with torch.set_grad_enabled(is_train):
            pred = model(images)
            loss_rel = nn.functional.mse_loss(pred["relative_state"], relative_state)
            loss_future = _masked_mse(pred["future_pos"], future_pos, future_mask)
            loss_control = nn.functional.mse_loss(pred["control"], control)
            loss = loss_rel + loss_future + 0.5 * loss_control
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += float(loss.detach().item()) * int(images.shape[0])
        total_count += int(images.shape[0])
    return total_loss / max(total_count, 1)


def _make_optimizer(model: ResNetAuxModel, *, layer4_lr: float, head_lr: float) -> torch.optim.Optimizer:
    layer4_params = list(model.image_encoder.backbone[7].parameters())
    layer4_ids = {id(param) for param in layer4_params}
    head_params = [param for param in model.parameters() if id(param) not in layer4_ids and param.requires_grad]
    return torch.optim.Adam(
        [
            {"params": head_params, "lr": head_lr},
            {"params": layer4_params, "lr": layer4_lr},
        ],
        eps=1e-5,
    )


def train(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(dataset_dir / "manifest.json", "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    image_channels = int(manifest["image_shape_chw"][0])
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    augmentation = str(args.augmentation)
    train_set = ResNetFinetuneDataset(dataset_dir, "train", augmentation=augmentation)
    # Validation and test examples are always clean; augmentation is train-only.
    val_set = ResNetFinetuneDataset(dataset_dir, "val", augmentation="none")
    train_sampler = EpisodeGroupedRandomSampler(train_set, seed=int(args.seed))
    loader_kwargs = {
        "batch_size": int(args.batch_size),
        "num_workers": 0,
        "drop_last": False,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_set, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    print(
        "dataset: train_samples={0}, val_samples={1}, train_episodes={2}, augmentation={3}; "
        "loading one compressed episode at a time".format(
            len(train_set), len(val_set), len(train_set.episodes), augmentation
        )
    )
    model = ResNetAuxModel(image_channels=image_channels, feature_dim=int(args.feature_dim)).to(device)
    best_val = float("inf")
    history = []

    model.image_encoder.set_trainable_scope("frozen")
    optimizer = torch.optim.Adam(
        [param for param in model.parameters() if param.requires_grad],
        lr=float(args.head_lr),
        eps=1e-5,
    )
    for epoch in range(1, int(args.head_epochs) + 1):
        train_loss = _run_epoch(model, train_loader, optimizer, device)
        val_loss = _run_epoch(model, val_loader, None, device)
        history.append({"stage": "head", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"stage=head epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            _save_checkpoint(model, output_dir, manifest, history, best_val, augmentation=augmentation)

    model.image_encoder.set_trainable_scope("layer4")
    optimizer = _make_optimizer(model, layer4_lr=float(args.layer4_lr), head_lr=float(args.head_lr))
    for epoch in range(1, int(args.layer4_epochs) + 1):
        train_loss = _run_epoch(model, train_loader, optimizer, device)
        val_loss = _run_epoch(model, val_loader, None, device)
        history.append({"stage": "layer4", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"stage=layer4 epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            _save_checkpoint(model, output_dir, manifest, history, best_val, augmentation=augmentation)
    _save_checkpoint(model, output_dir, manifest, history, best_val, augmentation=augmentation, name="last.pt")


def _save_checkpoint(
    model: ResNetAuxModel,
    output_dir: Path,
    dataset_manifest: Dict[str, object],
    history: List[Dict[str, float]],
    best_val: float,
    *,
    augmentation: str = "none",
    name: str = "best.pt",
) -> None:
    payload = {
        "image_encoder": model.image_encoder.state_dict(),
        "backbone": model.image_encoder.backbone.state_dict(),
        "proj": model.image_encoder.proj.state_dict(),
        "best_val_loss": float(best_val),
        "augmentation": augmentation,
        "augmentation_version": PHOTO_AUGMENTATION_VERSION if augmentation == "photo" else None,
        "history": list(history),
        "dataset": {
            "scene": dataset_manifest.get("scene"),
            "env_id": dataset_manifest.get("env_id"),
            "curriculum": dataset_manifest.get("curriculum"),
            "image_shape_chw": dataset_manifest.get("image_shape_chw"),
        },
        "future_offsets": FUTURE_OFFSETS,
    }
    torch.save(payload, output_dir / name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline fine-tune ImageNet ResNet18 on intersection2npc RGB rollouts.")
    parser.add_argument("--dataset-dir", type=str, default="artifacts/resnet_finetune/intersection2npc_dataset")
    parser.add_argument("--output-dir", type=str, default="artifacts/resnet_finetune/intersection2npc_resnet18")
    parser.add_argument(
        "--augmentation",
        choices=("none", "photo"),
        default="none",
        help="train-only augmentation; 'none' is A2-raw and 'photo' is A2-photo",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--layer4-epochs", type=int, default=25)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--layer4-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cuda", dest="cuda", action="store_true")
    parser.add_argument("--no-cuda", dest="cuda", action="store_false")
    parser.set_defaults(cuda=True)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
