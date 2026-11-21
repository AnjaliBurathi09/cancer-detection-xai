"""Train a lightweight ROI segmentation baseline on nodule-centred CT patches.

This is a segmentation-refinement experiment: patch centres come from the
reference masks, so it must not be described as full-scan nodule detection.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from train_baseline import TinyUNet, split_cases


class PatchDataset(Dataset):
    def __init__(self, records: list[tuple[torch.Tensor, torch.Tensor]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.records[index]


def crop(array: np.ndarray, center_y: int, center_x: int, size: int) -> np.ndarray:
    """Return a fixed-size 2D crop, padding outside image boundaries."""
    half = size // 2
    padding = half + 1
    padded = np.pad(array, ((padding, padding), (padding, padding)), mode="constant")
    y, x = center_y + padding, center_x + padding
    return padded[y - half:y - half + size, x - half:x - half + size]


def tensor_pair(image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    image = (np.clip(image, -1000, 400).astype(np.float32) + 1000) / 1400
    return torch.from_numpy(image[None]), torch.from_numpy(mask.astype(np.float32)[None])


def make_roi_records(data_dir: Path, case_ids: tuple[str, ...], patch_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build positive nodule-centred patches and a matching number of negatives."""
    records: list[tuple[torch.Tensor, torch.Tensor]] = []
    rng = np.random.default_rng(7)
    for case_id in case_ids:
        archive = np.load(data_dir / f"{case_id}.npz")
        volume = archive["ct_hu"]
        nodule_masks = archive["nodule_masks"]
        whole_target = archive["consensus_mask"]
        positive_count = 0
        for nodule_mask in nodule_masks:
            positive_slices = np.flatnonzero(nodule_mask.reshape(nodule_mask.shape[0], -1).any(axis=1))
            for slice_index in positive_slices:
                target = nodule_mask[slice_index]
                ys, xs = np.where(target > 0)
                center_y = int(round((ys.min() + ys.max()) / 2))
                center_x = int(round((xs.min() + xs.max()) / 2))
                records.append(tensor_pair(crop(volume[slice_index], center_y, center_x, patch_size), crop(target, center_y, center_x, patch_size)))
                positive_count += 1
        negative_slices = np.flatnonzero(~whole_target.reshape(whole_target.shape[0], -1).any(axis=1))
        negative_count = min(positive_count, len(negative_slices))
        if negative_count:
            for slice_index in rng.choice(negative_slices, size=negative_count, replace=False):
                center_y = int(rng.integers(patch_size // 2, volume.shape[1] - patch_size // 2))
                center_x = int(rng.integers(patch_size // 2, volume.shape[2] - patch_size // 2))
                records.append(tensor_pair(crop(volume[slice_index], center_y, center_x, patch_size), np.zeros((patch_size, patch_size), dtype=np.uint8)))
        print(f"{case_id}: {positive_count} positive + {negative_count} negative patches")
    return records


def loss_fn(logits: torch.Tensor, target: torch.Tensor, positive_weight: float) -> torch.Tensor:
    weight = torch.tensor(positive_weight, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    probabilities = torch.sigmoid(logits)
    dice_loss = 1 - (2 * (probabilities * target).sum(dim=(1, 2, 3)) + 1) / (
        probabilities.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1
    )
    return bce + dice_loss.mean()


@torch.no_grad()
def dice_score(model: TinyUNet, loader: DataLoader) -> float:
    model.eval()
    intersection = predicted_pixels = target_pixels = 0
    for image, target in loader:
        prediction = torch.sigmoid(model(image)) >= 0.5
        target = target.bool()
        intersection += (prediction & target).sum().item()
        predicted_pixels += prediction.sum().item()
        target_pixels += target.sum().item()
    denominator = predicted_pixels + target_pixels
    return (2 * intersection / denominator) if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--positive-weight", type=float, default=20.0)
    parser.add_argument("--batch-size", type=int, default=2, help="Lower values reduce memory and CPU load")
    parser.add_argument("--threads", type=int, default=2, help="Limit PyTorch CPU threads")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    train_cases, validation_cases, test_cases = split_cases(args.data_dir)
    train_records = make_roi_records(args.data_dir, train_cases, args.patch_size)
    validation_records = make_roi_records(args.data_dir, validation_cases, args.patch_size)
    train_loader = DataLoader(PatchDataset(train_records), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(PatchDataset(validation_records), batch_size=args.batch_size)
    model = TinyUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_dice = -1.0
    output = Path("models/tiny_unet_roi.pt")
    output.parent.mkdir(exist_ok=True)

    print("ROI segmentation only — reference masks provide patch centres.")
    print(f"Low-resource settings — batch size: {args.batch_size}, CPU threads: {args.threads}")
    print(f"Patient split — train: {len(train_cases)}, validation: {len(validation_cases)}, held-out test: {len(test_cases)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for image, target in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(image), target, args.positive_weight)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        validation_dice = dice_score(model, validation_loader)
        print(f"Epoch {epoch}/{args.epochs} | loss={np.mean(losses):.4f} | validation ROI Dice={validation_dice:.4f}")
        if validation_dice > best_dice:
            best_dice = validation_dice
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "patch_size": args.patch_size,
                    "validation_dice": validation_dice,
                    "mode": "roi_segmentation_reference_centred",
                },
                output,
            )
    print(f"Saved best ROI model: {output.resolve()}")


if __name__ == "__main__":
    main()
