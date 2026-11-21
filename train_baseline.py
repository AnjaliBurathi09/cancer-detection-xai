"""Train a small, patient-level 2D U-Net baseline on processed LIDC-IDRI data."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


class SliceDataset(Dataset):
    def __init__(self, records: list[tuple[torch.Tensor, torch.Tensor]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.records[index]


def make_records(data_dir: Path, case_ids: tuple[str, ...], size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Load all positive slices plus twice as many evenly spaced negative slices."""
    records: list[tuple[torch.Tensor, torch.Tensor]] = []
    for case_id in case_ids:
        archive = np.load(data_dir / f"{case_id}.npz")
        volume, target = archive["ct_hu"], archive["consensus_mask"]
        positive = np.flatnonzero(target.reshape(target.shape[0], -1).any(axis=1))
        negative = np.flatnonzero(~target.reshape(target.shape[0], -1).any(axis=1))
        negative_count = min(len(negative), max(1, len(positive) * 2))
        chosen_negative = negative[np.linspace(0, len(negative) - 1, negative_count, dtype=int)]
        selected = np.sort(np.concatenate((positive, chosen_negative)))
        for slice_index in selected:
            image = np.clip(volume[slice_index], -1000, 400).astype(np.float32)
            image = (image + 1000) / 1400
            mask = target[slice_index].astype(np.float32)
            image_tensor = torch.from_numpy(image)[None, None]
            mask_tensor = torch.from_numpy(mask)[None, None]
            image_tensor = F.interpolate(image_tensor, size=(size, size), mode="bilinear", align_corners=False)
            mask_tensor = F.interpolate(mask_tensor, size=(size, size), mode="nearest")
            records.append((image_tensor[0], mask_tensor[0]))
        print(f"{case_id}: {len(positive)} positive + {len(chosen_negative)} negative slices")
    return records


def split_cases(data_dir: Path) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Create a reproducible patient-level 80/10/10 split from processed cases."""
    cases = sorted(path.stem for path in data_dir.glob("LIDC-IDRI-*.npz"))
    if len(cases) < 10:
        raise ValueError("At least 10 processed annotated cases are required for this split.")
    random.Random(7).shuffle(cases)
    holdout_count = max(1, round(len(cases) * 0.1))
    test_cases = tuple(cases[-holdout_count:])
    validation_cases = tuple(cases[-2 * holdout_count:-holdout_count])
    training_cases = tuple(cases[:-2 * holdout_count])
    return training_cases, validation_cases, test_cases


class TinyUNet(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.enc1 = self.block(1, channels)
        self.enc2 = self.block(channels, channels * 2)
        self.bottleneck = self.block(channels * 2, channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, 2)
        self.dec2 = self.block(channels * 4, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 2, 2)
        self.dec1 = self.block(channels * 2, channels)
        self.output = nn.Conv2d(channels, 1, 1)

    @staticmethod
    def block(inputs: int, outputs: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(b), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return self.output(d1)


def loss_fn(logits: torch.Tensor, target: torch.Tensor, positive_weight: float) -> torch.Tensor:
    weight = torch.tensor(positive_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    probability = torch.sigmoid(logits)
    dice = 1 - (2 * (probability * target).sum(dim=(1, 2, 3)) + 1) / (
        probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1
    )
    return bce + dice.mean()


@torch.no_grad()
def positive_dice(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    intersection = 0
    predicted_pixels = 0
    target_pixels = 0
    for image, target in loader:
        prediction = torch.sigmoid(model(image)) >= 0.5
        for predicted_mask, target_mask in zip(prediction, target.bool()):
            if target_mask.any():
                intersection += (predicted_mask & target_mask).sum().item()
                predicted_pixels += predicted_mask.sum().item()
                target_pixels += target_mask.sum().item()
    denominator = predicted_pixels + target_pixels
    return (2 * intersection / denominator) if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--positive-weight", type=float, default=100.0)
    args = parser.parse_args()

    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    train_cases, validation_cases, test_cases = split_cases(args.data_dir)
    train_records = make_records(args.data_dir, train_cases, args.size)
    validation_records = make_records(args.data_dir, validation_cases, args.size)
    train_loader = DataLoader(SliceDataset(train_records), batch_size=8, shuffle=True)
    validation_loader = DataLoader(SliceDataset(validation_records), batch_size=8)
    model = TinyUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_dice = -1.0
    output_path = Path("models/tiny_unet_baseline.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Patient split — train ({len(train_cases)}): {train_cases}")
    print(f"Validation ({len(validation_cases)}): {validation_cases}")
    print(f"Held-out test ({len(test_cases)}): {test_cases}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for image, target in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(image), target, args.positive_weight)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        dice = positive_dice(model, validation_loader)
        print(f"Epoch {epoch}/{args.epochs} | train loss: {np.mean(losses):.4f} | validation Dice: {dice:.4f}")
        if dice > best_dice:
            best_dice = dice
            torch.save({"model_state": model.state_dict(), "size": args.size, "validation_dice": dice}, output_path)

    print(f"Saved best model: {output_path.resolve()}")


if __name__ == "__main__":
    main()
