"""Lightweight validation/test evaluation for the trained segmentation baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_baseline import SliceDataset, TinyUNet, make_records, split_cases


@torch.no_grad()
def metrics(model: TinyUNet, loader: DataLoader, threshold: float) -> tuple[float, float, float]:
    model.eval()
    true_positive = predicted_positive = actual_positive = 0
    for image, target in loader:
        prediction = torch.sigmoid(model(image)) >= threshold
        target = target.bool()
        true_positive += (prediction & target).sum().item()
        predicted_positive += prediction.sum().item()
        actual_positive += target.sum().item()
    dice_denominator = predicted_positive + actual_positive
    dice = (2 * true_positive / dice_denominator) if dice_denominator else 0.0
    precision = (true_positive / predicted_positive) if predicted_positive else 0.0
    recall = (true_positive / actual_positive) if actual_positive else 0.0
    return dice, precision, recall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--sweep", action="store_true", help="Evaluate thresholds 0.05 through 0.50")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    _, validation_cases, test_cases = split_cases(args.data_dir)
    case_ids = validation_cases if args.split == "validation" else test_cases
    checkpoint = torch.load("models/tiny_unet_baseline.pt", weights_only=True)
    model = TinyUNet()
    model.load_state_dict(checkpoint["model_state"])
    records = make_records(args.data_dir, case_ids, checkpoint["size"])
    loader = DataLoader(SliceDataset(records), batch_size=4)
    thresholds = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50) if args.sweep else (args.threshold,)

    print(f"{args.split.title()} patients: {case_ids}")
    for threshold in thresholds:
        dice, precision, recall = metrics(model, loader, threshold)
        print(f"threshold={threshold:.2f} | Dice={dice:.4f} | precision={precision:.4f} | recall={recall:.4f}")


if __name__ == "__main__":
    main()
