"""Measure heuristic candidate recall against reference nodule annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def candidate_hits_mask(candidate: dict[str, float | int], mask: np.ndarray, slice_tolerance: int, radius: int) -> bool:
    z = int(candidate["slice"])
    y = int(candidate["y"])
    x = int(candidate["x"])
    start = max(0, z - slice_tolerance)
    end = min(mask.shape[0], z + slice_tolerance + 1)
    for slice_index in range(start, end):
        ys, xs = np.where(mask[slice_index] > 0)
        if len(ys) and np.any((ys - y) ** 2 + (xs - x) ** 2 <= radius**2):
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_file", type=Path, help="Processed LIDC-IDRI .npz case")
    parser.add_argument("candidate_file", type=Path, help="JSON file created by propose_candidates.py")
    parser.add_argument("--slice-tolerance", type=int, default=4)
    parser.add_argument("--radius", type=int, default=64, help="Candidate-patch radius in pixels")
    args = parser.parse_args()

    archive = np.load(args.case_file)
    nodule_masks = archive["nodule_masks"]
    nodule_ids = [str(value) for value in archive["nodule_ids"]]
    candidates = json.loads(args.candidate_file.read_text(encoding="utf-8"))["candidates"]
    hits = []
    for nodule_id, mask in zip(nodule_ids, nodule_masks):
        hit = any(candidate_hits_mask(candidate, mask, args.slice_tolerance, args.radius) for candidate in candidates)
        hits.append(hit)
        print(f"{nodule_id}: {'hit' if hit else 'missed'}")
    recall = sum(hits) / len(hits) if hits else 0.0
    print(f"Candidate recall: {sum(hits)}/{len(hits)} = {recall:.4f}")
    print("This is heuristic proposal recall, not clinical sensitivity.")


if __name__ == "__main__":
    main()
