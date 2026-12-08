"""Generate lightweight, heuristic CT nodule candidate locations.

This is a research baseline only. It proposes image regions for later review;
it does not diagnose cancer and it is not clinically validated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_laplace, maximum_filter


def propose(volume: np.ndarray, max_candidates: int, slice_step: int) -> list[dict[str, float | int]]:
    """Return bright, blob-like candidate locations from one CT volume.

    The heuristic suppresses obvious exterior/body-edge regions and applies
    3D non-maximum suppression. It intentionally favours sensitivity over
    specificity, so many candidates can be vessels or other normal anatomy.
    """
    height, width = volume.shape[1:]
    yy, xx = np.ogrid[:height, :width]
    central_field = ((yy - height / 2) / (height * 0.46)) ** 2 + ((xx - width / 2) / (width * 0.46)) ** 2 <= 1
    proposals: list[dict[str, float | int]] = []

    for z in range(0, volume.shape[0], slice_step):
        image = np.clip(volume[z], -1000, 400).astype(np.float32)
        # Nodules are often brighter than lung air. This is a deliberately
        # broad filter that keeps possible vessels and other false positives.
        eligible = central_field & (image > -650) & (image < 250)
        blob_score = -gaussian_laplace(image, sigma=2.0)
        local_maximum = blob_score == maximum_filter(blob_score, size=13)
        points = np.argwhere(eligible & local_maximum)
        if not len(points):
            continue
        scores = blob_score[points[:, 0], points[:, 1]]
        top = np.argsort(scores)[-4:]
        for index in top:
            y, x = points[index]
            proposals.append({"slice": int(z), "y": int(y), "x": int(x), "score": float(scores[index])})

    proposals.sort(key=lambda item: float(item["score"]), reverse=True)
    selected: list[dict[str, float | int]] = []
    for item in proposals:
        if any(
            abs(int(item["slice"]) - int(other["slice"])) <= 2
            and (int(item["y"]) - int(other["y"])) ** 2 + (int(item["x"]) - int(other["x"])) ** 2 < 32**2
            for other in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= max_candidates:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_file", type=Path, help="Processed LIDC-IDRI .npz case")
    parser.add_argument("--max-candidates", type=int, default=20)
    parser.add_argument("--slice-step", type=int, default=2, help="Process every nth slice to reduce CPU load")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    archive = np.load(args.case_file)
    candidates = propose(archive["ct_hu"], args.max_candidates, args.slice_step)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"candidates_{args.case_file.stem}.json"
    output_path.write_text(
        json.dumps(
            {
                "case": args.case_file.stem,
                "method": "2D Laplacian-of-Gaussian heuristic; research-only",
                "slice_step": args.slice_step,
                "candidates": candidates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved: {output_path.resolve()}")
    print(f"Candidate proposals: {len(candidates)}")
    for number, item in enumerate(candidates[:5], start=1):
        print(f"{number}. slice={item['slice']}, y={item['y']}, x={item['x']}, score={item['score']:.2f}")


if __name__ == "__main__":
    main()
