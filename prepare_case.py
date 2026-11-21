"""Convert one LIDC-IDRI CT case and its DICOM SEG annotations to NumPy arrays.

The output keeps the original annotations from each radiologist and includes a
majority mask (at least two radiologists marked a pixel) for model training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pydicom


def source_instance_uid(frame_group: pydicom.dataset.Dataset) -> str:
    """Return the CT SOP Instance UID referenced by a SEG frame."""
    return str(
        frame_group.DerivationImageSequence[0]
        .SourceImageSequence[0]
        .ReferencedSOPInstanceUID
    )


def nodule_id(segment_label: str) -> str:
    """Extract a stable nodule identifier from an IDC segment label."""
    match = re.match(r"Nodule\s+(\d+)", segment_label)
    return f"Nodule {match.group(1)}" if match else segment_label


def load_case(case_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return CT volume, annotation masks, and their nodule identifiers."""
    ct_paths = list(case_dir.rglob("CT_*/*.dcm"))
    if not ct_paths:
        raise FileNotFoundError(f"No CT DICOM files found in {case_dir}")

    ct_headers = [(path, pydicom.dcmread(path, stop_before_pixels=True)) for path in ct_paths]
    ct_headers.sort(key=lambda item: float(item[1].ImagePositionPatient[2]))
    uid_to_slice = {str(header.SOPInstanceUID): index for index, (_, header) in enumerate(ct_headers)}

    ct_slices: list[np.ndarray] = []
    for path, header in ct_headers:
        dataset = pydicom.dcmread(path)
        hu_slice = dataset.pixel_array.astype(np.int16)
        hu_slice = hu_slice * int(header.RescaleSlope) + int(header.RescaleIntercept)
        ct_slices.append(hu_slice.astype(np.int16))
    volume_hu = np.stack(ct_slices)

    masks: list[np.ndarray] = []
    annotation_nodules: list[str] = []
    for seg_path in sorted(case_dir.rglob("SEG_*/*.dcm")):
        segmentation = pydicom.dcmread(seg_path)
        mask = np.zeros(volume_hu.shape, dtype=np.uint8)
        frames = segmentation.pixel_array
        # pydicom returns a 2D array for a single-frame SEG object.
        if frames.ndim == 2:
            frames = frames[np.newaxis, ...]
        for frame_index, frame in enumerate(frames):
            uid = source_instance_uid(segmentation.PerFrameFunctionalGroupsSequence[frame_index])
            if uid not in uid_to_slice:
                raise ValueError(f"SEG frame references a CT slice not found in the case: {uid}")
            mask[uid_to_slice[uid]] = np.maximum(mask[uid_to_slice[uid]], frame.astype(np.uint8))
        masks.append(mask)
        annotation_nodules.append(nodule_id(str(segmentation.SegmentSequence[0].SegmentLabel)))

    if not masks:
        raise FileNotFoundError(f"No SEG DICOM files found in {case_dir}")
    return volume_hu, np.stack(masks), annotation_nodules


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path, help="Path to one LIDC-IDRI patient folder")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    try:
        volume_hu, radiologist_masks, annotation_nodules = load_case(args.case_dir)
    except FileNotFoundError as error:
        if str(error).startswith("No SEG DICOM files found"):
            print(f"Skipped: {args.case_dir.name} has no SEG annotation.")
            return
        raise
    unique_nodules = list(dict.fromkeys(annotation_nodules))
    nodule_masks: list[np.ndarray] = []
    agreement_masks: list[np.ndarray] = []
    for nodule in unique_nodules:
        members = radiologist_masks[
            [index for index, value in enumerate(annotation_nodules) if value == nodule]
        ]
        nodule_masks.append(members.max(axis=0))
        minimum_votes = (len(members) + 1) // 2  # at least half of annotators
        agreement_masks.append((members.sum(axis=0) >= minimum_votes).astype(np.uint8))
    nodule_masks_array = np.stack(nodule_masks)
    agreement_masks_array = np.stack(agreement_masks)
    consensus_mask = agreement_masks_array.max(axis=0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.case_dir.name}.npz"
    np.savez_compressed(
        output_path,
        ct_hu=volume_hu,
        radiologist_masks=radiologist_masks,
        annotation_nodules=np.asarray(annotation_nodules),
        nodule_ids=np.asarray(unique_nodules),
        nodule_masks=nodule_masks_array,
        nodule_agreement_masks=agreement_masks_array,
        consensus_mask=consensus_mask,
    )
    print(f"Saved: {output_path.resolve()}")
    print(f"CT volume shape: {volume_hu.shape}")
    print(f"Radiologist masks shape: {radiologist_masks.shape}")
    print(f"Nodules: {', '.join(unique_nodules)}")
    print(f"Training-target pixels: {int(consensus_mask.sum())}")


if __name__ == "__main__":
    main()
