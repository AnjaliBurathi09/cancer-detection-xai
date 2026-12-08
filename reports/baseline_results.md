# Baseline Experiment Summary

## Scope

Educational research prototype for CT nodule segmentation and explainability.
It is **not** a clinical decision-support tool and must not be used for
diagnosis.

## Data

- LIDC-IDRI cases downloaded: 30
- Cases with DICOM SEG annotations processed: 29
- Case without segmentation annotation: `LIDC-IDRI-0028` (excluded)
- Patient-level split: 23 training, 3 validation, 3 held-out test patients

## Full-scan baseline

The 2D U-Net was trained on resized 256 x 256 full CT slices.

- Validation threshold sweep: best Dice `0.1203` at threshold `0.05`
- Held-out test Dice: `0.0000`

Conclusion: the full-scan baseline did not generalize to the held-out patients.

## ROI segmentation baseline

The low-resource ROI experiment trains on 128 x 128 patches centred on the
reference nodule masks. This evaluates local segmentation refinement only; it
does not perform automatic full-scan nodule detection.

- Held-out ROI Dice: `0.1047`
- Example Grad-CAM output: `outputs/roi_xai_LIDC-IDRI-0013.png`

## Heuristic candidate-proposal baseline

A 2D Laplacian-of-Gaussian heuristic proposed up to 20 candidate locations per
case, processing every fourth CT slice. It was evaluated against the annotated
nodule masks with a four-slice and 64-pixel matching tolerance.

- Validation candidate recall: `7/10 = 0.7000`
- Held-out candidate recall: `3/16 = 0.1875`

Conclusion: the heuristic does not generalize reliably and is not suitable as
an end-to-end detection stage. These scores are research measurements, not
clinical sensitivity.

## Limitations and next work

1. The cohort is too small for clinical claims or reliable generalization.
2. More diverse training data and independent external validation are needed.
3. A learned, externally validated full-scan candidate-generation/detection
   stage is required before ROI segmentation can become an end-to-end pipeline.
4. Evaluation should add sensitivity, specificity, lesion-level recall, and
   confidence intervals.
5. Any future deployment requires clinical, privacy, security, and regulatory
   validation.
