# LIDC-IDRI CT Nodule Segmentation with XAI

An educational, research-only project for CT nodule segmentation using the public LIDC-IDRI dataset and Explainable AI (XAI).

> **Not for clinical use.** This project does not diagnose cancer, has not undergone clinical validation, and must not be used for patient care.

## Objectives

- Medical image preprocessing
- Deep learning based cancer classification
- Transfer learning
- Model evaluation
- Explainable AI
- Grad-CAM visualization
- Integrated Gradients
- Model confidence analysis
- Interactive prediction dashboard

## Project Status

🚧 Under Development

## What is implemented

- DICOM CT conversion to Hounsfield-unit volumes
- DICOM SEG mask extraction, preserving radiologist annotations by nodule
- Patient-level train/validation/test split
- Full-scan and lightweight reference-centred ROI segmentation baselines
- Research-only heuristic candidate proposal and candidate-recall evaluation
- Held-out evaluation, Grad-CAM, and a local Streamlit dashboard

## Local setup

Create and activate a virtual environment, then install the core packages:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& ".\.venv\Scripts\Activate.ps1"
python -m pip install numpy matplotlib pydicom torch streamlit idc-index
```

## Quick start

Preprocess an annotated LIDC-IDRI case:

```powershell
& ".\.venv\Scripts\python.exe" .\prepare_case.py ".\data\raw\LIDC-IDRI\lidc_idri\LIDC-IDRI-0001"
```

Run the low-resource ROI baseline. This uses reference-mask-centred patches, so it evaluates local segmentation refinement—not automatic full-scan detection:

```powershell
& ".\.venv\Scripts\python.exe" .\train_roi_baseline.py --epochs 4 --batch-size 2 --threads 2
```

Start the local dashboard:

```powershell
& ".\.venv\Scripts\streamlit.exe" run .\app\dashboard.py
```

Open `http://localhost:8501` and stop it with `Ctrl + C`.

## Data and Git policy

This repository stores code, configuration, and documentation only. Patient
images, derived NumPy arrays, trained model weights, visual outputs, and the
local Python environment are intentionally excluded from Git. They can be
large, may be subject to data-use requirements, and would make the repository
hard to clone.

- Raw LIDC-IDRI DICOM files belong in `data/raw/`.
- Processed `.npz` files belong in `data/processed/`.
- Local model checkpoints belong in `models/`.
- Visualizations belong in `outputs/`.

To recreate a local dataset, use the IDC download commands documented during
the project setup, then run `prepare_case.py`. Never commit medical-image data
or generated patient-level artifacts.

## Current baseline results

The full-scan baseline did not generalize to the held-out test patients. The reference-centred ROI experiment achieved a held-out Dice of `0.1047`. This is a research baseline, not evidence of diagnostic performance. See [`reports/baseline_results.md`](reports/baseline_results.md) for details.

The exploratory heuristic candidate generator reached validation recall `0.7000`, but held-out recall was only `0.1875`; it is not suitable for end-to-end detection.

## Next research steps

1. Expand to a much larger and more diverse cohort.
2. Add a full-scan nodule-candidate generation stage.
3. Validate with lesion-level metrics, sensitivity, specificity, and confidence intervals.
4. Add privacy, security, monitoring, and clinical validation before any deployment consideration.

## Disclaimer

This project is developed for educational and research purposes only.
It is not intended to provide medical diagnosis or replace professional medical advice.
