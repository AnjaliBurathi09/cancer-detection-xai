# Cancer Detection with Explainable AI

A research-oriented deep learning project for cancer detection using medical imaging and Explainable AI (XAI).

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

## Disclaimer

This project is developed for educational and research purposes only.
It is not intended to provide medical diagnosis or replace professional medical advice.
