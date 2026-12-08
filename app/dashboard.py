"""Research-only dashboard for inspecting LIDC-IDRI segmentation experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train_baseline import TinyUNet  # noqa: E402
from train_roi_baseline import crop, tensor_pair  # noqa: E402


DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "tiny_unet_roi.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@st.cache_data(max_entries=1)
def load_case(case_id: str) -> dict[str, np.ndarray]:
    archive = np.load(DATA_DIR / f"{case_id}.npz")
    return {key: archive[key] for key in archive.files}


@st.cache_resource
def load_roi_model() -> tuple[TinyUNet, int] | None:
    if not MODEL_PATH.exists():
        return None
    torch.set_num_threads(2)
    checkpoint = torch.load(MODEL_PATH, weights_only=True)
    model = TinyUNet()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, int(checkpoint["patch_size"])


def render_ct(volume: np.ndarray, mask: np.ndarray, slice_index: int) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(volume[slice_index], cmap="gray", vmin=-1000, vmax=400)
    if mask[slice_index].any():
        axis.contour(mask[slice_index], colors="lime", linewidths=1.2)
    axis.set_title(f"CT slice {slice_index}; reference mask in green")
    axis.axis("off")
    return figure


def roi_prediction(volume: np.ndarray, target: np.ndarray, slice_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    loaded = load_roi_model()
    if loaded is None or not target[slice_index].any():
        return None
    model, patch_size = loaded
    ys, xs = np.where(target[slice_index] > 0)
    center_y = int(round((ys.min() + ys.max()) / 2))
    center_x = int(round((xs.min() + xs.max()) / 2))
    image, reference = tensor_pair(
        crop(volume[slice_index], center_y, center_x, patch_size),
        crop(target[slice_index], center_y, center_x, patch_size),
    )
    with torch.no_grad():
        prediction = (torch.sigmoid(model(image[None]))[0, 0] >= 0.5).numpy()
    return image[0].numpy(), reference[0].numpy(), prediction


def render_roi(image: np.ndarray, reference: np.ndarray, prediction: np.ndarray) -> plt.Figure:
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].contour(reference, colors="lime", linewidths=1.2)
    axes[0].set_title("Reference-centred ROI")
    axes[1].imshow(image, cmap="gray")
    if prediction.any():
        axes[1].contour(prediction, colors="cyan", linewidths=1.2)
    axes[1].set_title("ROI model prediction")
    for axis in axes:
        axis.axis("off")
    return figure


def render_results() -> None:
    """Show fixed experiment results without running model inference."""
    st.header("Experiment results")
    st.caption("Measured on the current 29 annotated-case research cohort. These are not clinical performance claims.")
    first, second, third = st.columns(3)
    first.metric("Full-scan held-out Dice", "0.0000", help="The resized full-scan baseline did not generalize to held-out cases.")
    second.metric("ROI held-out Dice", "0.1047", help="Reference-centred ROI segmentation only; not full-scan detection.")
    third.metric("Candidate held-out recall", "0.1875", help="Heuristic proposals found 3 of 16 annotated nodules.")

    st.subheader("Candidate-proposal comparison")
    st.bar_chart({"Validation recall": 0.7000, "Held-out recall": 0.1875}, horizontal=True)
    st.info(
        "The candidate heuristic showed a large validation-to-test drop. It is retained as an exploratory baseline, "
        "not a reliable end-to-end detection stage."
    )
    with st.expander("How to interpret this dashboard"):
        st.markdown(
            """
            - Green outlines are radiologist reference annotations.
            - Cyan outlines are ROI-model predictions from a patch centred using the reference mask.
            - Grad-CAM indicates regions that affected the ROI model output; it does not validate a diagnosis.
            - Larger, independent datasets and clinical validation are required before any deployment consideration.
            """
        )


def main() -> None:
    st.set_page_config(page_title="LIDC-IDRI Research Dashboard", layout="wide")
    st.title("LIDC-IDRI Research Dashboard")
    st.warning(
        "Research and education only — not a diagnostic tool. The ROI model uses a reference-mask-centred patch, "
        "so it is not full-scan cancer detection."
    )
    case_ids = sorted(path.stem for path in DATA_DIR.glob("LIDC-IDRI-*.npz"))
    if not case_ids:
        st.error("No processed cases found. Run prepare_case.py first.")
        return

    explorer_tab, results_tab = st.tabs(("Case explorer", "Results & limitations"))
    with explorer_tab:
        with st.sidebar:
            st.header("Case selection")
            case_id = st.selectbox("Patient case", case_ids)
            st.caption("Only processed annotated cases are listed.")

        case = load_case(case_id)
        volume = case["ct_hu"]
        nodule_masks = case["nodule_masks"]
        nodule_ids = [str(value) for value in case["nodule_ids"]]
        selected_nodule = st.selectbox("Nodule", nodule_ids)
        nodule_index = nodule_ids.index(selected_nodule)
        target = nodule_masks[nodule_index]
        positive_slices = np.flatnonzero(target.reshape(target.shape[0], -1).any(axis=1))
        slice_index = st.select_slider("Annotated CT slice", options=[int(value) for value in positive_slices])

        first, second = st.columns((1, 1))
        with first:
            st.subheader("CT and reference annotation")
            st.pyplot(render_ct(volume, target, slice_index), clear_figure=True)
        with second:
            st.subheader("Lightweight ROI prediction")
            result = roi_prediction(volume, target, slice_index)
            if result is None:
                st.info("ROI checkpoint is not available for this case.")
            else:
                st.pyplot(render_roi(*result), clear_figure=True)
                st.caption("Prediction is generated from a reference-centred patch; do not interpret as a full-scan result.")

        xai_path = OUTPUT_DIR / f"roi_xai_{case_id}.png"
        if xai_path.exists():
            st.subheader("Saved Grad-CAM example")
            st.image(str(xai_path), caption="Grad-CAM attention for one reference-centred ROI patch")

    with results_tab:
        render_results()


if __name__ == "__main__":
    main()
