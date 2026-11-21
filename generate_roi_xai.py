"""Create a Grad-CAM visualization for one held-out ROI segmentation patch."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from train_baseline import TinyUNet, split_cases
from train_roi_baseline import crop, tensor_pair


def main() -> None:
    torch.set_num_threads(2)
    data_dir = Path("data/processed")
    _, _, test_cases = split_cases(data_dir)
    case_id = test_cases[0]
    archive = np.load(data_dir / f"{case_id}.npz")
    volume, nodule_masks = archive["ct_hu"], archive["nodule_masks"]
    checkpoint = torch.load("models/tiny_unet_roi.pt", weights_only=True)
    patch_size = checkpoint["patch_size"]

    # Choose the largest labelled nodule slice in the held-out patient.
    flat_index = int(np.argmax(nodule_masks.reshape(-1, nodule_masks.shape[-2] * nodule_masks.shape[-1]).sum(axis=1)))
    nodule_index, slice_index = np.unravel_index(flat_index, nodule_masks.shape[:2])
    target_slice = nodule_masks[nodule_index, slice_index]
    ys, xs = np.where(target_slice > 0)
    center_y = int(round((ys.min() + ys.max()) / 2))
    center_x = int(round((xs.min() + xs.max()) / 2))
    image, target = tensor_pair(
        crop(volume[slice_index], center_y, center_x, patch_size),
        crop(target_slice, center_y, center_x, patch_size),
    )
    image = image[None]

    model = TinyUNet()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    forward_hook = model.bottleneck.register_forward_hook(lambda _m, _i, output: activations.append(output))
    backward_hook = model.bottleneck.register_full_backward_hook(lambda _m, _gin, gout: gradients.append(gout[0]))
    logits = model(image)
    logits[0, 0].max().backward()
    forward_hook.remove()
    backward_hook.remove()

    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(patch_size, patch_size), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    prediction = (torch.sigmoid(logits)[0, 0].detach().numpy() >= 0.5).astype(np.uint8)
    image_array, target_array = image[0, 0].numpy(), target[0].numpy()

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image_array, cmap="gray")
    axes[0].contour(target_array, colors="lime", linewidths=1.2)
    axes[0].set_title("Reference mask (green)")
    axes[1].imshow(image_array, cmap="gray")
    if prediction.any():
        axes[1].contour(prediction, colors="cyan", linewidths=1.2)
    axes[1].set_title("ROI model prediction (cyan)")
    axes[2].imshow(image_array, cmap="gray")
    axes[2].imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[2].set_title("Grad-CAM attention")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"ROI segmentation — {case_id}, CT slice {slice_index}")
    figure.tight_layout()
    output = Path("outputs") / f"roi_xai_{case_id}.png"
    output.parent.mkdir(exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved: {output.resolve()}")
    print(f"Prediction pixels: {int(prediction.sum())}")
    print("Note: this explanation is for a reference-centred ROI patch, not full-scan detection.")


if __name__ == "__main__":
    main()
