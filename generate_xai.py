"""Create a Grad-CAM explanation for the held-out LIDC-IDRI baseline prediction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from train_baseline import TinyUNet


CASE_ID = "LIDC-IDRI-0009"
SIZE = 128


def normalise_ct(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, -1000, 400).astype(np.float32) + 1000) / 1400


def main() -> None:
    archive = np.load(Path("data/processed") / f"{CASE_ID}.npz")
    volume, target = archive["ct_hu"], archive["consensus_mask"]
    slice_index = int(np.argmax(target.reshape(target.shape[0], -1).sum(axis=1)))
    ct_slice = normalise_ct(volume[slice_index])
    target_slice = target[slice_index]
    input_tensor = torch.from_numpy(ct_slice)[None, None]
    input_tensor = F.interpolate(input_tensor, size=(SIZE, SIZE), mode="bilinear", align_corners=False)

    checkpoint = torch.load("models/tiny_unet_baseline.pt", weights_only=True)
    model = TinyUNet()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    forward_hook = model.bottleneck.register_forward_hook(lambda _m, _i, output: activations.append(output))
    backward_hook = model.bottleneck.register_full_backward_hook(
        lambda _m, _gin, gout: gradients.append(gout[0])
    )
    logits = model(input_tensor)
    score = logits[0, 0].max()
    model.zero_grad()
    score.backward()
    forward_hook.remove()
    backward_hook.remove()

    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    prediction = (torch.sigmoid(logits)[0, 0].detach().numpy() >= 0.5).astype(np.uint8)
    target_resized = F.interpolate(torch.from_numpy(target_slice.astype(np.float32))[None, None], size=(SIZE, SIZE), mode="nearest")[0, 0].numpy()
    image = input_tensor[0, 0].numpy()

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].contour(target_resized, colors="lime", linewidths=1.2)
    axes[0].set_title("Ground truth (green)")
    axes[1].imshow(image, cmap="gray")
    axes[1].contour(prediction, colors="cyan", linewidths=1.2)
    axes[1].set_title("Model prediction (cyan)")
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[2].set_title("Grad-CAM attention")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"{CASE_ID}, CT slice {slice_index}")
    figure.tight_layout()
    output = Path("outputs") / f"xai_{CASE_ID}.png"
    output.parent.mkdir(exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved: {output.resolve()}")
    print(f"Selected CT slice: {slice_index}")
    print(f"Prediction pixels: {int(prediction.sum())}")


if __name__ == "__main__":
    main()
