"""Grad-CAM for the face-crop classifier.

Grad-CAM (Selvaraju et al., 2017) weights each channel of the last
convolutional feature map by the gradient of the target logit, producing a
coarse localisation map. It is used here only as a qualitative check on what
the detector looks at, not as evidence that the detector reasons about faces.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from .model import SmallFaceNet


class GradCAM:
    def __init__(self, model: SmallFaceNet, target_layer: Optional[torch.nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer or model.blocks[-1]
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def generate(self, tensor: torch.Tensor, class_index: int = 1) -> Tuple[np.ndarray, float]:
        """Return a normalised CAM for a single preprocessed image tensor (1,3,H,W)."""
        self.model.eval()
        self.model.zero_grad()
        tensor = tensor.clone().requires_grad_(True)
        logits = self.model(tensor)
        score = torch.softmax(logits, dim=1)[0, class_index]
        score.backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = cam[0, 0].numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, float(score.item())


def overlay_cam(image_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a CAM heat map over an image."""
    height, width = image_bgr.shape[:2]
    resized = cv2.resize(cam, (width, height), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(resized, 0, 1)), cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 1.0 - alpha, heat, alpha, 0.0)
