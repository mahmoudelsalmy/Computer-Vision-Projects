"""End-to-end pipeline: image in, character predictions out."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from .model import ArabicCharCNN
from .segment import (
    Component,
    binarize,
    connected_components,
    group_components,
    sort_reading_order,
    to_gray,
)


def predict_crops(
    crops: Sequence[np.ndarray],
    model: ArabicCharCNN,
    classes: Sequence[dict],
    device: str | torch.device = "cpu",
) -> List[dict]:
    """Classify normalised 32x32 crops. Returns char, label and softmax confidence."""
    if not crops:
        return []
    batch = np.stack([c.astype(np.float32) / 255.0 for c in crops])[:, None, :, :]
    tensor = torch.from_numpy(batch).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        confidences, indices = probs.max(dim=1)
    results = []
    for idx, conf in zip(indices.tolist(), confidences.tolist()):
        entry = classes[idx]
        results.append(
            {
                "index": int(idx),
                "label": int(entry["label"]),
                "char": entry["char"],
                "name": entry["name"],
                "confidence": float(conf),
            }
        )
    return results


def classify_image_array(
    image: np.ndarray,
    model: ArabicCharCNN,
    classes: Sequence[dict],
    method: str = "otsu",
    min_area: int = 20,
    group: bool = True,
    device: str | torch.device = "cpu",
) -> Dict[str, object]:
    """Segment one image and classify each detected character unit."""
    gray = to_gray(image)
    bw = binarize(gray, method=method)
    components = connected_components(bw, min_area=min_area, source=gray)
    raw_count = len(components)
    if group:
        components = group_components(components)
    ordered = sort_reading_order(components)
    predictions = predict_crops([c.crop for c in ordered], model, classes, device=device)
    results = []
    for component, prediction in zip(ordered, predictions):
        results.append({**component.as_dict(), **prediction})
    text = "".join(r["char"] for r in results)
    return {
        "components": raw_count,
        "units": len(results),
        "text": text,
        "predictions": results,
        "binary": bw,
    }


def classify_image_path(
    path: str | Path,
    model: ArabicCharCNN,
    classes: Sequence[dict],
    method: str = "otsu",
    min_area: int = 20,
    group: bool = True,
    device: str | torch.device = "cpu",
) -> Dict[str, object]:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return classify_image_array(
        image, model, classes, method=method, min_area=min_area, group=group, device=device
    )


def draw_predictions(image: np.ndarray, result: Dict[str, object]) -> np.ndarray:
    """Return a BGR copy of ``image`` with boxes and predicted characters drawn."""
    import cv2

    canvas = cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)
    for item in result["predictions"]:
        x, y, w, h = item["x"], item["y"], item["w"], item["h"]
        colour = (0, 200, 0) if item["confidence"] >= 0.5 else (0, 165, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 1)
        cv2.putText(
            canvas,
            f"{item['label']}:{item['confidence']:.2f}",
            (x, max(10, y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            colour,
            1,
            cv2.LINE_AA,
        )
    return canvas
