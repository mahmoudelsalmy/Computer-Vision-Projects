"""Figures for the demo and the evaluation.

Matplotlib runs on the non-interactive Agg backend so the figures can be built
on a headless machine and written straight to PNG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import stages  # noqa: E402

FIGURE_DPI = 120


def _display(image: np.ndarray) -> np.ndarray:
    """Encode a linear-light RGB stage for viewing."""
    if image.ndim == 3:
        return np.clip(stages.apply_gamma(image, 1.0 / 2.2), 0.0, 1.0)
    return image


def _quantise(path: Path) -> None:
    """Reduce a committed PNG to a 256-colour palette to keep it small.

    The figures are documentation, not data: the palette keeps text sharp and
    costs about a fifth of the file size.
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow ships with matplotlib
        return
    image = Image.open(path)
    image.load()
    if image.mode not in ("RGB", "RGBA"):
        image.close()
        return
    converted = image.convert("RGB")
    image.close()
    reduced = converted.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG)
    reduced.save(path, optimize=True)


def _save(figure: plt.Figure, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=FIGURE_DPI, bbox_inches="tight", pil_kwargs={"optimize": True})
    plt.close(figure)
    _quantise(destination)
    return destination


def _encode_stage(name: str, image: np.ndarray) -> np.ndarray:
    """Return a stage ready for display.

    Stages before the gamma stage hold linear light, so they are display
    encoded for viewing; the gamma stage and anything after it are already
    encoded and are shown unchanged.  Single-channel stages keep their sensor
    scale.
    """
    if image.ndim == 2:
        return image
    if name in {"gamma", "sharpen"}:
        return np.clip(image, 0.0, 1.0)
    return _display(image)


def plot_stage_sheet(run, path: str | Path, reference: np.ndarray | None = None) -> Path:
    """One panel per pipeline stage, plus the reference and an error map.

    ``reference`` is the linear ground truth in the 0..255 range; it is shown
    with the same display encoding as the pipeline output so the two can be
    compared directly.
    """
    panels: list[tuple[str, np.ndarray, str | None]] = []
    for name, image in run.stages.items():
        encoded = _encode_stage(name, image)
        panels.append((name, encoded, "gray" if image.ndim == 2 else None))

    if reference is not None:
        linear = np.asarray(reference, dtype=np.float32) / 255.0
        reference_encoded = np.clip(stages.apply_gamma(linear, run.config.gamma), 0.0, 1.0)
        panels.append(("ground truth (same encoding)", reference_encoded, None))
        difference = np.abs(run.final() - reference_encoded).mean(axis=2) * 255.0
        panels.append(("|error| x4", np.clip(difference * 4.0, 0, 255), "magma"))

    columns = 4
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(3.4 * columns, 2.9 * rows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()

    for axis, (title, image, colour_map) in zip(axes, panels):
        if colour_map is None:
            axis.imshow(np.clip(image, 0, 1))
        else:
            axis.imshow(image, cmap=colour_map)
        axis.set_title(title, fontsize=10, pad=3)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel(
            f"mean {float(np.mean(image)):.3f}, range {float(np.min(image)):.3f} to {float(np.max(image)):.3f}",
            fontsize=7,
        )

    for axis in axes[len(panels) :]:
        axis.axis("off")

    figure.suptitle(
        f"ISP stages: pattern {run.config.pattern}, demosaic {run.config.demosaic}, "
        f"white balance {run.config.white_balance}, gamma {run.config.gamma:.3f}",
        fontsize=11,
    )
    return _save(figure, path)


def plot_white_balance_comparison(
    cast: np.ndarray,
    corrected: dict[str, np.ndarray],
    reference: np.ndarray,
    errors: dict[str, float],
    path: str | Path,
) -> Path:
    """Cast image, the best correction, the ground truth and a Delta-E bar chart.

    All images are expected as float arrays in the 0..1 range.
    """
    names = [name for name in corrected if "oracle" not in name]
    best = min(names, key=lambda name: errors[name]) if names else None
    images = [("cast (uncorrected)", cast)]
    if best is not None:
        images.append((f"{best} correction", corrected[best]))
    images.append(("ground truth", reference))

    columns = max(len(images), 3)
    figure = plt.figure(figsize=(3.4 * columns, 5.6))
    grid = figure.add_gridspec(2, columns, height_ratios=[1.5, 1.0])

    for index, (title, image) in enumerate(images):
        axis = figure.add_subplot(grid[0, index])
        axis.imshow(_display(image))
        axis.set_title(title, fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])

    chart_axis = figure.add_subplot(grid[1, :])
    order = sorted(errors, key=errors.get)
    values = [errors[name] for name in order]
    positions = np.arange(len(order))
    chart_axis.bar(positions, values, color="#3b6ea5")
    chart_axis.set_xticks(positions)
    chart_axis.set_xticklabels(order, fontsize=8, rotation=15, ha="right")
    chart_axis.set_ylabel("mean Delta-E 76 (lower is better)", fontsize=9)
    chart_axis.set_title("colour error by estimator, exposure aligned", fontsize=10)
    for position, value in zip(positions, values):
        chart_axis.text(position, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    figure.tight_layout()
    return _save(figure, path)


def plot_gamma_effect(
    linear_image: np.ndarray,
    exponents: list[float],
    contrasts: list[float],
    luminances: list[float],
    path: str | Path,
) -> Path:
    """Contrast and mean luminance against the gamma exponent, with sample crops."""
    height, width = linear_image.shape[:2]
    margin = max(3, width // 40)
    top = min(height // 2 + margin, max(height - 96, 0))
    left = min(margin, max(width - 128, 0))
    crop = linear_image[top : top + 96, left : left + 128]

    figure = plt.figure(figsize=(10.5, 4.4))
    grid = figure.add_gridspec(2, len(exponents), height_ratios=[1.3, 1.0])

    for index, exponent in enumerate(exponents):
        axis = figure.add_subplot(grid[0, index])
        encoded = stages.apply_gamma(crop, exponent)
        axis.imshow(np.clip(encoded, 0, 1), interpolation="nearest")
        axis.set_title(f"gamma {exponent:.3f}\ncontrast {contrasts[index]:.3f}", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])

    curve_axis = figure.add_subplot(grid[1, :])
    curve_axis.plot(exponents, contrasts, marker="o", label="RMS contrast")
    curve_axis.plot(exponents, luminances, marker="s", label="mean luminance")
    curve_axis.set_xlabel("gamma exponent (1 / gamma value)")
    curve_axis.set_ylabel("0..1")
    curve_axis.grid(alpha=0.3)
    curve_axis.legend(fontsize=8)
    curve_axis.set_title("measured effect of the display encoding", fontsize=10)

    figure.tight_layout()
    return _save(figure, path)
