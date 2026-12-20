"""Terminal step-through of the pipeline.

Each stage is printed with its shape, value range and channel means, and its
image is written to disk so it can be opened side by side with the numbers.
The walkthrough needs nothing beyond a terminal: it has no browser, notebook or
GUI dependency, which keeps it usable over SSH and in CI.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import stages
from pipeline import ISPConfig, STAGE_DESCRIPTIONS, run_pipeline


def _display_encoded(name: str, image: np.ndarray) -> np.ndarray:
    """Quantise a stage for saving, display-encoding linear stages only."""
    if image.ndim == 3 and name not in {"gamma", "sharpen"}:
        return stages.to_uint8(stages.apply_gamma(image, 1.0 / 2.2))
    return stages.to_uint8(image)


def _format_statistics(image: np.ndarray) -> str:
    values = np.asarray(image, dtype=np.float64)
    text = (
        f"shape={values.shape} range={values.min():.3f}..{values.max():.3f} "
        f"mean={values.mean():.3f}"
    )
    if values.ndim == 3:
        means = ", ".join(f"{values[:, :, index].mean():.3f}" for index in range(values.shape[2]))
        text += f" channel means=({means})"
    return text


def run_step_through(
    raw: np.ndarray,
    config: ISPConfig | None = None,
    output_dir: str | Path = "data/output/stages",
    interactive: bool = True,
    stream=None,
) -> dict[str, str]:
    """Walk through the pipeline stage by stage.

    Returns a mapping of stage name to the PNG written for it.
    """
    import sys

    write = stream.write if stream is not None else sys.stdout.write
    settings = config or ISPConfig()
    run = run_pipeline(raw, settings)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    write(
        f"ISP step-through: pattern={settings.pattern} demosaic={settings.demosaic} "
        f"white_balance={settings.white_balance} gamma={settings.gamma:.4f}\n"
    )
    write(
        "Intermediate RGB stages are saved with a 1/2.2 display encoding so they are "
        "visible; the numbers below describe the raw stage output.\n"
    )

    written: dict[str, str] = {}
    total = len(run.stages)
    for position, name in enumerate(run.stages, start=1):
        image = run.stages[name]
        path = destination / f"{position:02d}_{name}.png"
        cv2.imwrite(str(path), _display_encoded(name, image))
        written[name] = str(path)
        write(f"\n[{position}/{total}] {name}\n")
        write(f"  {STAGE_DESCRIPTIONS.get(name, '')}\n")
        write(f"  {_format_statistics(image)}\n")
        write(f"  saved: {path}\n")
        if interactive and position < total:
            try:
                input("  press Enter for the next stage (Ctrl-C to stop) ")
            except EOFError:
                interactive = False
                write("  (no interactive input available, continuing without pauses)\n")

    write(f"\nfinal image: {run.final_uint8().shape} uint8, written to {destination}\n")
    return written
