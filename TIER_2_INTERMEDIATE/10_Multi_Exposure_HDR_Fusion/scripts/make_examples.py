"""Generate the example images in ``docs/results/``.

Two synthetic scenes are rendered at a modest size, their brackets are written as
JPEGs with EXIF exposure times, and the pipeline is run on those files. The
inputs, the fused result, and a side-by-side comparison against the naive
baseline are saved so the numbers in the README can be looked at.

Usage
-----
    python scripts/make_examples.py

Everything is deterministic: the scenes come from fixed seeds and the same
command reproduces these files exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hdr_fusion.baseline import run_baseline  # noqa: E402
from hdr_fusion.io import save_image  # noqa: E402
from hdr_fusion.pipeline import run_pipeline  # noqa: E402
from hdr_fusion.synthetic import (  # noqa: E402
    bracket_times,
    render_bracket,
    scene_range_stops,
    synthetic_scene,
    write_jpeg_with_exif,
)

SEED = 20261220
SCENES = {1: 0, 2: 5}
WIDTH = 480
HEIGHT = 320
OUT_DIR = PROJECT_ROOT / "docs" / "results"


def scene_rngs(seed: int, index: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(index), int(stream)])


def build_scene(index: int):
    radiance = synthetic_scene(scene_rngs(SEED, index, 1), HEIGHT, WIDTH)
    times = bracket_times(scene_rngs(SEED, index, 2), radiance)
    frames = render_bracket(radiance, times, scene_rngs(SEED, index, 3))
    return radiance, times, frames


def label_panel(image: np.ndarray, text: str, height: int = 26) -> np.ndarray:
    """Put a dark strip with a caption above one panel."""
    import cv2

    strip = np.full((height, image.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(strip, text, (8, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def main() -> int:
    import cv2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": SEED,
        "size": {"width": WIDTH, "height": HEIGHT},
        "note": (
            "Synthetic scenes: the radiance map is generated, so the ground truth is exact. "
            "Regenerate with: python scripts/make_examples.py"
        ),
        "scenes": [],
    }

    for label, index in SCENES.items():
        radiance, times, frames = build_scene(index)
        workdir = OUT_DIR / f"scene{label}_inputs"
        # Clear earlier outputs so a stale frame cannot be mistaken for an input.
        if workdir.exists():
            for stale in workdir.glob("*.jpg"):
                stale.unlink()
        workdir.mkdir(parents=True, exist_ok=True)

        paths = []
        for frame_index, (frame, exposure) in enumerate(zip(frames, times)):
            path = workdir / f"input_{frame_index + 1}_1-{1.0 / float(exposure):.0f}s.jpg"
            write_jpeg_with_exif(path, frame, float(exposure), quality=92)
            paths.append(str(path))

        result = run_pipeline(paths)
        fused_path = OUT_DIR / f"scene{label}_fused.jpg"
        save_image(fused_path, result.ldr, quality=92)

        baseline = run_baseline(paths)
        naive_path = OUT_DIR / f"scene{label}_naive.jpg"
        save_image(naive_path, baseline.ldr, quality=92)

        brightest = frames[int(np.argmax(times))]
        darkest = frames[int(np.argmin(times))]
        panels = [
            label_panel(brightest, "brightest input"),
            label_panel(darkest, "darkest input"),
            label_panel(baseline.ldr, "naive: invented exposures"),
            label_panel(result.ldr, "fused: EXIF exposures"),
        ]
        strip = np.hstack(panels)
        comparison_path = OUT_DIR / f"scene{label}_comparison.jpg"
        save_image(comparison_path, strip, quality=90)

        manifest["scenes"].append(
            {
                "label": label,
                "scene_index": index,
                "frames": int(len(frames)),
                "exposure_seconds": [float(t) for t in times],
                "scene_range_stops": round(scene_range_stops(radiance), 2),
                "fused_highlight_clipping_percent": round(
                    100.0 * result.stats["clipping"]["fused"]["clipped_high"], 2
                ),
                "fused_shadow_clipping_percent": round(
                    100.0 * result.stats["clipping"]["fused"]["clipped_low"], 2
                ),
                "files": [Path(p).name for p in paths]
                + [fused_path.name, naive_path.name, comparison_path.name],
            }
        )
        print(f"scene {label}: {len(frames)} frames, {comparison_path.name}")

    (OUT_DIR / "examples.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {OUT_DIR / 'examples.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
