"""Write a small set of example inputs and panoramas into docs/results/.

Usage (from the project directory):

    python scripts/export_examples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.metrics import psnr, ssim  # noqa: E402
from scripts.synthetic_scene import make_scene_case, panorama_reference, reference_homographies  # noqa: E402
from src.homography import transform_points  # noqa: E402
from src.stitch import stitch_images  # noqa: E402
from src.warp import compute_canvas, warp_image  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "docs" / "results"
VIEW_SIZE = (480, 360)
JPEG_QUALITY = 85

CASES = (
    {"name": "scene_a", "seed": 101, "n_views": 3, "overlap": 0.45, "max_rotation": 4.0},
    {"name": "scene_b", "seed": 202, "n_views": 2, "overlap": 0.40, "max_rotation": 3.0},
    {"name": "scene_c", "seed": 303, "n_views": 4, "overlap": 0.50, "max_rotation": 5.0},
)


def _write(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise RuntimeError(f"could not write {path}")


def _score(result, case) -> tuple[float, float, float]:
    """Mean reprojection error, PSNR and SSIM against the known ground truth."""
    axis_x = np.linspace(0, VIEW_SIZE[0] - 1, 21)
    axis_y = np.linspace(0, VIEW_SIZE[1] - 1, 21)
    grid = np.stack(np.meshgrid(axis_x, axis_y), axis=-1).reshape(-1, 2)
    truth = reference_homographies(case)
    errors = [
        np.linalg.norm(
            transform_points(result.homographies[index], grid) - transform_points(truth[index], grid), axis=1
        )
        for index in range(1, len(case.views))
    ]
    reference = panorama_reference(case, result.canvas)
    valid = result.coverage > 0
    return (
        float(np.concatenate(errors).mean()),
        psnr(reference, result.panorama, valid),
        ssim(reference, result.panorama, valid),
    )


def _hard_paste(images, homographies, canvas) -> np.ndarray:
    """Overwrite earlier views with later ones: the seam that blending removes."""
    composite = np.zeros((canvas.height, canvas.width, 3), dtype=np.float32)
    for image, homography in zip(images, homographies):
        warped, mask = warp_image(image, homography, canvas)
        composite[mask > 0] = warped[mask > 0]
    return np.clip(composite, 0, 255).astype(np.uint8)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    panel = np.ascontiguousarray(image.copy())
    cv2.putText(panel, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def _comparison_strip() -> np.ndarray:
    """Crop the same seam region from an unblended, feather-blended and multiband panorama.

    This pair carries a deliberately strong exposure difference between the two
    views, so the seam is visible in the unblended version.
    """
    case = make_scene_case(
        seed=404,
        view_size=VIEW_SIZE,
        n_views=2,
        overlap=0.40,
        max_rotation_deg=2.0,
    )
    # Brighten the second view so the unblended seam is clearly visible.
    images = [case.views[0].image]
    images.append(np.clip(case.views[1].image.astype(np.float32) * 1.45 + 15.0, 0, 255).astype(np.uint8))
    case.views[1].image = images[1]
    feathered = stitch_images(images, blend_method="feather", crop=False)
    multiband = stitch_images(images, blend_method="multiband", crop=False)
    canvas = compute_canvas(feathered.homographies, [image.shape[1::-1] for image in images])
    baseline = _hard_paste(images, feathered.homographies, canvas)

    # Centre the crop on the column where the second view starts, so the seam runs
    # through the middle of every panel.
    _, second_mask = warp_image(images[1], feathered.homographies[1], canvas)
    middle_row = second_mask.shape[0] // 2
    seam_x = int(np.argmax(second_mask[middle_row] > 0))

    height, width = 200, 240
    x0 = max(0, min(canvas.width - width, seam_x - width // 2))
    y0 = max(0, min(canvas.height - height, canvas.height // 2 - height // 2))
    window = (slice(y0, y0 + height), slice(x0, x0 + width))

    panels = [
        _label(baseline[window], "no blending"),
        _label(feathered.panorama[window], "feather"),
        _label(multiband.panorama[window], "multiband"),
    ]
    separator = np.full((6, width, 3), 255, dtype=np.uint8)
    stacked = [panels[0], separator, panels[1], separator, panels[2]]
    return np.vstack(stacked)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for case_settings in CASES:
        name = case_settings["name"]
        case = make_scene_case(
            seed=case_settings["seed"],
            view_size=VIEW_SIZE,
            n_views=case_settings["n_views"],
            overlap=case_settings["overlap"],
            max_rotation_deg=case_settings["max_rotation"],
        )
        for index, view in enumerate(case.views):
            _write(OUTPUT_DIR / f"{name}_view_{index + 1}.jpg", view.image)

        feathered = stitch_images(case.images, blend_method="feather")
        _write(OUTPUT_DIR / f"{name}_panorama.jpg", feathered.panorama)

        error, psnr_value, ssim_value = _score(feathered, case)
        print(
            f"{name}: {case_settings['n_views']} views, overlap {case_settings['overlap']:.2f}, "
            f"panorama {feathered.panorama.shape[1]}x{feathered.panorama.shape[0]} px, "
            f"reprojection {error:.2f} px, PSNR {psnr_value:.2f} dB, SSIM {ssim_value:.3f}"
        )

        if name == "scene_b":
            _write(OUTPUT_DIR / "blending_comparison.jpg", _comparison_strip())

    total = sum(path.stat().st_size for path in OUTPUT_DIR.iterdir())
    print(f"results directory total size: {total / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
