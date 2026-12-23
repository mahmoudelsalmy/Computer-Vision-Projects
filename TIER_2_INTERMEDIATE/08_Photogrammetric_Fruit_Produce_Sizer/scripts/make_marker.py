"""Write the reference marker at its true printed size.

The capture protocol needs a printed square of a known side length on the same
plane as the produce. Printing one from a browser is where the size usually
goes wrong: "fit to page" scales it, and the pipeline then measures everything
against a marker that is not the size it was told.

This script writes a PNG at a chosen print resolution, so a print at 100 %
scale gives the requested physical size. It also writes a plain black square
for the ``--marker square`` path, which needs no dictionary.

    python scripts/make_marker.py --side-mm 50 --dpi 300 --out marker_50mm.png
    python scripts/make_marker.py --shape square --side-mm 50 --out square_50mm.png

After printing, measure the black square with a ruler. If it is not the side
length asked for, pass the measured value to ``--marker-side-mm`` instead of
reprinting; the pipeline calibrates from what is actually on the paper.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SIDE_MM = 50.0
DEFAULT_DPI = 300


def pixels_for(side_mm: float, dpi: int) -> int:
    """Pixels needed for ``side_mm`` at ``dpi``, rounded to the nearest pixel."""
    return max(8, int(round(side_mm / 25.4 * dpi)))


def aruco_marker(side_px: int, marker_id: int, dictionary_name: str) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    return cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)


def square_marker(side_px: int) -> np.ndarray:
    return np.zeros((side_px, side_px), dtype=np.uint8)


def add_quiet_zone(image: np.ndarray, border_px: int) -> np.ndarray:
    """Pad with white. ArUco detection needs a quiet zone, and paper is not one."""
    if border_px <= 0:
        return image
    return cv2.copyMakeBorder(image, border_px, border_px, border_px, border_px,
                              cv2.BORDER_CONSTANT, value=255)


def write_with_dpi(image: np.ndarray, path: Path, dpi: int) -> bool:
    """Write ``image`` with a dpi tag so a print dialog defaults to its true size.

    PNG dpi lives in a pHYs chunk. OpenCV cannot write it, so it is added here
    directly; a reader that ignores it still prints at the pixel size, which is
    why the script also prints the expected millimetres for the given dpi.
    """
    if not cv2.imwrite(str(path), image):
        return False
    ppm = int(round(dpi / 0.0254))
    body = b"pHYs" + ppm.to_bytes(4, "big") + ppm.to_bytes(4, "big") + b"\x01"
    chunk = len(body[4:]).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")
    data = path.read_bytes()
    marker = data.index(b"IDAT") - 4
    path.write_bytes(data[:marker] + chunk + data[marker:])
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side-mm", type=float, default=DEFAULT_SIDE_MM,
                        help=f"printed side length in millimetres (default {DEFAULT_SIDE_MM:g})")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                        help=f"print resolution the PNG is sized for (default {DEFAULT_DPI})")
    parser.add_argument("--shape", choices=("aruco", "square"), default="aruco",
                        help="ArUco marker, or a plain black square for --marker square")
    parser.add_argument("--marker-id", type=int, default=0, help="ArUco marker id (default 0)")
    parser.add_argument("--dictionary", default="DICT_4X4_50",
                        help="ArUco dictionary name (default DICT_4X4_50)")
    parser.add_argument("--border-mm", type=float, default=5.0,
                        help="white quiet zone around the marker in millimetres (default 5)")
    parser.add_argument("--out", type=Path, default=Path("marker_50mm.png"))
    args = parser.parse_args(argv)

    side_px = pixels_for(args.side_mm, args.dpi)
    image = (aruco_marker(side_px, args.marker_id, args.dictionary)
             if args.shape == "aruco" else square_marker(side_px))
    image = add_quiet_zone(image, pixels_for(args.border_mm, args.dpi))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not write_with_dpi(image, args.out, args.dpi):
        print(f"error: could not write {args.out}", flush=True)
        return 1

    print(f"{args.out}: {image.shape[1]} x {image.shape[0]} px at {args.dpi} dpi; "
          f"the black square is {side_px} px = {side_px / args.dpi * 25.4:.2f} mm on paper")
    print("print at 100 % scale, never 'fit to page', then measure the black square.")
    print(f"if it is not {args.side_mm:g} mm, pass the measured value to "
          f"--marker-side-mm instead of reprinting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
