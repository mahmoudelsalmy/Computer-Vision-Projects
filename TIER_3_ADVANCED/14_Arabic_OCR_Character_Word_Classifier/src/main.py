"""Project entry point: segment an image into character units and classify them.

Usage:
    python src/main.py path/to/image.png [--model models/arabic_char_cnn.pt] [--json]

The image may be a single isolated character or a line of separate characters.
Arabic letters that are joined inside a word form a single connected region and
are not split by this pipeline; see the README for the scope discussion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import load_model  # noqa: E402
from src.pipeline import classify_image_path, draw_predictions  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment and classify Arabic character images")
    parser.add_argument("image", help="input image path")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "arabic_char_cnn.pt"))
    parser.add_argument("--min-area", type=int, default=20, help="minimum ink blob area in pixels")
    parser.add_argument("--method", choices=["otsu", "adaptive"], default="otsu")
    parser.add_argument("--no-group", action="store_true",
                        help="do not attach detached dots to their letter body")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--save-visualisation", default=None,
                        help="write an annotated copy of the input to this path")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    model, classes = load_model(args.model)
    result = classify_image_path(
        args.image,
        model,
        classes,
        method=args.method,
        min_area=args.min_area,
        group=not args.no_group,
    )

    if args.json:
        payload = {
            "image": str(args.image),
            "components": result["components"],
            "units": result["units"],
            "text": result["text"],
            "predictions": result["predictions"],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"connected components: {result['components']}")
        print(f"character units: {result['units']}")
        for item in result["predictions"]:
            print(
                f"  x={item['x']:4d} y={item['y']:4d} w={item['w']:3d} h={item['h']:3d} "
                f"label={item['label']:2d} char={item['char']} ({item['name']}) "
                f"confidence={item['confidence']:.3f}"
            )
        print(f"text: {result['text']}")

    if args.save_visualisation:
        image = cv2.imread(args.image, cv2.IMREAD_COLOR)
        canvas = draw_predictions(image, result)
        Path(args.save_visualisation).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.save_visualisation, canvas)
        print(f"wrote {args.save_visualisation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
