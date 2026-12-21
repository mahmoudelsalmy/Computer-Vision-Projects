#!/usr/bin/env python3
"""Plot the benchmark results written by ``scripts/benchmark.py``.

Usage:
    python scripts/plot_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"benchmark results not found: {path}; run scripts/benchmark.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("docs/results/benchmark_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/results"))
    args = parser.parse_args(argv)

    payload = _load(args.results)
    cells = payload["cells"]
    metadata = payload["metadata"]
    distances = sorted({cell["distance_m"] for cell in cells})
    angles = sorted({cell["yaw_deg"] for cell in cells})

    def series(angle: float, key: str) -> list[float]:
        return [
            next(
                cell[key]
                for cell in cells
                if cell["distance_m"] == distance and cell["yaw_deg"] == angle
            )
            for distance in distances
        ]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    for angle in angles:
        axis.plot(distances, [100.0 * value for value in series(angle, "detection_rate")], marker="o", label=f"{int(angle)} deg")
    axis.set_xlabel("marker distance (m)")
    axis.set_ylabel("detection rate (%)")
    axis.set_ylim(-5, 105)
    axis.grid(alpha=0.3)
    axis.set_title(
        f"Detection rate vs distance and viewing angle\n"
        f"{metadata['dictionary']} marker, {metadata['marker_length_m'] * 100:.0f} cm, seed {metadata['seed']}",
        fontsize=10,
    )
    axis.legend(title="viewing angle", fontsize=8, title_fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(args.output_dir / "05_benchmark_detection_rate.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    for angle in angles:
        axis.plot(distances, series(angle, "median_rotation_error_deg"), marker="o", label=f"{int(angle)} deg")
    axis.set_xlabel("marker distance (m)")
    axis.set_ylabel("median rotation error (deg)")
    axis.set_yscale("log")
    axis.grid(alpha=0.3, which="both")
    axis.set_title(
        f"Pose rotation error vs distance and viewing angle\n"
        f"median over 3 markers per cell, seed {metadata['seed']}",
        fontsize=10,
    )
    axis.legend(title="viewing angle", fontsize=8, title_fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(args.output_dir / "06_benchmark_rotation_error.png")
    plt.close(figure)

    for name in ("05_benchmark_detection_rate.png", "06_benchmark_rotation_error.png"):
        path = args.output_dir / name
        print(f"wrote {path} ({path.stat().st_size // 1024} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
