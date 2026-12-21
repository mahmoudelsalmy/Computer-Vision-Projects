"""Marker-anchored augmented-reality exhibit guide.

The package is split into the four stages of the pipeline:

``markers``
    ArUco dictionary handling, marker detection and marker geometry.
``calibration``
    Camera intrinsics estimated from planar chessboard views.
``pose``
    Planar pose estimation (solvePnP) for a detected marker.
``overlay``
    Exhibit content projected through the estimated pose, so that it is
    anchored to the marker instead of being drawn at fixed screen positions.
``synthetic``
    A deterministic renderer used for the benchmark, the tests and the
    example frames in ``docs/results``.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
