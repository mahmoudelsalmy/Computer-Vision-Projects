"""Camera intrinsic calibration from planar chessboard views."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .markers import to_gray

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
_VALID_DISTORTION_LENGTHS = (0, 4, 5, 8, 12, 14)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics plus the lens distortion model used by OpenCV.

    ``image_size`` is ``(width, height)`` in pixels. ``rms_reprojection_error``
    is the root-mean-square reprojection error in pixels reported by
    ``cv2.calibrateCamera``; it is ``nan`` when the object was loaded from a
    file that did not record it.
    """

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    rms_reprojection_error: float = float("nan")
    num_views: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` if the calibration data is not usable."""
        matrix = np.asarray(self.camera_matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"camera_matrix must be 3x3, got shape {matrix.shape}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("camera_matrix contains non-finite values")
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            raise ValueError("focal lengths must be positive")

        distortion = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
        if distortion.size not in _VALID_DISTORTION_LENGTHS:
            raise ValueError(
                "dist_coeffs must have 0, 4, 5, 8, 12 or 14 elements, "
                f"got {distortion.size}"
            )
        if not np.all(np.isfinite(distortion)):
            raise ValueError("dist_coeffs contains non-finite values")

        if (
            not isinstance(self.image_size, (tuple, list))
            or len(self.image_size) != 2
            or any(int(side) <= 0 for side in self.image_size)
        ):
            raise ValueError("image_size must be a (width, height) pair of positive integers")

        rms = float(self.rms_reprojection_error)
        if np.isfinite(rms) and rms < 0.0:
            raise ValueError("rms_reprojection_error must not be negative")
        if not isinstance(self.num_views, int) or self.num_views < 0:
            raise ValueError("num_views must be a non-negative integer")

    @property
    def width(self) -> int:
        return int(self.image_size[0])

    @property
    def height(self) -> int:
        return int(self.image_size[1])

    @property
    def focal_length_px(self) -> float:
        return float((self.camera_matrix[0, 0] + self.camera_matrix[1, 1]) / 2.0)

    def project(self, points_3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """Project 3D points into the image with this camera model."""
        points = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
        projected, _ = cv2.projectPoints(
            points,
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            np.asarray(tvec, dtype=np.float64).reshape(3, 1),
            np.asarray(self.camera_matrix, dtype=np.float64),
            np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1),
        )
        return projected.reshape(-1, 2)

    def to_dict(self) -> dict:
        return {
            "camera_matrix": np.asarray(self.camera_matrix, dtype=np.float64).tolist(),
            "dist_coeffs": np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1).tolist(),
            "image_size": [self.width, self.height],
            "rms_reprojection_error": None
            if not np.isfinite(self.rms_reprojection_error)
            else float(self.rms_reprojection_error),
            "num_views": int(self.num_views),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraIntrinsics":
        if not isinstance(data, dict):
            raise ValueError("calibration data must be a JSON object")
        missing = {"camera_matrix", "dist_coeffs", "image_size"} - set(data)
        if missing:
            raise ValueError(f"calibration data is missing: {', '.join(sorted(missing))}")
        rms = data.get("rms_reprojection_error")
        return cls(
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1),
            image_size=tuple(int(side) for side in data["image_size"]),
            rms_reprojection_error=float("nan") if rms is None else float(rms),
            num_views=int(data.get("num_views", 0)),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CameraIntrinsics":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"calibration file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"calibration file is not valid JSON: {path} ({error})") from error
        return cls.from_dict(data)


def board_object_points(
    board_cols: int = 9, board_rows: int = 6, square_size: float = 0.025
) -> np.ndarray:
    """3D coordinates of the inner corners of a chessboard.

    ``board_cols`` and ``board_rows`` count inner corners, not squares. The
    board lies in the ``z = 0`` plane with corners ordered row by row, which
    is the order ``cv2.findChessboardCorners`` returns.
    """
    if board_cols < 3 or board_rows < 3:
        raise ValueError("a chessboard needs at least 3x3 inner corners")
    if not np.isfinite(square_size) or square_size <= 0.0:
        raise ValueError("square_size must be a positive length in metres")
    # ``cv2.calibrateCamera`` takes the object points as ``Point3f``; a
    # float64 array is rejected by the 4.13 and 4.14 bindings with
    # "objectPoints should contain vector of vectors of points of type
    # Point3f", so the grid is kept in single precision.
    grid = np.zeros((board_cols * board_rows, 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2)
    return grid * np.float32(square_size)


def find_board_corners(
    image: np.ndarray, board_cols: int = 9, board_rows: int = 6
) -> np.ndarray | None:
    """Return the (N, 1, 2) inner-corner array for one view, or ``None``."""
    gray = to_gray(image)
    pattern = (int(board_cols), int(board_rows))
    found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE)
    if not found:
        found, corners = cv2.findChessboardCorners(
            gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            return None
        corners = cv2.cornerSubPix(
            gray,
            corners,
            winSize=(11, 11),
            zeroZone=(-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4),
        )
    return np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2)


def calibrate_from_views(
    views: Sequence[np.ndarray],
    board_cols: int = 9,
    board_rows: int = 6,
    square_size: float = 0.025,
    min_views: int = 6,
) -> CameraIntrinsics:
    """Estimate intrinsics from a set of chessboard views.

    Views where the board is not found are skipped and reported through the
    ``num_views`` field of the result. At least ``min_views`` usable views are
    required, because a single view cannot separate focal length from depth.

    The returned camera model is the five-parameter OpenCV distortion model
    ``(k1, k2, p1, p2, k3)``. Tangential terms are left free: a set of views
    with too little board tilt will produce poorly conditioned estimates, and
    the RMS reprojection error is the signal for that.
    """
    if not views:
        raise ValueError("at least one calibration view is required")
    if min_views < 1:
        raise ValueError("min_views must be at least 1")

    object_template = board_object_points(board_cols, board_rows, square_size)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for index, view in enumerate(views):
        if not isinstance(view, np.ndarray) or view.size == 0:
            raise ValueError(f"view {index} is empty")
        gray = to_gray(view)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != image_size:
            raise ValueError(
                f"view {index} has size {gray.shape[1]}x{gray.shape[0]}, "
                f"expected {image_size[0]}x{image_size[1]}"
            )
        corners = find_board_corners(gray, board_cols, board_rows)
        if corners is None:
            continue
        object_points.append(object_template.copy())
        # Same reason as the object points: the image points go to
        # ``cv2.calibrateCamera`` as ``Point2f``.
        image_points.append(corners.astype(np.float32))

    if len(object_points) < min_views:
        raise ValueError(
            f"only {len(object_points)} of {len(views)} views contained a "
            f"{board_cols}x{board_rows} chessboard; at least {min_views} are required"
        )

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        flags=0,
    )
    return CameraIntrinsics(
        camera_matrix=camera_matrix,
        dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64).reshape(-1),
        image_size=image_size,
        rms_reprojection_error=float(rms),
        num_views=len(object_points),
    )


def calibrate_from_files(
    paths: Iterable[str | Path],
    board_cols: int = 9,
    board_rows: int = 6,
    square_size: float = 0.025,
    min_views: int = 6,
) -> CameraIntrinsics:
    """Load calibration views from disk and calibrate from them."""
    views = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"calibration view not found: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"could not read calibration view: {path}")
        views.append(image)
    return calibrate_from_views(views, board_cols, board_rows, square_size, min_views)


def list_view_files(directory: str | Path) -> list[Path]:
    """Return the image files in ``directory``, sorted by name."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"calibration view directory not found: {directory}")
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"no calibration images in {directory}")
    return files
