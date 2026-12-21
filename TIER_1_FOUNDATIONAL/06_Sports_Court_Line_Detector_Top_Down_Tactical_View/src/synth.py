"""Synthetic court scenes with an exactly known camera pose.

Because the camera pose is chosen here, the projection of the court onto the
image is known in closed form: the ground-truth corners are the projection of
the court's real corners and the ground-truth top-down view is the court drawn
at its regulation proportions. That makes every benchmark number below a
comparison against an exact reference rather than against a hand label.

The camera is a pinhole model with the court on the plane ``z = 0``:

    x_image = K [R | t] X_world,   K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]

so the induced ground-plane mapping is the homography ``K [r1 r2 t]``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import court
import geometry

#: Height of the net at the posts and at the centre, ITF Rules of Tennis 2023,
#: Rule 2 ("The Net"): 1.07 m at the posts, 0.914 m at the centre.
NET_HEIGHT_POSTS_M = 1.07
NET_HEIGHT_CENTRE_M = 0.914

#: Width of the run-off area painted in the court surface, in metres.
APRON_MARGIN_M = 6.0
#: How far the rendered scene extends past the doubles court, in metres.
SCENE_MARGIN_M = 20.0

DIFFICULTY_PRESETS = {
    "easy": dict(wear=0.04, clutter=2, noise_sigma=1.5, blur=0, net_probability=0.3),
    "medium": dict(wear=0.14, clutter=7, noise_sigma=3.0, blur=3, net_probability=0.6),
    "hard": dict(wear=0.30, clutter=14, noise_sigma=5.0, blur=5, net_probability=0.8),
}


@dataclass
class CameraPose:
    """A pinhole camera looking at the court from the stands."""

    position: np.ndarray        # metres, world frame
    target: np.ndarray          # metres, point the optical axis hits
    focal_px: float
    image_size: tuple[int, int]  # (width, height)
    roll_deg: float = 0.0
    principal_point: tuple[float, float] | None = None

    def intrinsic(self) -> np.ndarray:
        width, height = self.image_size
        cx, cy = self.principal_point or (width / 2.0, height / 2.0)
        return np.array([[self.focal_px, 0.0, cx],
                         [0.0, self.focal_px, cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    def rotation(self) -> np.ndarray:
        """World-to-camera rotation, camera axes x right, y down, z forward."""
        forward = self.target - self.position
        norm = np.linalg.norm(forward)
        if norm < 1e-9:
            raise ValueError("camera position and target coincide")
        forward = forward / norm
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            raise ValueError("camera looks straight down; roll is undefined")
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        if abs(self.roll_deg) > 1e-9:
            angle = np.deg2rad(self.roll_deg)
            right, down = (np.cos(angle) * right + np.sin(angle) * down,
                           -np.sin(angle) * right + np.cos(angle) * down)
        return np.stack([right, down, forward])

    def projection_matrix(self) -> np.ndarray:
        rotation = self.rotation()
        translation = -rotation @ self.position
        return self.intrinsic() @ np.hstack([rotation, translation.reshape(3, 1)])

    def ground_homography(self) -> np.ndarray:
        """Homography from court-plane metres to image pixels."""
        rotation = self.rotation()
        intrinsic = self.intrinsic()
        translation = -rotation @ self.position
        return intrinsic @ np.hstack([rotation[:, :2], translation.reshape(3, 1)])

    def project(self, points_xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        projected = (self.projection_matrix() @ np.hstack([pts, np.ones((len(pts), 1))]).T).T
        return projected[:, :2] / projected[:, 2:3]


@dataclass
class SyntheticScene:
    """One rendered frame together with everything known about it."""

    image: np.ndarray
    gt_corners: np.ndarray          # (4, 2) image pixels, TL, TR, BR, BL
    gt_topdown: np.ndarray          # canonical top-down reference
    gt_homography: np.ndarray       # image pixels -> canonical canvas
    pose: CameraPose
    difficulty: str
    seed: int
    params: dict = field(default_factory=dict)


def sample_pose(rng: np.random.Generator,
                image_size: tuple[int, int] = (1280, 720),
                max_attempts: int = 300) -> CameraPose:
    """Draw a camera pose that keeps the whole court inside the frame.

    Poses sit behind a baseline, 4-18 m up, with a focal length in a normal
    lens range; the aim point and the roll are jittered. Candidates that put a
    corner outside the frame, or that squash the court into a sliver, are
    rejected so that every case is a view a human would call a court photo.
    """
    width, height = image_size
    for _ in range(max_attempts):
        back = rng.uniform(1.0, 13.0)
        side = rng.uniform(-5.0, 5.0)
        elevation = rng.uniform(4.0, 18.0)
        position = np.array([-back, court.COURT_WIDTH_M / 2.0 + side, elevation])
        target = np.array([
            rng.uniform(0.30, 0.75) * court.COURT_LENGTH_M,
            rng.uniform(0.30, 0.70) * court.COURT_WIDTH_M,
            0.0,
        ])
        pose = CameraPose(
            position=position,
            target=target,
            focal_px=rng.uniform(0.70, 1.45) * width,
            image_size=image_size,
            roll_deg=float(rng.uniform(-3.0, 3.0)),
            principal_point=(width / 2.0 + rng.uniform(-0.04, 0.04) * width,
                             height / 2.0 + rng.uniform(-0.04, 0.04) * height),
        )
        if _pose_is_usable(pose):
            return pose
    raise RuntimeError("could not sample a usable camera pose")


def _pose_is_usable(pose: CameraPose, margin_px: float = 8.0) -> bool:
    width, height = pose.image_size
    corners = pose.project(np.hstack([court.corner_world_points(),
                                      np.zeros((4, 1))]))
    if not np.all(np.isfinite(corners)):
        return False
    inside = ((corners[:, 0] > margin_px) & (corners[:, 0] < width - margin_px)
              & (corners[:, 1] > margin_px) & (corners[:, 1] < height - margin_px))
    if not inside.all():
        return False
    ordered = _order(corners)
    area = abs(cv2.contourArea(ordered.astype(np.float32)))
    if not 0.10 * width * height <= area <= 0.92 * width * height:
        return False
    sides = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if sides.min() < 90.0:
        return False
    return True


def render_scene(seed: int,
                 image_size: tuple[int, int] = (1280, 720),
                 difficulty: str = "medium") -> SyntheticScene:
    """Render one synthetic frame with its ground truth.

    The same seed always produces the same scene, so a benchmark run is exactly
    reproducible from its seed and case index.
    """
    if difficulty not in DIFFICULTY_PRESETS:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    params = dict(DIFFICULTY_PRESETS[difficulty])
    rng = np.random.default_rng(seed)

    pose = sample_pose(rng, image_size)
    surface_bgr = _sample_surface_colour(rng)
    line_bgr = np.array([rng.integers(215, 250) for _ in range(3)], dtype=np.uint8)

    scale = _pixels_per_metre_near_centre(pose)
    template_ppm = float(np.clip(round(scale), 25.0, 100.0))
    apron = _render_apron(rng, template_ppm, surface_bgr, line_bgr, params)

    # template pixel -> world metres -> image pixels
    to_world = np.array([[1.0 / template_ppm, 0.0, -SCENE_MARGIN_M],
                         [0.0, 1.0 / template_ppm, -SCENE_MARGIN_M],
                         [0.0, 0.0, 1.0]], dtype=np.float64)
    warp = pose.ground_homography() @ to_world
    image = _warp_supersampled(apron, warp, image_size)

    if rng.random() < params["net_probability"]:
        image = _draw_net(image, pose, rng)

    image = _photometric(image, rng, params)

    flipped = bool(rng.random() < 0.5)
    if flipped:
        image = cv2.flip(image, 1)

    projected = pose.project(np.hstack([court.corner_world_points(), np.zeros((4, 1))]))
    if flipped:
        projected = projected.copy()
        projected[:, 0] = (image_size[0] - 1) - projected[:, 0]
    # Ground truth in world order: (0,0), (L,0), (L,W), (0,W) map to the canvas
    # corners in the same order, so this is the true rectification.
    gt_corners = projected.astype(np.float32)

    return SyntheticScene(
        image=image,
        gt_corners=gt_corners,
        gt_topdown=court.render_court_template(
            court.DEFAULT_PIXELS_PER_METRE, tuple(int(c) for c in surface_bgr),
            tuple(int(c) for c in line_bgr)),
        gt_homography=geometry.homography_from_quads(gt_corners, court.canvas_corner_points()),
        pose=pose,
        difficulty=difficulty,
        seed=seed,
        params={"template_ppm": template_ppm,
                "surface_bgr": [int(c) for c in surface_bgr],
                "flipped": flipped},
    )


def _warp_supersampled(source: np.ndarray, warp: np.ndarray,
                       image_size: tuple[int, int], factor: int = 2) -> np.ndarray:
    """Project the world-space render into the frame without aliasing.

    A line at the far end of the court is well under a pixel wide once it is
    projected, so a single bilinear sample drops it in places and leaves it as a
    dashed streak. Rendering at ``factor`` times the output resolution and then
    area-averaging keeps such a line continuous and faint, which is what the
    camera would actually record.
    """
    width, height = image_size
    scale = np.diag([float(factor), float(factor), 1.0])
    large = cv2.warpPerspective(source, scale @ warp,
                                (width * factor, height * factor),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(large, (width, height), interpolation=cv2.INTER_AREA)


def _sample_surface_colour(rng: np.random.Generator) -> np.ndarray:
    """Pick a plausible hard-court or clay surface colour in BGR."""
    choices = [
        (74, 118, 74),    # green hard court
        (128, 92, 58),    # blue hard court
        (70, 104, 132),   # teal
        (86, 86, 96),     # grey-blue
        (66, 84, 148),    # red clay
        (96, 132, 104),   # pale green
    ]
    base = np.array(choices[int(rng.integers(len(choices)))], dtype=np.float64)
    jitter = rng.normal(0.0, 9.0, size=3)
    return np.clip(base + jitter, 25, 235).astype(np.uint8)


def _render_apron(rng: np.random.Generator,
                  pixels_per_metre: float,
                  surface_bgr: np.ndarray,
                  line_bgr: np.ndarray,
                  params: dict) -> np.ndarray:
    """Draw the court, its run-off surface and the ground beyond, in metres."""
    length = court.COURT_LENGTH_M + 2 * SCENE_MARGIN_M
    width = court.COURT_WIDTH_M + 2 * SCENE_MARGIN_M
    canvas_w = int(round(length * pixels_per_metre))
    canvas_h = int(round(width * pixels_per_metre))
    offset = SCENE_MARGIN_M * pixels_per_metre

    # Ground beyond the run-off area, then the painted apron over it.
    image = _texture(rng, canvas_h, canvas_w,
                     np.array([96, 96, 100], dtype=np.float64), 0.05)
    surface = _texture(rng, canvas_h, canvas_w, surface_bgr.astype(np.float64), 0.05)
    apron_w = (court.COURT_LENGTH_M + 2 * APRON_MARGIN_M) * pixels_per_metre
    apron_h = (court.COURT_WIDTH_M + 2 * APRON_MARGIN_M) * pixels_per_metre
    x0 = int(round(offset - APRON_MARGIN_M * pixels_per_metre))
    y0 = int(round(offset - APRON_MARGIN_M * pixels_per_metre))
    image[y0:y0 + int(round(apron_h)), x0:x0 + int(round(apron_w))] = \
        surface[y0:y0 + int(round(apron_h)), x0:x0 + int(round(apron_w))]

    # Painted lines with wear.
    line_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    thickness = max(1, int(round(court.LINE_WIDTH_M * pixels_per_metre)))
    for start, end in court.court_segments():
        p0 = _world_to_template(start, pixels_per_metre, offset)
        p1 = _world_to_template(end, pixels_per_metre, offset)
        cv2.line(line_mask, p0, p1, 255, thickness, cv2.LINE_AA)
    survival = _wear_field(rng, canvas_h, canvas_w, float(params["wear"]))
    paint = (line_mask.astype(np.float32) / 255.0) * survival
    paint = cv2.GaussianBlur(paint, (3, 3), 0.6)
    image = (image * (1.0 - paint[..., None]) + line_bgr.astype(np.float64) * paint[..., None])

    # Clutter: objects on the apron and extra markings outside the court.
    image = _add_clutter(image, rng, int(params["clutter"]), pixels_per_metre,
                         offset, line_bgr)
    return np.clip(image, 0, 255).astype(np.uint8)


def _texture(rng: np.random.Generator, height: int, width: int,
             base: np.ndarray, amplitude: float) -> np.ndarray:
    """Low-frequency shading plus per-pixel grain."""
    small = rng.normal(1.0, amplitude, size=(max(2, height // 24), max(2, width // 24)))
    field = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), 6.0)[..., None]
    image = base[None, None, :] * field
    grain = rng.normal(0.0, 4.0, size=(height, width, 3))
    return np.clip(image + grain, 0, 255)


def _wear_field(rng: np.random.Generator, height: int, width: int,
                amount: float) -> np.ndarray:
    """Fraction of paint still visible at each pixel, in ``[0, 1]``."""
    survival = np.ones((height, width), dtype=np.float32)
    if amount <= 0:
        return survival
    count = int(round(amount * 140))
    for _ in range(count):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (int(rng.integers(3, max(4, width // 14))),
                int(rng.integers(2, max(3, height // 22))))
        cv2.ellipse(survival, centre, axes, float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(0.35, 1.0)), -1)
    return np.clip(survival, 0.0, 1.0)


def _add_clutter(image: np.ndarray, rng: np.random.Generator, count: int,
                 pixels_per_metre: float, offset: float,
                 line_bgr: np.ndarray) -> np.ndarray:
    """Scatter objects around the court and a few stray markings.

    Objects are sized in metres and kept off the playing surface, apart from the
    occasional shadow or ball that a real photograph would contain. They are
    there to break the detector, not to decorate the frame.
    """
    height, width = image.shape[:2]
    court_rect = (offset, offset,
                  court.COURT_LENGTH_M * pixels_per_metre,
                  court.COURT_WIDTH_M * pixels_per_metre)

    for _ in range(count):
        kind = rng.random()
        centre = _sample_clutter_centre(rng, width, height, court_rect, kind < 0.15)
        if centre is None:
            continue
        cx, cy = centre

        if kind < 0.45:
            # An object standing on or beside the apron: person, bench, bag.
            object_w = rng.uniform(0.4, 2.2) * pixels_per_metre
            object_h = rng.uniform(0.4, 1.9) * pixels_per_metre
            colour = rng.integers(25, 215, size=3).tolist()
            overlay = image.copy()
            cv2.rectangle(overlay, (int(cx - object_w / 2), int(cy - object_h / 2)),
                          (int(cx + object_w / 2), int(cy + object_h / 2)), colour, -1)
            cv2.addWeighted(overlay, 0.9, image, 0.1, 0, dst=image)
        elif kind < 0.72:
            # A stray painted marking outside the doubles court.
            theta = float(rng.uniform(0, np.pi))
            length_px = float(rng.uniform(2.5, 9.0) * pixels_per_metre)
            p0 = (int(cx - length_px * np.cos(theta) / 2), int(cy - length_px * np.sin(theta) / 2))
            p1 = (int(cx + length_px * np.cos(theta) / 2), int(cy + length_px * np.sin(theta) / 2))
            cv2.line(image, p0, p1, line_bgr.tolist(),
                     max(1, int(round(pixels_per_metre * court.LINE_WIDTH_M))), cv2.LINE_AA)
        else:
            # A soft shadow or a puddle.
            overlay = image.copy()
            axes = (int(rng.uniform(0.8, 3.5) * pixels_per_metre),
                    int(rng.uniform(0.6, 2.0) * pixels_per_metre))
            cv2.ellipse(overlay, (int(cx), int(cy)), axes, float(rng.uniform(0, 180)),
                        0, 360, (25, 25, 28), -1)
            cv2.addWeighted(overlay, 0.3, image, 0.7, 0, dst=image)
    return image


def _sample_clutter_centre(rng: np.random.Generator, width: int, height: int,
                           court_rect: tuple[float, float, float, float],
                           allow_on_court: bool) -> tuple[float, float] | None:
    """Pick a position, keeping clear of the playing surface unless allowed."""
    x0, y0, w, h = court_rect
    for _ in range(12):
        cx = float(rng.uniform(0, width))
        cy = float(rng.uniform(0, height))
        inside = (x0 - 0.4 * w < cx < x0 + 1.4 * w) and (y0 - 0.6 * h < cy < y0 + 1.6 * h)
        if not inside or allow_on_court:
            return cx, cy
    return None


def _draw_net(image: np.ndarray, pose: CameraPose, rng: np.random.Generator) -> np.ndarray:
    """Draw the net as a translucent band between its base and its top cord."""
    net_x = court.NET_X_M
    span = np.linspace(-1.2, court.COURT_WIDTH_M + 1.2, 40)
    base = np.stack([np.full_like(span, net_x), span, np.zeros_like(span)], axis=1)
    height = np.interp(span, [span[0], court.COURT_WIDTH_M / 2.0, span[-1]],
                       [NET_HEIGHT_POSTS_M, NET_HEIGHT_CENTRE_M, NET_HEIGHT_POSTS_M])
    top = np.stack([np.full_like(span, net_x), span, height], axis=1)

    base_px = pose.project(base)
    top_px = pose.project(top)
    if not (np.all(np.isfinite(base_px)) and np.all(np.isfinite(top_px))):
        return image

    polygon = np.vstack([top_px, base_px[::-1]]).astype(np.int32)
    overlay = image.copy()
    cv2.fillPoly(overlay, [polygon], (28, 30, 34))
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, dst=image)

    mesh = image.copy()
    for fraction in np.linspace(0.0, 1.0, 14):
        points = (top_px * (1 - fraction) + base_px * fraction).astype(np.int32)
        cv2.polylines(mesh, [points], False, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.addWeighted(mesh, 0.25, image, 0.75, 0, dst=image)
    return image


def _photometric(image: np.ndarray, rng: np.random.Generator, params: dict) -> np.ndarray:
    """Exposure gradient, defocus, grain and a mild vignette."""
    height, width = image.shape[:2]
    gain = 1.0 + 0.10 * np.linspace(-1, 1, width)[None, :, None] \
        + 0.06 * np.linspace(-1, 1, height)[:, None, None]
    out = image.astype(np.float32) * gain * float(rng.uniform(0.88, 1.12))

    if params["blur"]:
        size = int(params["blur"])
        out = cv2.GaussianBlur(out, (size, size), 0)

    yy, xx = np.mgrid[0:height, 0:width]
    radius = ((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / (width * height / 4.0)
    out *= (1.0 - 0.16 * radius)[..., None]

    out += rng.normal(0.0, float(params["noise_sigma"]), size=out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _pixels_per_metre_near_centre(pose: CameraPose) -> float:
    """Local image scale at the centre of the court, in pixels per metre."""
    centre = np.array([[court.COURT_LENGTH_M / 2.0, court.COURT_WIDTH_M / 2.0, 0.0],
                       [court.COURT_LENGTH_M / 2.0 + 1.0, court.COURT_WIDTH_M / 2.0, 0.0],
                       [court.COURT_LENGTH_M / 2.0, court.COURT_WIDTH_M / 2.0 + 1.0, 0.0]])
    projected = pose.project(centre)
    jacobian = np.stack([projected[1] - projected[0], projected[2] - projected[0]], axis=1)
    return float(np.sqrt(abs(np.linalg.det(jacobian))))


def _world_to_template(point: tuple[float, float], pixels_per_metre: float,
                       offset: float) -> tuple[int, int]:
    return (int(round(point[0] * pixels_per_metre + offset)),
            int(round(point[1] * pixels_per_metre + offset)))


def _order(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    return np.array([pts[np.argmin(sums)], pts[np.argmin(diffs)],
                     pts[np.argmax(sums)], pts[np.argmax(diffs)]])
