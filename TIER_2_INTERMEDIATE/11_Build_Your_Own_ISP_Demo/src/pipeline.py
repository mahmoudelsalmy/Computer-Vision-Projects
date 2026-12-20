"""Compose the individual stages into one configurable pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import stages
from cfa import validate_pattern

DEFAULT_GAMMA = 1.0 / 2.2


@dataclass
class ISPConfig:
    """Settings for one pipeline run."""

    pattern: str = "RGGB"
    black_level: float = 0.0
    white_level: float = 255.0
    demosaic: str = "malvar"
    white_balance: str = "gray_world"
    white_balance_options: dict = field(default_factory=dict)
    gamma: float = DEFAULT_GAMMA
    color_matrix: np.ndarray | None = None
    sharpen_amount: float = 0.0
    sharpen_sigma: float = 1.0

    def __post_init__(self) -> None:
        self.pattern = validate_pattern(self.pattern)
        if self.demosaic not in stages.DEMOSAIC_METHODS:
            raise ValueError(
                f"unknown demosaic method {self.demosaic!r}; "
                f"expected one of {', '.join(stages.DEMOSAIC_METHODS)}"
            )
        if self.white_balance not in stages.WB_METHODS:
            raise ValueError(
                f"unknown white-balance method {self.white_balance!r}; "
                f"expected one of {', '.join(stages.WB_METHODS)}"
            )
        if self.gamma <= 0:
            raise ValueError(f"gamma exponent must be positive, got {self.gamma}")


@dataclass
class ISPRun:
    """The arrays produced by each stage, in pipeline order."""

    config: ISPConfig
    stages: dict[str, np.ndarray]

    @property
    def names(self) -> list[str]:
        return list(self.stages)

    def stage(self, name: str) -> np.ndarray:
        try:
            return self.stages[name]
        except KeyError:
            raise KeyError(f"no stage named {name!r}; recorded stages are {', '.join(self.stages)}") from None

    def final(self) -> np.ndarray:
        return list(self.stages.values())[-1]

    def final_uint8(self) -> np.ndarray:
        return stages.to_uint8(self.final())

    def as_uint8(self) -> dict[str, np.ndarray]:
        """Every stage quantised to 8-bit for display or saving."""
        return {name: stages.to_uint8(values) for name, values in self.stages.items()}


def run_pipeline(raw: np.ndarray, config: ISPConfig | None = None) -> ISPRun:
    """Run black level, demosaic, white balance, colour correction, gamma and sharpening."""
    settings = config or ISPConfig()
    mosaic = np.asarray(raw, dtype=np.float32)
    if mosaic.ndim != 2:
        raise ValueError(f"expected a single-channel raw mosaic, got shape {mosaic.shape}")
    validate_pattern(settings.pattern)
    if mosaic.shape[0] % 2 or mosaic.shape[1] % 2:
        raise ValueError(
            "a 2x2 CFA needs an even height and width; "
            f"got {mosaic.shape[0]}x{mosaic.shape[1]} (crop or pad the image first)"
        )

    recorded: dict[str, np.ndarray] = {"raw": mosaic}

    linear = stages.apply_black_level(mosaic, settings.black_level, settings.white_level)
    recorded["black_level"] = linear

    rgb = stages.demosaic(linear, settings.pattern, settings.demosaic)
    recorded["demosaic"] = rgb

    balanced = stages.white_balance(rgb, settings.white_balance, **settings.white_balance_options)
    recorded["white_balance"] = balanced

    corrected = stages.apply_color_correction(balanced, settings.color_matrix)
    recorded["colour_correction"] = corrected

    encoded = stages.apply_gamma(corrected, settings.gamma)
    recorded["gamma"] = encoded

    if settings.sharpen_amount > 0:
        recorded["sharpen"] = stages.unsharp_mask(
            encoded, sigma=settings.sharpen_sigma, amount=settings.sharpen_amount
        )

    return ISPRun(config=settings, stages=recorded)


STAGE_DESCRIPTIONS = {
    "raw": "Sensor mosaic: one colour per photosite, sensor scale.",
    "black_level": "Black pedestal removed and normalised to 0..1.",
    "demosaic": "Missing two colours per site interpolated (linear light).",
    "white_balance": "Per-channel gains remove the illuminant cast.",
    "colour_correction": "3x3 matrix maps sensor colour onto sRGB primaries.",
    "gamma": "Power-law display encoding; brightens mid-tones.",
    "sharpen": "Unsharp mask adds edge acutance (off by default).",
}
