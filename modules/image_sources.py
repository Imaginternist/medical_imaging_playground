"""Synthetic and uploaded image preparation for the explorer."""

from __future__ import annotations

from typing import BinaryIO

import numpy as np
from PIL import Image, ImageDraw


IMAGE_SIZE = 256


def _as_float_array(image: Image.Image) -> np.ndarray:
    """Convert a Pillow image to normalized grayscale floating point."""
    grayscale = image.convert("L")
    return np.asarray(grayscale, dtype=np.float64) / 255.0


def prepare_uploaded_image(file_object: BinaryIO) -> np.ndarray:
    """Load, grayscale, and square-resize an uploaded image.

    Resizing makes all sampling controls comparable. It changes the uploaded
    image geometry, so this model should not be used for quantitative analysis.
    """
    with Image.open(file_object) as image:
        prepared = image.convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
        )
        return _as_float_array(prepared)


def _geometric_phantom() -> np.ndarray:
    """Create a simple phantom with broad contrast and sharp boundaries."""
    image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=18)
    draw = ImageDraw.Draw(image)
    draw.ellipse((24, 18, 232, 238), fill=68)
    draw.ellipse((54, 50, 142, 152), fill=178)
    draw.rectangle((146, 72, 218, 132), fill=118)
    draw.ellipse((87, 168, 147, 228), fill=225)
    draw.rectangle((164, 164, 207, 207), fill=35)
    return _as_float_array(image)


def _resolution_pattern() -> np.ndarray:
    """Create bars at several spatial frequencies plus a smooth intensity ramp."""
    array = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
    array[:, :] = np.linspace(0.08, 0.35, IMAGE_SIZE)[:, None]

    # Vertical bars become progressively narrower from left to right.
    starts_and_widths = [(18, 12), (74, 7), (118, 4), (154, 2), (184, 1)]
    for start, bar_width in starts_and_widths:
        for index in range(5):
            x0 = start + index * bar_width * 2
            array[38:130, x0 : x0 + bar_width] = 0.95

    # A soft disk adds low-frequency structure beside the high-frequency bars.
    yy, xx = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    disk = (yy - 192) ** 2 + (xx - 128) ** 2 <= 42**2
    array[disk] = 0.72
    return array


def make_builtin_image(name: str) -> np.ndarray:
    """Return one of the named, patient-free synthetic test images."""
    if name == "Geometric phantom":
        return _geometric_phantom()
    if name == "Resolution pattern":
        return _resolution_pattern()
    raise ValueError(f"Unknown built-in image: {name}")

