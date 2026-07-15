"""Readable Fourier-space operations used by the K-space Explorer.

The functions in this file deliberately keep acquisition masks separate from
Fourier reconstruction. That separation mirrors an important MRI distinction:
choosing which samples to acquire is not the same as choosing how to reconstruct
an image from those samples.
"""

from __future__ import annotations

import numpy as np


def fft2c(image: np.ndarray) -> np.ndarray:
    """Return a centered, orthonormal 2-D discrete Fourier transform.

    ``ifftshift`` places the image origin where NumPy expects it, while
    ``fftshift`` moves zero spatial frequency to the displayed matrix center.
    Orthonormal scaling makes ``ifft2c(fft2c(image))`` reproduce the input.
    """
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image), norm="ortho"))


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Return the centered inverse 2-D discrete Fourier transform."""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace), norm="ortho"))


def log_magnitude(kspace: np.ndarray) -> np.ndarray:
    """Compress the large k-space dynamic range for display."""
    return np.log1p(np.abs(kspace))


def _central_square(shape: tuple[int, int], fraction: float) -> np.ndarray:
    """Create a binary mask containing a centered square of ``fraction`` width."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in the interval (0, 1]")

    height, width = shape
    kept_height = max(1, int(round(height * fraction)))
    kept_width = max(1, int(round(width * fraction)))
    y_start = (height - kept_height) // 2
    x_start = (width - kept_width) // 2

    mask = np.zeros(shape, dtype=float)
    mask[y_start : y_start + kept_height, x_start : x_start + kept_width] = 1.0
    return mask


def frequency_region_mask(
    shape: tuple[int, int], mode: str = "Keep all", fraction: float = 1.0
) -> np.ndarray:
    """Keep all, central, or peripheral spatial frequencies."""
    if mode == "Keep all":
        return np.ones(shape, dtype=float)

    central = _central_square(shape, fraction)
    if mode == "Keep central":
        return central
    if mode == "Keep peripheral":
        return 1.0 - central
    raise ValueError(f"Unknown frequency mode: {mode}")


def phase_encoding_mask(shape: tuple[int, int], factor: int = 1) -> np.ndarray:
    """Keep every ``factor``-th ky row, centered on the k-space origin.

    Rows represent the phase-encoding direction in this educational convention.
    The offset ensures the central ky row is retained. No autocalibration region
    is added because this explorer demonstrates direct zero-filled reconstruction.
    """
    if factor < 1:
        raise ValueError("factor must be at least 1")

    height, width = shape
    mask = np.zeros(shape, dtype=float)
    center_row = height // 2
    row_indices = np.arange(height)
    mask[(row_indices - center_row) % factor == 0, :] = 1.0
    return mask


def build_sampling_mask(
    shape: tuple[int, int],
    frequency_mode: str = "Keep all",
    frequency_fraction: float = 1.0,
    truncation_fraction: float = 1.0,
    phase_encode_factor: int = 1,
) -> np.ndarray:
    """Combine independent sampling decisions into one binary mask."""
    region = frequency_region_mask(shape, frequency_mode, frequency_fraction)
    truncation = _central_square(shape, truncation_fraction)
    undersampling = phase_encoding_mask(shape, phase_encode_factor)
    return region * truncation * undersampling


def apply_sampling(kspace: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Set unselected k-space samples to zero."""
    if kspace.shape != mask.shape:
        raise ValueError("k-space and mask must have the same shape")
    return kspace * mask


def add_kspace_spike(
    kspace: np.ndarray,
    ky_position: float,
    kx_position: float,
    strength: float,
    reference_kspace: np.ndarray | None = None,
) -> np.ndarray:
    """Add one localized complex-data error to a copy of k-space.

    Positions range from -1 (negative edge) through 0 (center) to +1
    (positive edge). Strength is measured against the maximum magnitude of the
    reference k-space so the control remains meaningful across input images.
    """
    if not -1 <= ky_position <= 1 or not -1 <= kx_position <= 1:
        raise ValueError("spike positions must lie in [-1, 1]")
    if strength < 0:
        raise ValueError("strength must be non-negative")

    height, width = kspace.shape
    center_y, center_x = height // 2, width // 2
    y = int(np.clip(round(center_y + ky_position * (height // 2 - 1)), 0, height - 1))
    x = int(np.clip(round(center_x + kx_position * (width // 2 - 1)), 0, width - 1))

    reference = kspace if reference_kspace is None else reference_kspace
    amplitude = strength * float(np.max(np.abs(reference)))
    corrupted = kspace.copy()
    corrupted[y, x] += amplitude
    return corrupted

