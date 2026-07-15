"""Numerical checks for the educational k-space operations."""

import unittest

import numpy as np

from modules.kspace import (
    add_kspace_spike,
    build_sampling_mask,
    fft2c,
    ifft2c,
    phase_encoding_mask,
)


class KSpaceTests(unittest.TestCase):
    def test_fft_inverse_round_trip(self) -> None:
        image = np.arange(64, dtype=float).reshape(8, 8) / 63
        reconstructed = ifft2c(fft2c(image))
        np.testing.assert_allclose(reconstructed.real, image, atol=1e-12)
        np.testing.assert_allclose(reconstructed.imag, 0, atol=1e-12)

    def test_factor_two_keeps_half_the_ky_lines_and_the_center(self) -> None:
        mask = phase_encoding_mask((8, 8), factor=2)
        self.assertEqual(int(mask.sum()), 32)
        self.assertTrue(np.all(mask[4, :] == 1))

    def test_combined_mask_is_binary(self) -> None:
        mask = build_sampling_mask(
            (16, 16),
            frequency_mode="Keep central",
            frequency_fraction=0.5,
            truncation_fraction=0.75,
            phase_encode_factor=2,
        )
        self.assertTrue(set(np.unique(mask)).issubset({0.0, 1.0}))
        self.assertGreater(mask.sum(), 0)
        self.assertLess(mask.sum(), mask.size)

    def test_spike_changes_only_one_sample(self) -> None:
        kspace = np.ones((8, 8), dtype=complex)
        corrupted = add_kspace_spike(kspace, 0.5, -0.5, strength=2.0)
        self.assertEqual(np.count_nonzero(corrupted != kspace), 1)


if __name__ == "__main__":
    unittest.main()

