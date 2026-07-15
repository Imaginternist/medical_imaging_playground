# Medical Imaging Playground

Medical Imaging Playground is an interactive companion to a longer Notion-based
medical imaging curriculum. The Notion material remains the home for physical
principles, mathematical derivations, and clinical interpretation. This project
lets readers change a small number of parameters and observe how an image is
represented, sampled, corrupted, and reconstructed.

Phase 1 is a **K-space Explorer** built with Python, Streamlit, NumPy, Pillow,
and Matplotlib. The code is intentionally compact and explicit so that each
operation can be traced from the interface to the underlying Fourier transform,
sampling mask, and inverse transform.

> This is a simplified educational model, not a complete MRI scanner simulation
> and not a clinical image-processing tool. Do not upload identifiable patient
> images.

## Why this project exists

K-space is often introduced as an abstract grid. Static figures can show where
low and high spatial frequencies lie, but they do not let a learner test how a
specific sampling decision changes the reconstructed image. This explorer makes
that connection visible while preserving several important distinctions:

- MRI acquisition fills k-space through gradient encoding; this app starts with
  an already formed image and computes its discrete Fourier transform.
- A sampling mask determines which data are retained; it is separate from the
  reconstruction method.
- The current reconstruction is a direct, zero-filled inverse FFT. It is not an
  acceleration or artifact-correction algorithm.

## Phase 1: K-space Explorer

The app accepts either of two reproducible synthetic test images or a user-uploaded
image. Uploads are converted to grayscale and resized to 256 × 256 pixels. It
displays:

1. the original image;
2. the log-magnitude of the modified k-space data;
3. the combined sampling mask;
4. the magnitude image after inverse FFT reconstruction; and
5. an absolute pixel-wise difference map.

Interactive operations include:

- **Central k-space masking:** retains a square around the k-space origin. This
  emphasizes slowly varying spatial structure while discarding fine detail.
- **Peripheral k-space masking:** removes the central square and retains higher
  spatial frequencies. Boundaries remain prominent, but overall intensity and
  broad contrast information are disrupted.
- **Symmetric truncation:** retains a reduced central Fourier bandwidth. This
  lowers represented spatial resolution and can produce ringing at sharp edges.
- **Phase-encoding undersampling:** retains every R-th `ky` row. Direct IFFT of
  this periodically undersampled data produces aliasing; no coil sensitivities
  or parallel-imaging reconstruction are included.
- **Single k-space spike:** adds a localized error with adjustable `kx`, `ky`,
  and amplitude. A point-like Fourier error produces a spatially distributed
  sinusoidal pattern rather than a point-like image artifact.

The controls can be combined. The displayed sampling mask is the product of the
enabled region, truncation, and phase-encoding masks. The spike is then added to
the sampled data to represent corruption after the sampling decision.

## Theory-to-code map

For an input image `I`, the centered forward transform is:

```text
K = fftshift(fft2(ifftshift(I)))
```

The selected samples are represented by a binary mask `M`:

```text
K_sampled = K * M
```

An optional spike is added to one element of `K_sampled`. Reconstruction uses:

```text
I_reconstructed = abs(fftshift(ifft2(ifftshift(K_sampled))))
```

The orthonormal FFT convention keeps the forward and inverse scaling consistent.
See `modules/kspace.py` for the numerical operations and `app.py` for the order
in which the interface applies them.

## Run locally

Python 3.10 or newer is recommended.

```bash
cd medical-imaging-playground
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Nothing is
published by these commands.

Run the numerical tests with:

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
medical-imaging-playground/
├── app.py                  # Streamlit controls and five-panel display
├── modules/
│   ├── image_sources.py    # Synthetic images and upload preparation
│   └── kspace.py           # FFT, masks, spike, and IFFT helpers
├── tests/
│   └── test_kspace.py      # Small numerical behavior checks
├── assets/                 # Future public screenshots and figures
├── requirements.txt
└── README.md
```

## Assumptions and limitations

This first version isolates Fourier sampling concepts. It assumes a 2-D,
single-channel, Cartesian, static image with uniformly spaced pixels. Uploaded
images are converted to relative grayscale intensity and resized to a square
matrix. The result therefore has no calibrated anatomy, field of view, spatial
units, or quantitative signal scale.

The model does **not** simulate RF excitation, relaxation during acquisition,
gradient timing, echo formation, receiver bandwidth, thermal noise, field
inhomogeneity, chemical shift, motion, multiple coils, coil sensitivity,
parallel imaging, partial Fourier, non-Cartesian trajectories, compressed
sensing, or scanner-specific reconstruction. Central k-space is described here
as predominantly carrying broad spatial variation and image contrast, while
peripheral k-space predominantly supports edges and fine detail; neither region
acts in isolation in a real image.

The periodic `ky` mask illustrates the consequence of undersampling with a
zero-filled IFFT. It should not be interpreted as a full accelerated MRI
pipeline. The difference map is an intensity comparison with the synthetic or
uploaded input, not a diagnostic map or measure of clinical acceptability.

## Planned Phase 2 playgrounds

- **DWI–ADC Playground:** explore diffusion weighting, monoexponential signal
  decay, ADC estimation, noise-floor effects, and interpretive limitations.
- **Dixon Water–Fat Lab:** explore in-phase/opposed-phase behavior and simplified
  water–fat separation, including ambiguity and field-inhomogeneity caveats.
- **MRI Contrast Simulator:** connect adjustable tissue parameters and sequence
  timing to simplified T1-, T2-, and proton-density-weighted signal behavior.

Each future playground should keep the same boundary: interactive models clarify
physical relationships, while the main curriculum provides derivation, clinical
context, and source-based interpretation.
