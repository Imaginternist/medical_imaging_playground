"""Streamlit interface for the Phase 1 K-space Explorer."""

from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from modules.image_sources import IMAGE_SIZE, make_builtin_image, prepare_uploaded_image
from modules.kspace import (
    add_kspace_spike,
    apply_sampling,
    build_sampling_mask,
    fft2c,
    ifft2c,
    log_magnitude,
)


st.set_page_config(page_title="K-space Explorer", page_icon="🧲", layout="wide")

st.title("K-space Explorer")
st.caption("Phase 1 of Medical Imaging Playground")
st.info(
    "This is a simplified educational Fourier model. It is not a complete MRI "
    "scanner, pulse-sequence, coil-sensitivity, noise, or reconstruction simulation."
)


def load_selected_image() -> tuple[np.ndarray, str]:
    """Return the image selected in the sidebar and a short display label."""
    source = st.sidebar.radio("Image source", ["Built-in test image", "Upload image"])

    if source == "Built-in test image":
        choice = st.sidebar.selectbox(
            "Test image",
            ["Geometric phantom", "Resolution pattern"],
            help="Synthetic images avoid patient data and make Fourier effects easy to see.",
        )
        return make_builtin_image(choice), choice

    uploaded = st.sidebar.file_uploader(
        "Upload a grayscale image",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        help="The image is converted to grayscale and resized to 256 × 256 pixels.",
    )
    if uploaded is None:
        st.sidebar.warning("No file selected; using the geometric phantom.")
        return make_builtin_image("Geometric phantom"), "Geometric phantom (fallback)"

    try:
        return prepare_uploaded_image(BytesIO(uploaded.getvalue())), uploaded.name
    except (UnidentifiedImageError, OSError, ValueError):
        st.sidebar.error("The uploaded file could not be read as an image.")
        return make_builtin_image("Geometric phantom"), "Geometric phantom (fallback)"


image, image_label = load_selected_image()

st.sidebar.divider()
st.sidebar.header("K-space operations")

frequency_mode = st.sidebar.selectbox(
    "Central / peripheral masking",
    ["Keep all", "Keep central", "Keep peripheral"],
    help=(
        "Central k-space mainly carries slowly varying structure and overall contrast; "
        "peripheral k-space carries finer spatial detail and sharp edges."
    ),
)
frequency_fraction = st.sidebar.slider(
    "Central width (% of matrix)",
    min_value=5,
    max_value=100,
    value=35,
    step=5,
    disabled=frequency_mode == "Keep all",
    help="Defines the width of the central square used by the selected mask.",
)

use_truncation = st.sidebar.checkbox(
    "Apply symmetric truncation",
    help=(
        "Truncation removes the outer sampled bandwidth. The reconstructed image loses "
        "spatial resolution and may show ringing near abrupt boundaries."
    ),
)
truncation_fraction = st.sidebar.slider(
    "Retained bandwidth (%)",
    min_value=10,
    max_value=100,
    value=50,
    step=5,
    disabled=not use_truncation,
)

undersampling_factor = st.sidebar.select_slider(
    "Phase-encoding undersampling factor",
    options=[1, 2, 3, 4, 6, 8],
    value=1,
    help=(
        "Keeping every R-th ky line shortens this idealized acquisition, but ordinary "
        "zero-filled IFFT reconstruction produces aliasing. No parallel-imaging recovery "
        "is modeled here."
    ),
)

use_spike = st.sidebar.checkbox(
    "Add one k-space spike",
    help=(
        "A localized error in k-space adds a spatially distributed sinusoidal pattern. "
        "Its location controls the stripe frequency and direction."
    ),
)
spike_ky = st.sidebar.slider(
    "Spike ky position",
    min_value=-100,
    max_value=100,
    value=35,
    disabled=not use_spike,
    help="Position relative to the k-space center, expressed as percent of half the matrix.",
)
spike_kx = st.sidebar.slider(
    "Spike kx position",
    min_value=-100,
    max_value=100,
    value=20,
    disabled=not use_spike,
    help="Position relative to the k-space center, expressed as percent of half the matrix.",
)
spike_strength = st.sidebar.slider(
    "Spike strength",
    min_value=0.0,
    max_value=5.0,
    value=1.0,
    step=0.1,
    disabled=not use_spike,
    help="Added amplitude as a multiple of the largest original k-space magnitude.",
)

# Forward transform: image space -> centered discrete k-space.
original_kspace = fft2c(image)

# The masks describe which Fourier samples are retained. They are combined by
# multiplication, so a sample must survive every enabled sampling operation.
sampling_mask = build_sampling_mask(
    image.shape,
    frequency_mode=frequency_mode,
    frequency_fraction=frequency_fraction / 100.0,
    truncation_fraction=(truncation_fraction / 100.0 if use_truncation else 1.0),
    phase_encode_factor=undersampling_factor,
)
modified_kspace = apply_sampling(original_kspace, sampling_mask)

# The spike is added after sampling because it represents corruption of the
# acquired data, not a deliberate decision about which samples to collect.
if use_spike and spike_strength > 0:
    modified_kspace = add_kspace_spike(
        modified_kspace,
        ky_position=spike_ky / 100.0,
        kx_position=spike_kx / 100.0,
        strength=spike_strength,
        reference_kspace=original_kspace,
    )

# Magnitude display is used because a single spike can make the reconstructed
# array complex. Clinical magnitude images also discard the displayed phase.
reconstruction = np.abs(ifft2c(modified_kspace))
difference = np.abs(reconstruction - image)

st.subheader(image_label)
figure, axes = plt.subplots(1, 5, figsize=(18, 4), constrained_layout=True)

panels = [
    (image, "Original image", "gray"),
    (log_magnitude(modified_kspace), "Modified k-space\nlog magnitude", "magma"),
    (sampling_mask, "Sampling mask", "gray"),
    (reconstruction, "IFFT reconstruction", "gray"),
    (difference, "Absolute difference", "inferno"),
]

for axis, (data, title, cmap) in zip(axes, panels):
    if title in {"Original image", "IFFT reconstruction"}:
        axis.imshow(data, cmap=cmap, vmin=0, vmax=1)
    elif title == "Sampling mask":
        axis.imshow(data, cmap=cmap, vmin=0, vmax=1)
    else:
        axis.imshow(data, cmap=cmap)
    axis.set_title(title)
    axis.axis("off")

st.pyplot(figure)
plt.close(figure)

retained = 100.0 * float(np.mean(sampling_mask))
metric_columns = st.columns(3)
metric_columns[0].metric("Matrix", f"{IMAGE_SIZE} × {IMAGE_SIZE}")
metric_columns[1].metric("Retained k-space samples", f"{retained:.1f}%")
metric_columns[2].metric("Mean absolute difference", f"{np.mean(difference):.4f}")

with st.expander("How this model maps to MRI physics"):
    st.markdown(
        """
        - **FFT:** treats the image as a spatial signal and decomposes it into discrete
          spatial-frequency components. In MRI, k-space is acquired through gradient
          encoding rather than computed from a known image.
        - **Masking:** sets selected Fourier samples to zero. This isolates sampling and
          reconstruction effects, but it does not model signal evolution during readout.
        - **IFFT:** performs direct zero-filled Fourier reconstruction. It does not include
          coil combination, sensitivity encoding, partial-Fourier recovery, compressed
          sensing, or learned reconstruction.
        - **Difference map:** shows absolute pixel-wise intensity change from the input.
          It is an educational comparison, not a clinical error or diagnostic map.
        """
    )
