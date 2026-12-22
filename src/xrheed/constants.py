"""
Global constants for xrheed.
"""

import numpy as np

# -----------------------------
# Canonical dimension names
# -----------------------------
CANONICAL_STACK_DIMS = {
    "frame",
    "alpha",
    "beta",
    "coverage",
    "time",
    "temperature",
    "current",
    "x",
    "y",
    "z",
}

# -----------------------------
# Expected dimensionality
# -----------------------------
IMAGE_NDIMS = 2  # Single image: (sy, sx)
STACK_NDIMS = 3  # Stacked images: (extra_dim, sy, sx)

# Core dimensions of any RHEED image
IMAGE_DIMS = {"sy", "sx"}

# -----------------------------
# Default analysis parameters
# -----------------------------
DEFAULT_SCREEN_ROI_WIDTH = 50.0  # mm
DEFAULT_SCREEN_ROI_HEIGHT = 50.0  # mm

# -----------------------------
# Plotting defaults
# -----------------------------
DEFAULT_FIGURE_WIDTH_IN = 6.0

# -----------------------------
# Physical constants
# -----------------------------
K_INV_ANGSTROM = 0.5123167219534328  # Å⁻¹ * sqrt(E/eV)
ANGSTROM = 10**-10  # Å
MIRROR_ROT_DEG = 180.0

# -----------------------------
# kx-ky Default grid default k_vect
# -----------------------------
DEFAULT_K_VECT = np.linspace(-10.0, 10.0, 2048, dtype=np.float32)
