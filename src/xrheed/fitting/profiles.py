"""Peak finding and Lorentzian fitting of diffraction profiles.

fit_peaks(profile)      one 1D DataArray with dim "ky"
fit_profiles(profiles)  DataArray with dim "ky" and any other dims
plot_fit(fit)            plot one fitted profile
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths
from tqdm.auto import tqdm

from xrheed.constants import DEFAULT_FIGURE_WIDTH_IN


@dataclass
class ProfileFit:
    """One fitted profile.

    Attributes
    ----------
    peaks
        Per-peak parameters ordered by increasing position.
    peak_curves
        Individual Lorentzian curves.  Column ``i`` corresponds to
        ``peaks.iloc[i]``.
    background
        Quadratic background plus the central Lorentzian wing.
    x
        Finite ``ky`` coordinates used in the fit.
    y
        Observed intensities at ``x``.
    """

    peaks: pd.DataFrame
    peak_curves: NDArray[np.float64]
    background: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]

    @property
    def fitted(self) -> NDArray[np.float64]:
        """The background plus all fitted peak curves."""
        return self.background + self.peak_curves.sum(axis=1)


def find_peak_positions(profile, prominence=0.01, sensitivity=1.0):
    """Find candidate peak positions from the second derivative.

    Parameters
    ----------
    profile
        One-dimensional DataArray with a ``ky`` dimension.
    prominence : float, optional
        Relative peak-prominence threshold used by the peak finder.
    sensitivity : float, optional
        Noise-sensitivity factor.  Higher values retain weaker features.

    Returns
    -------
    numpy.ndarray
        Candidate ``ky`` positions in coordinate order.
    """
    x = profile.ky.values
    raw = profile.values.astype(float)

    # relative noise of the data, from second differences
    d = (2 * raw[2:-2] - raw[:-4] - raw[4:]) / np.sqrt(6)
    rel_noise = 1.4826 * np.median(np.abs(d / raw[2:-2]))

    y = (raw - raw.min()) / np.ptp(raw)
    noise = rel_noise * np.abs(raw) / np.ptp(raw)

    # typical width (in points) of the obvious peaks sets the starting smoothing
    obvious, _ = find_peaks(y, prominence=prominence)
    if len(obvious) == 0:
        return np.array([])
    width = np.median(peak_widths(y, obvious)[0])

    best = None
    for s in np.geomspace(width, width / 10, 20):
        curvature = -gaussian_filter1d(y, s, order=2)
        found, props = find_peaks(curvature, prominence=prominence * np.ptp(curvature))

        impulse = np.zeros(2 * int(5 * s + 5) + 1)
        impulse[impulse.size // 2] = 1
        gain = np.linalg.norm(gaussian_filter1d(impulse, s, order=2))
        significant = props["prominences"] > 3 / sensitivity * gain * noise[found]

        # less smoothing now mostly adds noise: keep the previous result
        if best is not None and np.sum(~significant) > 2:
            break
        best = found[significant]

    return x[best]


def _lorentzian(x, position, fwhm, height):
    """Evaluate a Lorentzian curve in terms of position, FWHM, and height."""
    half = fwhm / 2
    return height * half**2 / ((x - position) ** 2 + half**2)


def _model(p, x):
    """Evaluate the background and peak curves for a parameter vector.

    The vector layout is ``bg_a, bg_c, wing_fwhm, wing_height``, followed
    by ``n`` positions, ``n`` FWHMs, and ``n`` heights.
    """
    a, c, wing_fwhm, wing_height = p[:4]
    position, fwhm, height = p[4:].reshape(3, -1)
    background = a * x**2 + c + _lorentzian(x, 0, wing_fwhm, wing_height)
    return background, _lorentzian(x[:, None], position, fwhm, height)


def _residual(p, x, y):
    background, peaks = _model(p, x)
    return background + peaks.sum(axis=1) - y


def _fit_parameters(
    positions: NDArray[np.float64],
    y: NDArray[np.float64],
    fwhm_bounds: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Prepare initial values and bounds for the SciPy parameter vector.

    The parameter vector always has this layout:

    ``[bg_a, bg_c, wing_fwhm, wing_height,
    peak_positions..., peak_fwhms..., peak_heights...]``

    Keeping these three arrays together makes each fitting block explicit and
    prevents accidental mismatches between initial values and bounds.
    """
    n_peaks = len(positions)
    intensity_range = np.ptp(y)

    p0 = np.r_[
        # Polynomial background: a * x**2 + c
        0,
        y.min(),
        # Lorentzian wing at position zero
        1.2,
        0.2 * intensity_range,
        # Per-peak parameters, position, fwhm, intensity
        positions,
        np.full(n_peaks, np.mean(fwhm_bounds)),
        np.full(n_peaks, 0.1 * intensity_range),
    ]

    lower = np.r_[
        # Background and wing bounds
        -np.inf,
        -np.inf,
        0.5,
        0,
        # Positions are allowed to move only 0.1 units from their candidates
        positions - 0.1,
        np.full(n_peaks, fwhm_bounds[0]),
        np.zeros(n_peaks),
    ]

    upper = np.r_[
        # Background and wing bounds
        np.inf,
        np.inf,
        5.0,
        np.inf,
        # Positions are allowed to move only 0.1 units from their candidates
        positions + 0.1,
        np.full(n_peaks, fwhm_bounds[1]),
        np.full(n_peaks, np.inf),
    ]

    return p0, lower, upper


def _derivatives(x, position, fwhm, height):
    """Derivatives of _lorentzian with respect to position, fwhm and height.

    With g = fwhm / 2, u = x - position, D = u^2 + g^2:
        L = height * g^2 / D
    """
    g = fwhm / 2
    u = x - position
    D = u**2 + g**2
    return (
        2 * height * g**2 * u / D**2,  # dL/dposition
        height * g * u**2 / D**2,  # dL/dfwhm
        g**2 / D,
    )  # dL/dheight


def _jacobian(p, x, y):
    """d residual[i] / d p[j], columns in the same order as p."""
    wing_fwhm, wing_height = p[2:4]
    position, fwhm, height = p[4:].reshape(3, -1)
    _, wing_dfwhm, wing_dheight = _derivatives(x, 0, wing_fwhm, wing_height)
    d_position, d_fwhm, d_height = _derivatives(x[:, None], position, fwhm, height)
    return np.column_stack(
        [x**2, np.ones_like(x), wing_dfwhm, wing_dheight, d_position, d_fwhm, d_height]
    )


def fit_peaks(profile, prominence=0.01, sensitivity=1.0, fwhm_bounds=(0.05, 0.5)):
    """Fit candidate peaks in one RHEED profile.

    The model consists of a quadratic background, a Lorentzian wing centred
    at ``ky = 0``, and one Lorentzian curve per detected candidate position.

    Parameters
    ----------
    profile
        One-dimensional DataArray with a ``ky`` dimension.
    prominence : float, optional
        Relative peak-prominence threshold passed to
        :func:`find_peak_positions`.
    sensitivity : float, optional
        Noise-sensitivity factor passed to :func:`find_peak_positions`.
        Higher values retain weaker peak candidates.
    fwhm_bounds : tuple of float, optional
        Inclusive lower and upper bounds for each fitted peak FWHM.

    Returns
    -------
    ProfileFit
        Observed data and coordinates, fitted background, individual peak
        curves, and a peak table sorted by position.

    Notes
    -----
    Peak positions are initialized from :func:`find_peak_positions` and
    constrained to move no more than 0.1 coordinate units from those
    candidates.  FWHM bounds are user-controlled through ``fwhm_bounds``.
    """
    profile = profile.isel(ky=np.isfinite(profile.values))
    x = profile.ky.values.astype(float)
    y = profile.values.astype(float)

    pos = find_peak_positions(profile, prominence, sensitivity)
    p0, lower, upper = _fit_parameters(pos, y, fwhm_bounds)

    result = least_squares(
        _residual,
        p0,
        jac=_jacobian,  # pyright: ignore[reportArgumentType]
        bounds=(lower, upper),
        x_scale="jac",
        args=(x, y),
    )

    position, fwhm, height = result.x[4:].reshape(3, -1)
    background, peak_curves = _model(result.x, x)
    order = np.argsort(position)
    peaks = pd.DataFrame({"position": position, "fwhm": fwhm, "height": height})
    peaks = peaks.iloc[order].reset_index(drop=True)
    peak_curves = peak_curves[:, order]
    return ProfileFit(
        peaks=peaks,
        peak_curves=peak_curves,
        background=background,
        x=x,
        y=y,
    )


def plot_fit(
    fit: ProfileFit, ax: Axes | None = None, annotate_peaks=False, **kwargs
) -> Axes:
    """Plot observed data, fitted background, total fit, and peak components.

    Parameters
    ----------
    fit : ProfileFit
        Result returned by :func:`fit_peaks`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.  A new axes is created if omitted.
    annotate_peaks : bool, optional
        Add peak-number labels and vertical guide lines.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the plot.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(DEFAULT_FIGURE_WIDTH_IN, 3.5))

    for i in range(fit.peak_curves.shape[1]):
        ax.fill_between(
            fit.x,
            fit.background,
            fit.background + fit.peak_curves[:, i],
            color="C0",
            alpha=0.5,
            lw=0.5,
            label="peak curves" if i == 0 else None,
        )

        if annotate_peaks:
            position = fit.peaks.iloc[i]["position"]
            ax.axvline(x=position, color="gray", linewidth=0.5)
            ax.text(
                position,
                1.02,
                str(i + 1),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color="gray",
                clip_on=False,
            )

    ax.plot(fit.x, fit.background, color="gray", lw=1, label="background")
    ax.plot(fit.x, fit.y, "k.", ms=4, label="data")
    ax.plot(fit.x, fit.fitted, color="crimson", label="fit")
    ax.set(xlabel="ky (1/A)", ylabel="Log intensity", yscale="log")
    ax.tick_params(axis="y", which="both", labelleft=False)
    ax.legend(frameon=True)
    return ax


def fit_profiles(profiles, show_progress=False, **kwargs):
    """Fit every profile along ``ky`` in a multidimensional DataArray.

    Parameters
    ----------
    profiles
        DataArray with a ``ky`` dimension and zero or more additional
        dimensions.
    show_progress : bool, optional
        Display a tqdm progress bar while iterating over profile slices.
    **kwargs
        Keyword arguments forwarded to :func:`fit_peaks`, such as
        ``prominence``, ``sensitivity``, and ``fwhm_bounds``.

    Returns
    -------
    pandas.DataFrame
        Peak-fit parameters, with one column for each non-``ky`` dimension
        identifying the source profile.
    """
    dims = [d for d in profiles.dims if d != "ky"]
    shape = [profiles.sizes[d] for d in dims]
    tables = []

    iterator = np.ndindex(*shape)

    if show_progress:
        iterator = tqdm(iterator, desc="Fitting profiles", total=int(np.prod(shape)))

    for index in iterator:
        profile = profiles.isel(dict(zip(dims, index)))
        labels = {d: profile[d].item() for d in dims}
        tables.append(fit_peaks(profile, **kwargs).peaks.assign(**labels))
    return pd.concat(tables, ignore_index=True)
