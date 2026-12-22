"""Peak finding and Lorentzian fitting of diffraction profiles.

    fit_peaks(profile)      one 1D DataArray with dim "ky"
    fit_profiles(profiles)  DataArray with dim "ky" and any other dims
    plot_peaks(profiles, peaks)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths
from tqdm.auto import tqdm

from xrheed.constants import DEFAULT_FIGURE_WIDTH_IN


def find_peak_positions(profile, prominence=0.01, sensitivity=1.0):
    """Candidate positions from the 2nd derivative, including merged peaks.
    Higher sensitivity finds weaker features."""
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
    half = fwhm / 2
    return height * half**2 / ((x - position) ** 2 + half**2)


def _model(p, x):
    """p = bg_a, bg_c, wing_fwhm, wing_height, then n positions, n fwhms, n heights."""
    a, c, wing_fwhm, wing_height = p[:4]
    position, fwhm, height = p[4:].reshape(3, -1)
    background = a * x**2 + c + _lorentzian(x, 0, wing_fwhm, wing_height)
    return background, _lorentzian(x[:, None], position, fwhm, height)


def _residual(p, x, y):
    background, peaks = _model(p, x)
    return background + peaks.sum(axis=1) - y


def _derivatives(x, position, fwhm, height):
    """Derivatives of _lorentzian with respect to position, fwhm and height.

    With g = fwhm / 2, u = x - position, D = u^2 + g^2:
        L = height * g^2 / D
    """
    g = fwhm / 2
    u = x - position
    D = u**2 + g**2
    return (2 * height * g**2 * u / D**2,     # dL/dposition
            height * g * u**2 / D**2,         # dL/dfwhm
            g**2 / D)                         # dL/dheight


def _jacobian(p, x, y):
    """d residual[i] / d p[j], columns in the same order as p."""
    wing_fwhm, wing_height = p[2:4]
    position, fwhm, height = p[4:].reshape(3, -1)
    _, wing_dfwhm, wing_dheight = _derivatives(x, 0, wing_fwhm, wing_height)
    d_position, d_fwhm, d_height = _derivatives(x[:, None], position, fwhm, height)
    return np.column_stack([x**2, np.ones_like(x), wing_dfwhm, wing_dheight,
                            d_position, d_fwhm, d_height])


def fit_peaks(profile, prominence=0.01, sensitivity=1.0,
              fwhm_bounds=(0.05, 0.5), plot_results=False):
    """Fit one profile. Returns a DataFrame with position, fwhm (both in ky units)
    and height (intensity above background)."""
    profile = profile.isel(ky=np.isfinite(profile.values))
    x = profile.ky.values.astype(float)
    y = profile.values.astype(float)

    pos = find_peak_positions(profile, prominence, sensitivity)
    n = len(pos)
    top = np.ptp(y)

    p0 = np.r_[0, y.min(), 1.2, 0.2 * top,
               pos, np.full(n, np.mean(fwhm_bounds)), np.full(n, 0.1 * top)]
    lower = np.r_[-np.inf, -np.inf, 0.5, 0,
                  pos - 0.1, np.full(n, fwhm_bounds[0]), np.zeros(n)]
    upper = np.r_[np.inf, np.inf, 4.0, np.inf,
                  pos + 0.1, np.full(n, fwhm_bounds[1]), np.full(n, np.inf)]

    result = least_squares(_residual, p0, jac=_jacobian, bounds=(lower, upper),
                           x_scale="jac", args=(x, y))

    position, fwhm, height = result.x[4:].reshape(3, -1)
    peaks = pd.DataFrame({"position": position, "fwhm": fwhm, "height": height})
    peaks = peaks.sort_values("position", ignore_index=True)

    if plot_results:
        background, comps = _model(result.x, x)
        fig, ax = plt.subplots(figsize=(DEFAULT_FIGURE_WIDTH_IN, 3.5))
        for i in range(n):
            ax.fill_between(x, background, background + comps[:, i],
                            color="C0", alpha=0.3, lw=0)
        ax.plot(x, background, color="gray", lw=1, label="background")
        ax.plot(x, y, "k.", ms=3, label="data")
        ax.plot(x, background + comps.sum(axis=1), color="crimson", label="fit")
        ax.set(yscale="log", xlabel="ky (1/A)", ylabel="")
        ax.set_yticks([], minor=False)
        ax.legend(frameon=False)
        plt.show()

    return peaks


def fit_profiles(profiles, **kwargs):
    """Fit along ky for every combination of the other dimensions. Returns one
    DataFrame with a column for each of those dimensions."""
    dims = [d for d in profiles.dims if d != "ky"]
    shape = [profiles.sizes[d] for d in dims]
    tables = []
    for index in tqdm(np.ndindex(*shape), total=int(np.prod(shape)),
                      desc="Fitting profiles"):
        profile = profiles.isel(dict(zip(dims, index)))
        labels = {d: profile[d].item() for d in dims}
        tables.append(fit_peaks(profile, **kwargs).assign(**labels))
    return pd.concat(tables, ignore_index=True)


def plot_peaks(profiles, peaks, size=40):
    """Peak positions on top of the map, marker area ~ sqrt(height).
    profiles must be 2D: ky and one other dimension."""
    (dim,) = [d for d in profiles.dims if d != "ky"]
    fig, ax = plt.subplots(figsize=(DEFAULT_FIGURE_WIDTH_IN, 5))
    profiles.transpose("ky", dim).plot(ax=ax)
    s = size * np.sqrt(peaks.height / peaks.height.max())
    ax.scatter(peaks[dim], peaks.position, s=s, c="k")
    ax.set(xlabel=dim, ylabel="ky (1/A)")
    plt.show()