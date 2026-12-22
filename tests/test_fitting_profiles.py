import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from xrheed.fitting.profiles import ProfileFit, fit_peaks, fit_profiles, plot_fit


def _profile():
    ky = np.linspace(-2, 2, 801)
    values = (
        1 + 2 / (1 + ((ky + 0.5) / 0.075) ** 2) + 1.5 / (1 + ((ky - 0.6) / 0.06) ** 2)
    )
    return xr.DataArray(values, dims="ky", coords={"ky": ky})


def test_fit_peaks_returns_plot_ready_peak_curves():
    profile = _profile()

    fit = fit_peaks(profile)

    assert isinstance(fit, ProfileFit)
    significant_peaks = fit.peaks[fit.peaks.height > 0.1]
    np.testing.assert_allclose(significant_peaks.position, [-0.5, 0.6], atol=1e-4)
    assert fit.peak_curves.shape == (profile.size, len(fit.peaks))
    np.testing.assert_allclose(fit.fitted, profile.values, atol=1e-5)
    assert fit.peaks.position.is_monotonic_increasing

    fig, ax = plt.subplots()
    try:
        assert plot_fit(fit, ax=ax) is ax
        assert len(ax.lines) == 3
        assert len(ax.collections) == fit.peak_curves.shape[1]
    finally:
        plt.close(fig)


def test_fit_profiles_returns_peak_table_with_dimension_labels():
    profile = _profile()
    profiles = xr.concat([profile, profile], dim=xr.IndexVariable("frame", [0, 1]))

    peaks = fit_profiles(profiles)

    counts = peaks.groupby("frame").size()
    assert counts.nunique() == 1
    assert set(peaks["frame"]) == {0, 1}
