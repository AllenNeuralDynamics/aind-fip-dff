"""Run from `code/`: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.preprocess import filtfilt_finite  # noqa: E402
from utils.qc_stats import (  # noqa: E402
    CURATION_METRICS,
    baseline_levels,
    curation_metrics,
    longest_finite_run,
    noise_inflation,
)

FS = 20


def test_longest_finite_run():
    x = np.arange(10.0)
    np.testing.assert_array_equal(longest_finite_run(x), x)
    x[[0, 1, 5]] = np.nan  # runs of length 3 (2-4) and 4 (6-9)
    np.testing.assert_array_equal(longest_finite_run(x), [6, 7, 8, 9])
    x[6] = np.inf  # now 3 (2-4) and 3 (7-9): the first wins
    np.testing.assert_array_equal(longest_finite_run(x), [2, 3, 4])
    assert longest_finite_run(np.full(5, np.nan)).size == 0


def _trace(offsets=(0.0, 0.0, 0.0), minutes=30, seed=0):
    """Noise plus sparse positive transients; `offsets` added to the first/middle/last 5 min."""
    rng = np.random.default_rng(seed)
    n = minutes * 60 * FS
    x = 0.01 * rng.standard_normal(n)
    for i in rng.choice(n - 100, size=40, replace=False):
        x[i : i + 100] += 0.05 * np.exp(-np.arange(100) / 20)
    w = 5 * 60 * FS
    x[:w] += offsets[0]
    x[n // 2 - w // 2 : n // 2 + w // 2] += offsets[1]
    x[n - w :] += offsets[2]
    return x


def test_baseline_levels_recover_offsets():
    lv = baseline_levels(_trace((0.02, 0.0, -0.01)), FS)
    assert abs(lv["start"] - 0.02) < 0.002
    assert abs(lv["mid"]) < 0.002
    assert abs(lv["end"] + 0.01) < 0.002
    assert lv["frac_baseline"] > 0.9


def test_baseline_levels_short_or_mostly_nonfinite_is_none():
    assert baseline_levels(_trace(minutes=10), FS) is None
    x = _trace()
    x[len(x) // 2 :] = np.nan
    assert baseline_levels(x, FS) is None
    assert baseline_levels(_trace(), np.nan) is None


def test_baseline_levels_ignore_nonfinite_frames():
    x = _trace((0.02, 0.0, -0.01))
    ref = baseline_levels(x, FS)
    x[:100] = np.nan
    x[len(x) // 2 : len(x) // 2 + 200] = np.nan
    x[3000] = np.inf
    lv = baseline_levels(x, FS)
    assert all(abs(lv[k] - ref[k]) < 0.002 for k in ("start", "mid", "end"))


def test_noise_inflation():
    rng = np.random.default_rng(1)
    n = 30 * 60 * FS
    g, iso = rng.standard_normal(n), rng.standard_normal(n)
    sos = butter(2, 3, fs=FS, output="sos")
    # no subtraction: only the final low-pass, so no inflation
    assert abs(noise_inflation(g, sosfiltfilt(sos, g), FS, 3) - 1) < 1e-6
    # subtracting 2 x an independent Iso of equal noise: sqrt(1 + 2^2)
    assert abs(noise_inflation(g, sosfiltfilt(sos, g - 2 * iso), FS, 3) - np.sqrt(5)) < 0.1
    assert np.isnan(noise_inflation(g, np.full(n, np.nan), FS, 3))


def test_noise_inflation_ignores_nonfinite_frames():
    rng = np.random.default_rng(3)
    n = 30 * 60 * FS
    g, iso = rng.standard_normal(n), rng.standard_normal(n)
    mc = sosfiltfilt(butter(2, 3, fs=FS, output="sos"), g - 2 * iso)
    ref = noise_inflation(g, mc, FS, 3)
    g_gap, mc_gap = g.copy(), mc.copy()
    g_gap[5000:5200] = np.nan
    mc_gap[5000:5200] = np.nan
    mc_gap[-3000:] = np.nan
    assert abs(noise_inflation(g_gap, mc_gap, FS, 3) - ref) < 0.1


def test_noise_inflation_with_gaps_only_in_iso_is_one():
    g = np.random.default_rng(4).standard_normal(30 * 60 * FS)
    mc = g.copy()
    mc[5000:5200] = np.nan  # a motion-corrected trace with no Iso term, where Iso is missing
    mc = filtfilt_finite(butter(2, 3, fs=FS, output="sos"), mc[:, None])[:, 0]
    assert abs(noise_inflation(g, mc, FS, 3) - 1) < 1e-9


def test_baseline_levels_flat_trace_with_step_is_bounded():
    x = np.zeros(30 * 60 * FS)
    x[len(x) // 2 :] = 1.0
    x += 1e-12 * np.random.default_rng(0).standard_normal(len(x))
    lv = baseline_levels(x, FS)  # must not allocate a histogram of ~1e12 bins
    assert lv is None or np.isfinite([lv["start"], lv["mid"], lv["end"]]).all()


def test_noise_inflation_uses_the_given_rate():
    rng = np.random.default_rng(2)
    n = 30 * 60 * 25
    g = rng.standard_normal(n)
    # a 25 Hz recording corrected with the 20 Hz filters motion_correct always uses
    mc = sosfiltfilt(butter(2, 3, fs=20, output="sos"), g)
    assert abs(noise_inflation(g, mc, 20, 3) - 1) < 1e-6
    assert abs(noise_inflation(g, mc, 25, 3) - 1) > 0.01  # mismatched reference rate


def test_baseline_levels_constant_window_has_no_spurious_offset():
    x = _trace(minutes=30)
    x[: 5 * 60 * FS] = 0.0  # a dropout: exactly constant first window
    lv = baseline_levels(x, FS)
    assert abs(lv["start"]) < 1e-3


def test_curation_metrics_of_sparse_positive_transients():
    m = curation_metrics(_trace(), FS)
    assert set(m) == set(CURATION_METRICS)
    assert all(np.isfinite(v) for v in m.values())
    assert m["skewness"] > 0 and m["kurtosis"] > 0  # right tail from the transients


def test_curation_metrics_drop_nonfinite_frames():
    x = _trace()
    ref = curation_metrics(x, FS)
    y = np.concatenate([np.full(100, np.nan), x, [np.inf]])
    assert curation_metrics(y, FS) == ref


def test_curation_metrics_nan_when_not_computable():
    for x, fs in ((np.full(1000, np.nan), FS), (np.ones(1), FS), (_trace(), np.nan)):
        assert all(np.isnan(v) for v in curation_metrics(x, fs).values())


def test_curation_metrics_snr_not_joined_across_a_gap():
    x, y = _trace(seed=1), _trace(minutes=20, seed=2)
    m = curation_metrics(np.concatenate([x, [np.nan], y]), FS)
    ref_run, ref_all = curation_metrics(x, FS), curation_metrics(np.concatenate([x, y]), FS)
    for k in ("snr", "snr_envelope"):
        np.testing.assert_equal(m[k], ref_run[k])
    for k in ("kurtosis", "skewness"):
        np.testing.assert_equal(m[k], ref_all[k])


def test_curation_metrics_low_sampling_rate():
    # 5 Hz: a peak spacing of 0.5 samples would make `find_peaks` raise; clamped to 1.
    m = curation_metrics(_trace()[::4], FS / 4)
    assert set(m) == set(CURATION_METRICS) and np.isfinite(m["kurtosis"])


def test_curation_metrics_envelope_snr_at_low_sampling_rate():
    # At 5 Hz the rise window would scale to 1 sample, whose slope is 0, rejecting every peak.
    fs, rng = 5, np.random.default_rng(3)
    x = 0.01 * rng.standard_normal(30 * 60 * fs)
    shape = 0.3 * np.concatenate([np.linspace(1 / 3, 1, 3), np.exp(-np.arange(1, 30) / 8)])
    for i in rng.choice(np.arange(100, len(x) - 100, 120), size=60, replace=False):
        x[i : i + len(shape)] += shape  # rises over 3 frames, then decays
    assert np.isfinite(curation_metrics(x, fs)["snr_envelope"])
