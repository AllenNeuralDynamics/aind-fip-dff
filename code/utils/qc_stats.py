"""Statistics behind the baseline-level, motion-correction-noise and data curation QC metrics.

Only numpy/scipy and `aind_ophys_utils`, so they can be tested without the
capsule's NWB stack.
"""

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter
from aind_ophys_utils.signal_utils import noise_std

from utils.preprocess import filtfilt_finite
from utils.snr_envelope_rr import EnvelopeRRSNR
from utils.snr_kurtosis import estimate_kurtosis, estimate_skewness, estimate_snr

#: Length of the start/middle/end windows of `baseline_levels` [s], capped at
#: a sixth of the recording (so recordings shorter than 6 windows use shorter ones).
BASELINE_WINDOW_S = 300
#: Recordings shorter than this [s] get no baseline levels.
BASELINE_MIN_DURATION_S = 1000


def longest_finite_run(x: np.ndarray) -> np.ndarray:
    """The longest contiguous run of finite samples of `x` (the first if tied; empty if none)."""
    x = np.asarray(x, dtype=float)
    edges = np.diff(np.concatenate(([False], np.isfinite(x), [False])).astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        return x[:0]
    i = int(np.argmax(ends - starts))
    return x[starts[i] : ends[i]]


def _mode(x: np.ndarray, scale: float) -> float:
    """Peak of the histogram of `x` (bin width `scale`/4), smoothed with a 2-bin Gaussian."""
    lo, hi = np.percentile(x, [1, 99])
    if hi <= lo:  # constant window: np.histogram would widen an empty range by +-0.5
        return float(lo)
    # capped at the sample count: a nearly flat trace with a step has a tiny scale and a large range
    n_bins = min(max(int((hi - lo) / (scale / 4)), 20), len(x))
    counts, edges = np.histogram(x, bins=n_bins, range=(lo, hi))
    i = int(np.argmax(gaussian_filter1d(counts.astype(float), 2)))
    return float(0.5 * (edges[i] + edges[i + 1]))


def baseline_levels(dff: np.ndarray, fs: float) -> dict | None:
    """Baseline level of dF/F in the first, middle and last window of the recording.

    The level is the mode of the 1 Hz low-passed trace, which sits at the
    baseline when transients are sparse; it is 0 for a baseline F0 that tracks
    the signal and negative (positive) when F0 is too high (low).

    Parameters
    ----------
    dff : np.ndarray
        dF/F trace (fraction, not percent).
    fs : float
        Sampling rate [Hz].

    Returns
    -------
    dict or None
        `start`, `mid`, `end` (levels, same units as `dff`) and
        `frac_baseline`, the fraction of samples within 2 robust sigma above
        a 60 s running median (low for traces dominated by transients, where
        the mode is not the baseline). None if fewer than `BASELINE_MIN_DURATION_S`
        of finite frames are left.

    Non-finite frames are left out: the windows are taken from the remaining frames.
    """
    dff = np.asarray(dff, dtype=float)
    ok = np.isfinite(dff)
    if not fs > 0 or ok.sum() < BASELINE_MIN_DURATION_S * fs:
        return None
    xf = filtfilt_finite(butter(2, 1.0, fs=fs, output="sos"), dff[:, None])[:, 0][ok]
    n = len(xf)
    step = max(int(round(fs / 2)), 1)
    running = np.repeat(median_filter(xf[::step], size=int(60 * fs / step), mode="nearest"), step)[:n]
    resid = xf - running
    below = resid[resid < 0]
    scale = 1.4826 * np.median(np.abs(below)) if below.size else 0.0
    if not scale > 0:
        return None
    w = min(int(BASELINE_WINDOW_S * fs), n // 6)
    mid = n // 2 - w // 2
    return {
        "start": _mode(xf[:w], scale),
        "mid": _mode(xf[mid : mid + w], scale),
        "end": _mode(xf[n - w :], scale),
        "frac_baseline": float((resid < 2 * scale).mean()),
    }


def noise_inflation(dff: np.ndarray, motion_corrected: np.ndarray, fs: float, cutoff_freq_noise: float | None) -> float:
    """Factor by which the Iso subtraction raises the high-frequency noise of a channel.

    `motion_correct` fits its coefficient on a 0.05 Hz low-passed signal but
    subtracts `coef * Iso` at all frequencies, which adds Iso noise to the
    channel where the two are not coupled. The ratio of the MAD noise
    estimates (`noise_std(method="mad")`, as for the calibration ratio) compares
    the corrected trace with `dff` low-passed at `cutoff_freq_noise` only, so
    the final low-pass of `motion_correct` cancels. 1 = no noise added.

    Frames where `dff` or `motion_corrected` is not finite are left out of both estimates.
    """
    ref = np.where(np.isfinite(motion_corrected), dff, np.nan)
    if cutoff_freq_noise is not None and cutoff_freq_noise < fs / 2:
        sos = butter(2, cutoff_freq_noise, fs=fs, output="sos")
        ref = filtfilt_finite(sos, ref[:, None])[:, 0]
    ok = np.isfinite(ref) & np.isfinite(motion_corrected)
    if not ok.any():
        return float("nan")
    noise_ref = float(noise_std(ref[ok], method="mad"))
    if not noise_ref > 0:
        return float("nan")
    return float(noise_std(motion_corrected[ok], method="mad")) / noise_ref


#: Keys of `curation_metrics`, in the order of the QC table.
CURATION_METRICS = ("snr", "snr_envelope", "kurtosis", "skewness")


def curation_metrics(trace: np.ndarray, fs: float) -> dict:
    """Data curation metrics of a dF/F trace, from aind-dynamic-foraging-basic-analysis.

    - `snr`: 95th percentile of the peak heights over the noise from the first difference
      (`estimate_snr`).
    - `snr_envelope`: total SNR (tonic + phasic) of the envelope + rise-rate estimator
      (`EnvelopeRRSNR`), without its bias correction.
    - `kurtosis`: excess kurtosis (0 for a Gaussian).
    - `skewness`: skewness.

    Non-finite frames (e.g. the start-up crop) are not filled with the median as the
    estimators would do. Kurtosis and skewness, which ignore the order of the frames, use all
    finite frames. The two SNRs depend on consecutive frames (first difference, peak shapes),
    so they use the longest finite run only (`longest_finite_run`), which joins no frames across
    a gap. A value is NaN where its estimator cannot give one (too few frames or peaks, or `fs`
    not finite); the estimators' warnings about it are suppressed.
    """
    x = np.asarray(trace, dtype=float)
    finite = x[np.isfinite(x)]
    run = longest_finite_run(x)
    out = dict.fromkeys(CURATION_METRICS, float("nan"))
    if not np.isfinite(fs):
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if run.size >= 2:
            # `estimate_snr` uses `fps` only for the minimum peak spacing, `fps * 0.1`
            # samples, which `find_peaks` rejects below 1: clamp it there.
            out["snr"] = float(estimate_snr(run, fps=max(fs, 10.0))[0])
            envelope = EnvelopeRRSNR(fps=fs)
            # Its rise-rate gate takes the slope over the `rise_window` samples before a
            # peak, which is 0 for a single sample (below ~6 Hz) and rejects every peak.
            envelope.config["rise_window"] = max(2, envelope.config["rise_window"])
            out["snr_envelope"] = float(envelope.estimate(run)[0])
        if finite.size >= 2:
            out["kurtosis"] = estimate_kurtosis(finite)
            out["skewness"] = estimate_skewness(finite)
    return out
