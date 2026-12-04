"""Run from `code/`: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.preprocess import (  # noqa: E402
    _evaluate_baseline,
    _half_sample_mode,
    _shift_amplitude_origin,
    chunk_processing,
    motion_correct,
    n_frames_to_cut,
)


def test_half_sample_mode_three_points_keep_closer_pair():
    assert _half_sample_mode(np.array([0.0, 1.0, 1.1])) == 1.05
    assert _half_sample_mode(np.array([0.0, 0.1, 1.0])) == 0.05
    # narrows 5 -> 3 samples [0, 1, 1.1] before stopping: same answer as the 3-sample input
    assert _half_sample_mode(np.array([9.0, 5.0, 1.1, 0.0, 1.0])) == 1.05


def test_half_sample_mode_peak_and_nonfinite():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(2.0, 0.05, 700), rng.uniform(2.5, 6.0, 300), [np.nan]])
    assert abs(_half_sample_mode(x) - 2.0) < 0.05


def _bleaching_trace(n=3000, seed=0):
    t = np.arange(n) * 0.05
    rng = np.random.default_rng(seed)
    return 800 * np.exp(-t / 150) + 500 + rng.normal(0, 3, n), t


@pytest.mark.parametrize("method", ["poly", "exp", "bright-v2"])
def test_chunk_processing_drops_nonfinite_samples(method, caplog):
    """Non-finite samples are dropped before fitting, not interpolated."""
    tc, t = _bleaching_trace()
    tc[1000:1010] = np.nan  # NaN signal in the middle
    tc[1500] = np.inf
    t[2500] = np.nan  # NaN timestamp in the middle
    t[2900:] = np.nan  # frames without timestamp at the end
    valid = np.isfinite(tc) & np.isfinite(t)
    dff, params, fit = chunk_processing(tc, t, method=method, n_frame_to_cut=0)
    dff_ref, params_ref, fit_ref = chunk_processing(
        tc[valid], t[valid], method=method, n_frame_to_cut=0
    )
    # dF/F: NaN at the dropped samples, as if they were absent elsewhere
    assert np.isnan(dff[~valid]).all()
    np.testing.assert_array_equal(dff[valid], dff_ref)
    assert np.isfinite(dff_ref).all() and params.keys() == params_ref.keys()
    # baseline: the fit's, NaN only without a timestamp, also where the signal is not finite
    np.testing.assert_array_equal(fit[valid], fit_ref)
    np.testing.assert_array_equal(np.isfinite(fit), np.isfinite(t))
    assert fit[999] > fit[1005] > fit[1010]  # continues the bleaching decay
    assert f"dropping {(~valid).sum()} non-finite" in caplog.text


def test_chunk_processing_drops_nonfinite_signal_that_the_median_filter_hides():
    tc, t = _bleaching_trace()
    tc[1500] = np.inf  # a median of 3 would turn it into a finite value
    dff, _, fit = chunk_processing(tc, t, method="poly", n_frame_to_cut=0, kernel_size=3)
    assert np.isnan(dff[1500]) and np.isfinite(np.delete(dff, 1500)).all()
    assert np.isfinite(fit).all()


@pytest.mark.parametrize("method", ["poly", "exp", "bright-v2"])
def test_evaluate_baseline_reproduces_the_fit(method):
    tc, t = _bleaching_trace()
    _, params, fit = chunk_processing(tc, t, method=method, n_frame_to_cut=0)
    coefs = np.array(list(params.values()), dtype=float)
    np.testing.assert_allclose(_evaluate_baseline(method, coefs, t), fit, rtol=1e-12)


@pytest.mark.parametrize("crop_s", [5, 230])
def test_bright_v2_params_reproduce_the_fit_after_a_long_crop(crop_s):
    """The fit is done on the time since the first sample; the stored amplitudes
    refer to the timestamps' own origin and still evaluate to the fitted baseline,
    which does not depend on that origin."""
    fs, n = 20.0, 36000
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    truth = 300 + 800 * np.exp(-t / 600) + 3000 * np.exp(-t / 60)
    y = truth + rng.normal(0, 4, n)
    k = int(crop_s * fs)
    _, params, fit = chunk_processing(y, t, method="bright-v2", n_frame_to_cut=k)
    coefs = np.array(list(params.values()), dtype=float)
    np.testing.assert_allclose(
        _evaluate_baseline("bright-v2", coefs, t)[k:], fit[k:], rtol=1e-9
    )
    _, params2, fit2 = chunk_processing(y, t + 1234.5, method="bright-v2", n_frame_to_cut=k)
    np.testing.assert_allclose(fit2[k:], fit[k:], rtol=1e-6)
    assert params2[0] == pytest.approx(params[0], rel=1e-6)  # b_inf


def test_shift_amplitude_origin(caplog):
    p = np.array([100.0, 50.0, 10.0, 5.0, 100.0, 0.0, np.inf, 0.0, np.inf])
    np.testing.assert_array_equal(_shift_amplitude_origin(p, 0.0), p)
    q = _shift_amplitude_origin(p, 20.0)
    assert q[1] == pytest.approx(50 * np.exp(2.0)) and q[3] == pytest.approx(5 * np.exp(0.2))
    assert q[0] == 100 and q[5] == 0 and q[7] == 0  # unused terms unchanged
    assert not caplog.records


def test_shift_amplitude_origin_keeps_every_representable_amplitude(caplog):
    def shifted(amp, tau, shift):
        p = np.array([100.0, amp, tau, 0.0, np.inf, 0.0, np.inf, 0.0, np.inf])
        return _shift_amplitude_origin(p, shift)[1]

    # exp(700) * 50 = 5e305 is a float; so is exp(800) * 1e-200 = 2.7e147
    assert shifted(50.0, 1.0, 700.0) == pytest.approx(50 * np.exp(700.0), rel=1e-12)
    assert shifted(1e-200, 1.0, 800.0) == pytest.approx(np.exp(800.0 - 200 * np.log(10)), rel=1e-12)
    assert shifted(-50.0, 1.0, 700.0) < 0  # sign kept
    assert not caplog.records


def test_shift_amplitude_origin_logs_an_amplitude_it_cannot_store(caplog):
    p = np.array([100.0, 50.0, 1.0, 0.0, np.inf, 0.0, np.inf, 0.0, np.inf])
    q = _shift_amplitude_origin(p, 800.0)  # 50 * exp(800) overflows
    assert q[1] == np.finfo(float).max and np.isfinite(q[[0, 1, 3, 5, 7]]).all()
    assert "cannot be stored" in caplog.text


def test_n_frames_to_cut_uses_the_median_frame_interval():
    t = np.arange(1000) * 0.05  # 20 Hz
    assert n_frames_to_cut(t, 5.0) == 100 and n_frames_to_cut(t, 0.0) == 0
    assert n_frames_to_cut(t * 1.01, 5.0) == 99  # 19.8 Hz
    t_gaps = np.delete(t, [10, 11, 50, 400])  # dropped frames do not shift the median
    t_gaps[-5:] = np.nan  # nor do NaN timestamps
    assert n_frames_to_cut(t_gaps, 20.0) == 400
    with pytest.raises(ValueError, match="removes all"):  # a crop that leaves no frame
        n_frames_to_cut(t_gaps, 1e4)
    for bad in (np.inf, -np.inf, np.nan, -1.0):
        with pytest.raises(ValueError, match="finite and >= 0"):
            n_frames_to_cut(t_gaps, bad)
    assert n_frames_to_cut(np.full(10, np.nan), 5.0) == 0  # no frame rate: nothing to cut


@pytest.mark.parametrize("method", ["poly", "exp", "bright-v2"])
def test_chunk_processing_start_up_crop_is_nan(method):
    """The cropped start-up frames are NaN in dF/F and baseline; the rest is the fit of the cropped trace."""
    tc, t = _bleaching_trace()
    tc[:100] += 400 * np.exp(-np.arange(100) / 20)  # a start-up transient
    dff, _, fit = chunk_processing(tc, t, method=method)  # crops 100 frames by default
    assert len(dff) == len(fit) == len(tc)
    assert np.isnan(dff[:100]).all() and np.isnan(fit[:100]).all()
    assert np.isfinite(dff[100:]).all() and np.isfinite(fit[100:]).all()
    dff_ref, _, fit_ref = chunk_processing(tc[100:], t[100:], method=method, n_frame_to_cut=0)
    np.testing.assert_array_equal(dff[100:], dff_ref)
    np.testing.assert_array_equal(fit[100:], fit_ref)


def test_chunk_processing_without_valid_frames_gives_nans(caplog):
    dff, _, fit = chunk_processing(np.full(500, np.nan), np.arange(500) * 0.05, method="poly")
    assert np.isnan(dff).all() and np.isnan(fit).all()
    assert "nothing to fit" in caplog.text


def _dff_frame(n=4000, seed=0):
    """dF/F of G and R that follow Iso with factors 0.7 and 0.2 (a slow random walk)."""
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0, 0.002, n))
    return pd.DataFrame(
        {
            "G": 0.7 * walk + rng.normal(0, 0.01, n),
            "Iso": walk + rng.normal(0, 0.01, n),
            "R": 0.2 * walk + rng.normal(0, 0.01, n),
        }
    )


def test_motion_correct_ignores_nonfinite_frames():
    dff = _dff_frame()
    _, _, coef_ref, _, _ = motion_correct(dff)
    assert abs(coef_ref["G"] - 0.7) < 0.05 and abs(coef_ref["R"] - 0.2) < 0.05
    dff.loc[1000:1010, "G"] = np.nan  # a gap in one channel
    dff.loc[2900:3400, "G"] = np.nan  # a longer one, where Iso is finite
    dff.loc[2500, "Iso"] = np.inf  # a frame without Iso
    dff.loc[3500:, "Iso"] = np.nan  # an Iso tail
    dff.iloc[:100] = np.nan  # a NaN start-up
    mc, _, coef, _, weights = motion_correct(dff)
    no_iso = ~np.isfinite(dff["Iso"])
    for ch in ("G", "R"):
        gap = no_iso | ~np.isfinite(dff[ch])
        assert (mc[ch].isna() == gap).all()
        assert (np.isnan(weights[ch]) == gap).all()
    assert (mc["Iso"].isna() == no_iso).all()
    assert abs(coef["G"] - coef_ref["G"]) < 0.05 and abs(coef["R"] - coef_ref["R"]) < 0.05
    ok = mc["G"].notna()  # the Iso term is centred over these frames, so the mean is kept
    assert abs(mc["G"][ok].mean() - dff["G"][ok].mean()) < 1e-3


def test_motion_correct_leaves_cut_frames_out_of_the_fit():
    dff = _dff_frame()
    _, _, _, _, weights = motion_correct(dff, n_frame_to_cut=100)
    assert np.isnan(weights["G"][:100]).all() and np.isfinite(weights["G"][100:]).all()
    mc, _, _, _, _ = motion_correct(dff, n_frame_to_cut=100)
    assert np.isfinite(mc.to_numpy()).all()  # the cut frames are still corrected
