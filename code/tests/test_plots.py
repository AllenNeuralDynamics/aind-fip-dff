"""Run from `code/`: python -m pytest tests"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from aind_fip_dff.run_capsule import plot_dff  # noqa: E402


def _traces(nan_channel, n=2000, n_cut=100, fs=20.0):
    rng = np.random.default_rng(0)
    t = np.arange(n) / fs
    frames = []
    for ch in ("G", "Iso", "R"):
        raw = 800 * np.exp(-t / 900) + 200 + rng.standard_normal(n)
        dff = 0.01 * rng.standard_normal(n)
        d = pd.DataFrame(
            dict(channel=ch, fiber_number="0", preprocess="exp", time_fip=t.copy(),
                 signal=raw, F0=raw / (1 + dff), dFF=dff)
        )
        d.loc[d.index[:n_cut], ["F0", "dFF"]] = np.nan
        if ch == "R" and nan_channel == "all":
            d[["signal", "F0", "dFF"]] = np.nan
        if ch == "R" and nan_channel == "after_crop":
            d.loc[d.index[n_cut:], ["signal", "F0", "dFF"]] = np.nan
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("nan_channel", ["none", "all", "after_crop"])
def test_plot_dff_survives_a_channel_without_finite_signal(nan_channel, tmp_path):
    plot_dff(_traces(nan_channel), "0", ["G", "Iso", "R"], "exp", tmp_path, n_frame_to_cut=100)
    assert any(tmp_path.iterdir())
