import utils.blas_threads  # noqa: F401 -- sets BLAS env vars, must precede numpy
import argparse
import glob
import inspect
import itertools
import json
import logging
import os
import shutil
import time
from datetime import datetime as dt
from joblib import Parallel, delayed
from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pynwb
import zarr
from aind_data_schema.core.data_description import DerivedDataDescription
from aind_data_schema.core.processing import (
    DataProcess,
    PipelineProcess,
    Processing,
    ProcessName,
)
from aind_data_schema.core.quality_control import (
    QCEvaluation,
    QCMetric,
    QCStatus,
    QualityControl,
    Stage,
    Status,
)
from aind_data_schema_models.modalities import Modality
from aind_metadata_upgrader.data_description_upgrade import DataDescriptionUpgrade
from aind_metadata_upgrader.processing_upgrade import ProcessingUpgrade
from aind_logging import setup_logging
from hdmf_zarr import NWBZarrIO
from aind_ophys_utils.signal_utils import noise_std
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from scipy.stats import linregress, ttest_1samp
from scipy.signal import butter, welch

import utils.nwb_dict_utils as nwb_utils
from utils.preprocess import (
    chunk_processing,
    filtfilt_finite,
    motion_correct,
    n_frames_to_cut,
)
from utils.qc_stats import (
    BASELINE_WINDOW_S,
    CURATION_METRICS,
    baseline_levels,
    curation_metrics,
    longest_finite_run,
    noise_inflation,
)

#: Sampling rate `motion_correct` runs its filters at (the pipeline never passes `fs`).
MOTION_CORRECT_FS = inspect.signature(motion_correct).parameters["fs"].default

"""
This capsule takes in an NWB file containing raw fiber photometry data
then process each channel (usually 3) of each ROI (usually 4) by
generating baseline-corrected (ΔF/F) and motion-corrected traces,
which are then appended back to the NWB file.
"""


def setup_logging_from_metadata(fiber_path: Path):
    """Setup logging from subject and data_description metadata.

    Parameters
    ----------
    fiber_path : Path
        Path to directory containing metadata files.
    """
    # Load data description
    data_description_path = fiber_path / "data_description.json"
    with open(data_description_path, "r") as f:
        data_description = json.load(f)

    process_name = os.getenv("PROCESS_NAME")
    asset_name = data_description.get("name")
    setup_logging(
        process_name,
        acquisition_name=asset_name,
        process_name=process_name,
        pipeline_name=os.getenv("PIPELINE_NAME", ""),
    )


def write_output_metadata(
    metadata: dict,
    json_dir: Union[str, Path],
    process_name: Union[str, None],
    input_fp: Union[str, Path],
    output_fp: Union[str, Path],
    start_date_time: dt,
    output_parameters: Union[dict, None] = None,
) -> None:
    """Writes output metadata to processing.json

    Parameters
    ----------
    metadata : dict
        Parameters passed to the capsule.
    json_dir : Union[str, Path]
        Directory where the processing.json and data_description.json file is located.
    process_name : str
        Name of the process being recorded.
    input_fp : Union[str, Path]
        Path to the data input.
    output_fp : Union[str, Path]
        Path to the data output.
    start_date_time : dt
        Start date and time of the process.
    output_parameters : dict, optional
        Recorded as the process's `outputs` (see `fit_parameters`).
    """
    proc_path = Path(json_dir) / "processing.json"

    dp = (
        [
            DataProcess(
                name=process_name,
                start_date_time=start_date_time,
                end_date_time=dt.now(),
                input_location=str(input_fp),
                output_location=str(output_fp),
                code_url=(os.getenv("DFF_EXTRACTION_URL")),
                code_version=os.getenv("VERSION", ""),
                parameters=metadata,
                outputs=output_parameters or {},
            )
        ]
        if process_name is not None
        else []
    )

    if proc_path.exists():
        with open(proc_path, "r") as f:
            proc_data = json.load(f)

        proc_upgrader = ProcessingUpgrade(old_processing_model=proc_data)
        processing = proc_upgrader.upgrade(
            processor_full_name="Fiberphotometry Processing Pipeline"
        )
        p = processing.processing_pipeline
        p.data_processes += dp
    else:
        p = PipelineProcess(
            processor_full_name="Fiberphotometry Processing Pipeline",
            data_processes=dp,
        )
        processing = Processing(processing_pipeline=p)
    if u := os.getenv("PIPELINE_URL", ""):
        p.pipeline_url = u
    if v := os.getenv("PIPELINE_VERSION", ""):
        p.pipeline_version = v
    processing.write_standard_file(output_directory=Path(output_fp))

    dd_file = Path(json_dir) / "data_description.json"
    if dd_file.exists():
        try:
            with open(dd_file, "r") as f:
                dd_data = json.load(f)
            dd_data["modality"] = [
                m
                for m in dd_data.get("modality", [])
                if isinstance(m, dict)
                and m.get("abbreviation") in ("behavior", "fib")
            ]
            dd_upgrader = DataDescriptionUpgrade(old_data_description_dict=dd_data)
            new_dd = dd_upgrader.upgrade()
            derived_dd = DerivedDataDescription.from_data_description(
                data_description=new_dd, process_name="processed"
            )
            derived_dd.write_standard_file(output_directory=Path(output_fp))
        except Exception:
            # The upgrader rejects metadata it does not understand (e.g. a
            # funding_source entry with an `investigators` field). The metadata
            # has to be fixed, so fail and name the file.
            logging.exception(f"Could not upgrade {dd_file}")
            raise
    else:
        logging.error("no input data description")


def plot_raw_dff_mc(
    nwb_file: pynwb.NWBFile,
    fiber: str,
    channels: list[str],
    method: str,
    fig_path: Path = Path("/results/dff-qc/"),
):
    """Plot raw, dF/F, and preprocessed (dF/F with motion correction) photometry traces
    for multiple channels from an NWB file.

    Parameters
    ----------
    nwb_file : NWBFile
        The Neurodata Without Borders (NWB) file containing photometry signal traces
        and their associated metadata.
    fiber : str
        The name of the fiber for which the signals should be plotted.
    channels : list of str
        A list of channel names to be plotted (e.g., ['G', 'R', 'Iso']).
    method : str
        The name of the preprocessing method used ("poly", "exp", or "bright").
    fig_path : Path, optional
        The path where the generated plot will be saved. Defaults to "/results/dff-qc/".
    """
    fig, ax = plt.subplots(3, 1, figsize=(12, 4), sharex=True)
    for i, suffix in enumerate(("", f"_dff-{method}", f"_dff-{method}_mc-iso-IRLS")):
        for ch in sorted(channels):
            if i == 0:
                trace = nwb_file.acquisition[ch + f"_{fiber}"]
            else:
                trace = nwb_file.processing["fiber_photometry"].data_interfaces[
                    ch + f"_{fiber}{suffix}"
                ]
            t, d = trace.timestamps[:], trace.data[:]
            t -= t[0]
            if ~np.isnan(t).all():
                ax[i].plot(
                    t,
                    d * 100 if i else d,
                    label=ch,
                    alpha=0.8,
                    # more color-blind-friendly g, b, and r
                    c={"G": "#009E73", "Iso": "#0072B2", "R": "#D55E00"}.get(
                        ch, f"C{i}"
                    ),
                )
        if i == 0:
            ax[i].legend()
        ax[i].set_title(
            (
                "Raw",
                r"$\Delta$F/F ('dff')",
                r"$\Delta$F/F + motion-correction ('dff_mc')",
            )[i]
        )
        ax[i].set_ylabel(("F [a.u.]", r"$\Delta$F/F [%]", r"$\Delta$F/F [%]")[i])
    tmin, tmax = np.nanmin(t), np.nanmax(t)
    ax[i].set_xlim(tmin - (tmax - tmin) / 100, tmax + (tmax - tmin) / 100)
    plt.suptitle(f"Method: {method},  ROI: {fiber}", y=1)
    plt.xlabel("Time [" + trace.unit + "]")
    plt.tight_layout(pad=0.2)
    fig_path.mkdir(parents=True, exist_ok=True)
    fig_file = fig_path / f"ROI{fiber}_{method}.png"
    plt.savefig(fig_file, dpi=200)
    plt.close()
    return fig_file


def plot_dff(
    df_fip_pp: pd.DataFrame,
    fiber: str,
    channels: list[str],
    method: str,
    fig_path: Path,
    n_frame_to_cut: int = 100,
    zoom_duration: float | None = 60.0,
) -> None:
    """Plot raw and dF/F photometry traces for multiple channels with optional zoomed insets.

    Creates a multi-panel plot showing raw fluorescence signals and baseline-corrected
    dF/F traces for each channel. When zoom_duration is specified, includes three
    zoomed inset plots showing detailed views of the beginning, middle, and end of
    the recording session.

    Parameters
    ----------
    df_fip_pp : pd.DataFrame
        Preprocessed fiber photometry dataframe containing columns:
        - 'channel': Channel names (e.g., 'G', 'R', 'Iso')
        - 'fiber_number': Fiber/ROI identifier
        - 'preprocess': Preprocessing method name
        - 'time_fip': Timestamps in seconds
        - 'signal': Raw fluorescence signal
        - 'F0': Fitted baseline signal
        - 'dFF': Baseline-corrected dF/F signal
    fiber : str
        Fiber/ROI identifier to plot (should match 'fiber_number' in dataframe).
    channels : list[str]
        List of channel names to include in the plot (e.g., ['G', 'R', 'Iso']).
        Channels will be plotted in sorted order.
    method : str
        Preprocessing method name (should match 'preprocess' in dataframe).
        Used for filtering data and in plot title.
    fig_path : Path
        Directory path where the generated plot will be saved.
        Directory will be created if it doesn't exist.
    n_frame_to_cut : int, optional
        Number of frames to exclude from the beginning when setting y-axis limits
        for raw signal plots. Helps avoid artifacts from recording start.
        Default is 100.
    zoom_duration : float or None, optional
        Duration in seconds for each zoomed inset window. If None or 0,
        creates a simpler 2-row layout without insets. If positive, creates
        a 3-row layout with inset zoom plots. Default is 60.0.

    Returns
    -------
    None
        Saves the plot as a PNG file to the specified path and closes the figure.

    Notes
    -----
    The function creates different layouts based on zoom_duration:

    - If zoom_duration is None or 0: 2 rows per channel (raw + dF/F)
    - If zoom_duration > 0: 3 rows per channel (raw + insets + dF/F)

    Inset windows show:
    - First: The first zoom_duration seconds after the cropped start (`n_frame_to_cut`)
    - Middle: Center portion of recording
    - Last: End of recording (last zoom_duration seconds)

    Color coding follows a consistent scheme:
    - Green ('G'): #009E73
    - Blue ('Iso'): #0072B2
    - Red ('R'): #D55E00
    - Baseline F0: #F0E442 (yellow)

    The saved filename follows the pattern: 'ROI{fiber}_dff-{method}.png'

    Examples
    --------
    >>> # Simple 2-row plot without insets
    >>> plot_dff(df, fiber='1', channels=['G', 'R'], method='poly',
    ...          fig_path='/results/', zoom_duration=None)

    >>> # 3-row plot with 30-second zoom windows
    >>> plot_dff(df, fiber='2', channels=['G', 'Iso', 'R'], method='exp',
    ...          fig_path='/results/', zoom_duration=30.0)
    """
    # Check if we should show insets
    show_insets = zoom_duration is not None and zoom_duration > 0
    rows_per_channel = 3 if show_insets else 2

    # Create figure and axes
    if show_insets:
        # 3-row layout with spacing between channels
        fig = plt.figure(figsize=(12, rows_per_channel * len(channels) + 0.5))
        height_ratios = []
        for c in range(len(channels)):
            height_ratios.extend([1, 1, 1])
            if c < len(channels) - 1:
                height_ratios.append(0.15)

        gs = GridSpec(
            len(height_ratios), 1, figure=fig, height_ratios=height_ratios, hspace=0.1
        )
        ax = []
        subplot_idx = 0
        for c in range(len(channels)):
            for i in range(3):
                ax.append(fig.add_subplot(gs[subplot_idx]))
                subplot_idx += 1
            if c < len(channels) - 1:
                subplot_idx += 1
    else:
        # 2-row layout
        fig, ax = plt.subplots(
            2 * len(channels), 1, figsize=(12, 2 * len(channels)), sharex=True
        )

    colors = {"G": "#009E73", "Iso": "#0072B2", "R": "#D55E00"}

    for c, ch in enumerate(sorted(channels)):
        df = df_fip_pp[
            (df_fip_pp.channel == ch)
            & (df_fip_pp.fiber_number == fiber)
            & (df_fip_pp.preprocess == method)
        ]
        t = df.time_fip.values
        t -= t[0]

        if np.isnan(t).all():
            continue

        color = colors.get(ch, f"C{c}")

        # Calculate row indices based on layout
        raw_idx = 3 * c if show_insets else 2 * c
        dff_idx = 3 * c + 2 if show_insets else 2 * c + 1
        inset_idx = 3 * c + 1 if show_insets else None

        # Plot raw signal (always first row of each channel)
        ax[raw_idx].plot(t, df.signal, label=f"raw {ch}", c=color)
        ax[raw_idx].plot(t, df.F0, label=r"fitted F$_0$", c="#F0E442")
        # A channel can have NaN samples (or none finite after the crop): keep the
        # automatic limits then instead of failing on NaN axis limits.
        signal_fit = df.signal.values[n_frame_to_cut:]
        if np.isfinite(signal_fit).any():
            mi, ma = np.nanmin(signal_fit), np.nanmax(signal_fit)
            ax[raw_idx].set_ylim(mi - 0.06 * (ma - mi), ma + 0.14 * (ma - mi))
        ax[raw_idx].legend(
            loc=(0.805, 0.77), ncol=2, borderpad=0.05
        ).get_frame().set_linewidth(0.0)
        ax[raw_idx].set_ylabel("F [a.u.]")

        # Plot dF/F signal (always last row of each channel)
        ax[dff_idx].plot(
            t, df.dFF * 100, label=f"$\\Delta$F/F {ch}", c=color, zorder=-1
        )
        ax[dff_idx].axhline(0, c="k", ls="--")
        ax[dff_idx].legend(
            loc=(0.805, 0.77), ncol=1, borderpad=0.05
        ).get_frame().set_linewidth(0.0)
        ax[dff_idx].set_ylabel(r"$\Delta$F/F [%]", y=1 if show_insets else 0.5)

        # Mark the cropped start (not used for the fits). Timestamps can be NaN:
        # use the first finite one at or after the crop.
        t_after = t[min(n_frame_to_cut, len(t) - 1) :]
        t_after = t_after[np.isfinite(t_after)]
        t_crop = t_after[0] if len(t_after) else np.nan
        if n_frame_to_cut > 0 and np.isfinite(t_crop):
            for a in (ax[raw_idx], ax[dff_idx]):
                a.axvspan(t[0], t_crop, color="0.88", zorder=-3, lw=0)
                a.axvline(t_crop, color="0.4", lw=0.8, zorder=3)

        # Share x-axis between raw and dF/F
        if show_insets:
            ax[dff_idx].sharex(ax[raw_idx])

        # Add insets if requested
        if show_insets:
            t_total = t[-1] - t[0]
            t_start = t_crop  # first finite timestamp after the crop
            zoom_windows = [
                (t_start, t_start + zoom_duration),
                (
                    t[0] + (t_total - zoom_duration) / 2,
                    t[0] + (t_total + zoom_duration) / 2,
                ),
                (max(t[-1] - zoom_duration, t[0]), t[-1]),
            ]

            ax[inset_idx].axis("off")

            for j, (start_time, end_time) in enumerate(zoom_windows):
                inset_ax = inset_axes(
                    ax[inset_idx],
                    width="100%",
                    height="100%",
                    loc="center",
                    bbox_to_anchor=([0.01, 0.34, 0.67][j], 0.0, 0.32, 0.8),
                    bbox_transform=ax[inset_idx].transAxes,
                )

                mask = (t >= start_time) & (t <= end_time)
                if np.any(mask):
                    t_zoom, dff_zoom = t[mask], df.dFF.values[mask] * 100

                    inset_ax.plot(t_zoom, dff_zoom, c=color, linewidth=1.5)
                    inset_ax.axhline(0, c="k", ls="--")
                    inset_ax.grid(True, alpha=0.8)
                    inset_ax.set_xlim(start_time, end_time)

                    if len(dff_zoom) > 0:
                        y_margin = 0.1 * (dff_zoom.max() - dff_zoom.min())
                        try:
                            inset_ax.set_ylim(
                                np.nanmin(dff_zoom) - y_margin,
                                np.nanmax(dff_zoom) + y_margin,
                            )
                        except ValueError:
                            pass

                    inset_ax.set_title(
                        f"{['First', 'Middle', 'Last'][j]} {zoom_duration:.0f}s"
                        + (" after crop" if j == 0 and n_frame_to_cut > 0 else ""),
                        fontsize=10,
                        y=0.94,
                    )
                    inset_ax.set_xticks([])
                    inset_ax.set_yticks([])

                    mark_inset(
                        ax[dff_idx],
                        inset_ax,
                        loc1=1,
                        loc2=3,
                        fc="none",
                        ec="#333333",
                        alpha=0.8,
                        linestyle="--",
                        linewidth=1,
                    )

    # Set x-limits and labels
    tmin, tmax = np.nanmin(t), np.nanmax(t)
    margin = (tmax - tmin) / 100

    for c in range(len(channels)):
        raw_idx = 3 * c if show_insets else 2 * c
        dff_idx = 3 * c + 2 if show_insets else 2 * c + 1

        ax[raw_idx].set_xlim(tmin - margin, tmax + margin)
        ax[dff_idx].set_xlim(tmin - margin, tmax + margin)
        plt.setp(ax[raw_idx].get_xticklabels(), visible=False)

        # Show x-labels only on last channel's dF/F row
        if c < len(channels) - 1:
            plt.setp(ax[dff_idx].get_xticklabels(), visible=False)
        else:
            ax[dff_idx].set_xlabel("Time [s]")

    # Layout adjustments
    if show_insets:
        plt.suptitle(
            f"$\\bf{{\Delta F/F_0}}$  Method: {method},  ROI: {fiber}", y=0.995
        )
        layout_params = {1: (0.935, 0.13), 2: (0.96, 0.07), 3: (0.97, 0.05)}
        top, bottom = layout_params.get(
            len(channels), (0.98, 0.04)
        )  # Default for 4+ channels
        plt.subplots_adjust(hspace=0.3, top=top, bottom=bottom, left=0.06, right=0.995)
    else:
        plt.suptitle(
            f"$\\bf{{\Delta F/F_0}}$  Method: {method},  ROI: {fiber}", y=0.985
        )
        plt.tight_layout(pad=0.2, h_pad=0)

    fig_path.mkdir(parents=True, exist_ok=True)
    fig_file = fig_path / f"ROI{fiber}_dff-{method}.png"
    plt.savefig(fig_file, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def plot_motion_correction(
    df_fip_pp: pd.DataFrame,
    fiber: str,
    channels: list[str],
    method: str,
    fig_path: Path,
    coeffs: dict[str, dict[str, dict]],
    intercepts: dict[str, dict[str, dict]],
    weights: dict[str, dict[str, dict]],
    cutoff_freq_motion: float,
    cutoff_freq_noise: float,
    fs: float = 20,
) -> None:
    """Plot dF/F and motion-corrected dF/F photometry traces for multiple channels.

    Parameters
    ----------
    df_fip_pp : pd.DataFrame
        The dataframe with the preprocessed FIP data containing F, dF/F and F0 traces.
    fiber : str
        The name of the fiber for which the signals should be plotted.
    channels : list of str
        A list of channel names to be plotted (e.g., ['G', 'R', 'Iso']).
    method : str
        The name of the preprocessing method used ("poly", "exp", or "bright").
    fig_path : Path
        The path where the generated plot will be saved.
    coeffs : dict of dict of dict
        The regression coefficients, indexed as coeffs[method][fiber][channel].
    intercepts : dict of dict of dict
        The regression intercepts, indexed as intercepts[method][fiber][channel].
    weights : dict of dict of dict
        The regression weights, indexed as weights[method][fiber][channel].
    cutoff_freq_motion : float
        Cutoff frequency of the lowpass Butterworth filter that's only
        applied for estimating the regression coefficient, in Hz.
    cutoff_freq_noise : float
        Cutoff frequency of the lowpass Butterworth filter
        that's applied to filter out noise, in Hz.
    fs : float, optional
        Sampling rate of the signal, in Hz. Defaults to 20.

    Returns
    -------
    None
        The function saves the plot to the specified fig_path.
    """
    cut = cutoff_freq_noise is not None and cutoff_freq_noise < fs / 2
    # more color-blind-friendly g, b, and r
    colors = {"G": "#009E73", "Iso": "#0072B2", "R": "#D55E00", "filtered": "#F0E442"}
    rows = 3 * len(channels) - 3
    fig = plt.figure(figsize=(15, rows))
    gs = GridSpec(rows, 3, width_ratios=[11, 1, 3.4])

    def plot_psd(ax, data, color, cut=False):
        """Helper function to create Power Spectral Density plots.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis on which to plot the PSD.
        data : array-like
            The data to compute the PSD for.
        color : str
            The color to use for the plot.
        cut : bool, optional
            Whether to cut the frequency range. Defaults to False.

        Returns
        -------
        matplotlib.axes.Axes
            The axis with the PSD plot.
        """
        # np.asarray guards against pandas Series input: scipy>=1.15's welch
        # slices internally with an Ellipsis+tuple index that Series.__getitem__
        # doesn't support (raises KeyError), whereas ndarray input works fine.
        # one contiguous run: dropping NaN frames inside would shift the frequencies
        data = longest_finite_run(data)
        if data.size == 0:
            return ax
        psd = np.array(welch(data * 100, nperseg=1024))[:, 1:-1]
        if cut:
            psd = psd[:, psd[0] < min(0.5, 1.25 * cutoff_freq_noise / fs)]
        ax.loglog(psd[0] * fs, psd[1], c=color)
        return ax

    left_axes = []
    center_axes = []
    right_axes = []
    df_iso = df_fip_pp[
        (df_fip_pp.channel == "Iso")
        & (df_fip_pp.fiber_number == fiber)
        & (df_fip_pp.preprocess == method)
    ]
    t = df_iso.time_fip.values
    t -= t[0]
    for c, ch in enumerate(sorted([ch for ch in channels if ch != "Iso"])):
        df = df_fip_pp[
            (df_fip_pp.channel == ch)
            & (df_fip_pp.fiber_number == fiber)
            & (df_fip_pp.preprocess == method)
        ]
        color = colors.get(ch, f"C{c}")
        coef = coeffs[method][str(fiber)][ch]
        intercept = intercepts[method][str(fiber)][ch]
        weight = weights[method][str(fiber)][ch]
        # Create subplots in the left and center column (sharing x-axis)
        for i in range(3):
            ax = fig.add_subplot(
                gs[3 * c + i, 0], sharex=(None if c + i == 0 else left_axes[0])
            )
            ax2 = fig.add_subplot(
                gs[3 * c + i, 1], sharex=(None if c + i == 0 else center_axes[0])
            )
            if i < 2:
                if cut:
                    sos = butter(N=2, Wn=cutoff_freq_noise, fs=fs, output="sos")
                    noise_filt = lambda x: filtfilt_finite(
                        sos, np.asarray(x, dtype=float)[:, None]
                    )[:, 0]
                else:
                    noise_filt = lambda x: x
                ax.plot(
                    t,
                    (noise_filt(df["dFF"]) if i == 0 else df["filtered"]) * 100,
                    c=color,
                    label=(("", "low-passed ")[i] + ch),
                )
                plot_psd(
                    ax2, df["dFF"] if i == 0 else df["filtered"], color, i == 1 and cut
                )
                if i == 0:
                    ax.plot(
                        t,
                        (intercept + noise_filt(df_iso["dFF"]) * coef) * 100,
                        c=colors["Iso"],
                        label="regressed Iso",
                        alpha=0.8,
                    )
                    plot_psd(ax2.twinx(), df_iso["dFF"], colors["Iso"]).tick_params(
                        axis="y", which="both", colors=colors["Iso"]
                    )
                else:
                    ax2.axvline(cutoff_freq_motion, c="k", ls="--")
                    plot_psd(
                        ax2.twinx(), df_iso["filtered"], colors["filtered"], cut
                    ).tick_params(axis="y", which="both", colors=colors["filtered"])
                ax.plot(
                    t,
                    (intercept + df_iso["filtered"] * coef) * 100,
                    c=colors["filtered"],
                    label="low-passed Iso (scaled)",
                )
            else:
                ax.plot(
                    t, df["motion_corrected"] * 100, c=color, label=f"corrected {ch}"
                )
                plot_psd(ax2, df["motion_corrected"], color, cut)
                if cut:
                    ax2.axvline(cutoff_freq_noise, c="k", ls="--")
            ax.legend(
                ncol=3, loc=(0.01, 0.77), borderpad=0.05
            ).get_frame().set_linewidth(0.0)
            ax2.tick_params(axis="y", which="both", colors=color)
            left_axes.append(ax)
            center_axes.append(ax2)

        # Create subplots in the right column, each spanning 3 rows
        ax = fig.add_subplot(
            gs[3 * c : 3 * c + 3, 2], sharex=(None if c == 0 else right_axes[0])
        )
        valid = np.isfinite(weight)
        if valid.any():
            sc = ax.scatter(
                df_iso["filtered"].values[valid] * 100,
                df["filtered"].values[valid] * 100,
                s=0.02 + 0.08 * weight[valid],
                c=weight[valid],
                label="low-passed",
                alpha=0.5,
            )
        else:
            sc = ax.scatter(
                [], [], c=[], cmap="viridis", norm=Normalize(vmin=0, vmax=1)
            )
        plt.colorbar(sc, fraction=0.05, pad=0.03).set_label("IRLS weight")
        x, y = np.array(ax.get_xlim()), ax.get_ylim()
        ax.plot(x, intercept * 100 + coef * x, c="k", label="regression")
        ax.set_ylim(y)
        ax.legend(
            loc="lower right", markerscale=12, borderpad=0.05
        ).get_frame().set_linewidth(0.0)
        ax.set_ylabel(ch, color=color, labelpad=-3)
        ax.set_title(f"Regression coeff.: {coef:.4f}", fontsize=12, y=0.9)
        right_axes.append(ax)

    # Hide x-tick labels for all but the bottom subplots
    for ax in left_axes[:-1] + center_axes[:-1] + right_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    tmin, tmax = np.nanmin(t), np.nanmax(t)
    left_axes[-1].set_xlim(tmin - (tmax - tmin) / 100, tmax + (tmax - tmin) / 100)
    left_axes[-1].set_xlabel("Time [s]")
    left_axes[rows // 2].set_ylabel(
        "$\Delta$F/F [%]", y=(1.1, 0.5)[rows % 2], labelpad=10
    )
    center_axes[-1].set_xlabel("Frequency [Hz]")
    center_axes[rows // 2].set_ylabel("PSD", y=(1.1, 0.5)[rows % 2])
    right_axes[-1].set_xlabel("Iso", color=colors["Iso"])
    plt.suptitle(
        f"$\\bf{{Motion\;correction}}$   Methods: {method} & iso-IRLS,  ROI: {fiber}",
        y=0.99,
    )
    plt.tight_layout(pad=0.2, h_pad=0, w_pad=0)
    for ax in center_axes:
        pos = ax.get_position()
        ax.set_position([pos.x0 - 0.02, pos.y0, pos.width + 0.015, pos.height])

    fig_path.mkdir(parents=True, exist_ok=True)
    fig_file = fig_path / f"ROI{fiber}_dff-{method}_mc-iso-IRLS.png"
    plt.savefig(fig_file, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def _calibration_ratio(signal: np.ndarray, f0: np.ndarray) -> tuple[float, float]:
    """Negative-residual calibration ratio of a fitted baseline.

    The median absolute negative residual (`signal - f0`) over what Gaussian
    noise at the trace's own std would give (0.6745 * sigma), as in
    `aind_ophys_dff_library.triexp_dff`'s model selection. Sigma is the MAD
    estimate (`noise_std(..., method="mad")`): Welch can fall well below the
    true noise on dense-transient traces and inflate the ratio. A ratio far
    from 1 suggests a biased fit or an over- or under-aggressive robust fit
    (it is not exactly 1 on real data with transients).

    With `f0=0` an already-centered trace is checked for its own
    residual-to-noise consistency.

    Returns
    -------
    ratio, sigma : float
        `ratio` is NaN if 10 or fewer residuals are negative, or sigma is 0.
    """
    resid = signal - f0
    valid = np.isfinite(resid)
    if not valid.any():
        return np.nan, np.nan
    sigma = float(noise_std(signal[valid], method="mad"))
    deep = resid[valid & (resid < 0)]
    if len(deep) <= 10 or sigma == 0:
        return np.nan, sigma
    return float(np.median(-deep) / (0.6745 * sigma)), sigma


#: Fallback window (seconds relative to reward time) for sessions with no
#: GoCue-based Delay period to use instead (see `_get_pregocue_windows`).
PREGOCUE_FALLBACK_INTERVAL = (-1, 0)


def _get_pregocue_windows(
    nwb_file,
) -> tuple[Union[np.ndarray, None], Union[np.ndarray, None], Union[str, None]]:
    """Per-trial windows to align the pre-event dF/F regression to.

    Each trial's Delay period [delay_start_time, goCue_start_time), which by
    task design never overlaps the previous ITI; else a fixed window before
    reward time.

    Returns
    -------
    starts, ends : np.ndarray or None
        Per-trial window start/end times (same clock as `time_fip`); None
        if `nwb_file` has neither a GoCue-based Delay period nor a reward
        column.
    label : str or None
        "GoCue" or "reward", matching `starts`/`ends`; None if they are None.
    """
    trials = getattr(nwb_file, "trials", None)
    if trials is None:
        return None, None, None
    colnames = getattr(trials, "colnames", ())
    if "delay_start_time" in colnames and "goCue_start_time" in colnames:
        starts = np.asarray(pd.to_numeric(trials["delay_start_time"][:], errors="coerce"))
        ends = np.asarray(pd.to_numeric(trials["goCue_start_time"][:], errors="coerce"))
        valid = np.isfinite(starts) & np.isfinite(ends) & (ends > starts)
        if valid.sum() > 0:
            return starts[valid], ends[valid], "GoCue"
    for key, label in (("reward_start_time", "reward"), ("reward_time", "reward")):
        if key in colnames:
            events = np.asarray(pd.to_numeric(trials[key][:], errors="coerce"))
            events = events[np.isfinite(events)]
            if len(events) > 0:
                return (
                    events + PREGOCUE_FALLBACK_INTERVAL[0],
                    events + PREGOCUE_FALLBACK_INTERVAL[1],
                    label,
                )
    return None, None, None


def _pregocue_drift_stats(
    dff: np.ndarray, t: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> dict:
    """Per-trial pre-event mean dF/F, plus an OLS trend across trials.

    Parameters
    ----------
    dff : np.ndarray
        dF/F trace.
    t : np.ndarray
        Timestamps for `dff`, in seconds (same clock as `starts`/`ends`).
    starts, ends : np.ndarray
        Per-trial window start/end times, e.g. each trial's own
        [delay_start_time, goCue_start_time) -- see `_get_pregocue_windows`.

    Returns
    -------
    dict
        slope, intercept, slope_p : OLS fit of per-trial mean dF/F vs. window
            midpoint time [s from `t`'s first sample] (drift across the
            session), and the slope's p-value.
        total_drift : `slope` times the fitted span (last minus first
            included midpoint), in the units of `mean_dff` (a fraction);
            easier to threshold than the rate `slope`.
        mean_dff, mean_p : mean pre-event dF/F across trials, and the
            p-value of a one-sample t-test against 0.
        n_trials : number of trials with a finite pre-event mean.
        per_trial_mean : np.ndarray, one mean per trial in `starts`/`ends`
            (NaN where undefined), for plotting.
    """
    dff, t = np.asarray(dff), np.asarray(t)
    starts, ends = np.asarray(starts), np.asarray(ends)
    y = np.full(len(starts), np.nan)
    valid_windows = np.isfinite(starts) & np.isfinite(ends) & (ends > starts)

    if np.all(np.isfinite(t)) and np.all(t[1:] >= t[:-1]):
        # Searchsorted and prefix sums avoid scanning the entire trace once
        # per trial. The half-open interval includes start and excludes end.
        left = np.searchsorted(t, starts[valid_windows], side="left")
        right = np.searchsorted(t, ends[valid_windows], side="left")
        finite_dff = np.isfinite(dff)
        values = np.where(finite_dff, dff, 0.0)
        sums = np.concatenate(([0.0], np.cumsum(values)))
        counts = np.concatenate(([0], np.cumsum(finite_dff)))
        window_counts = counts[right] - counts[left]
        nonempty = window_counts > 0
        window_means = np.full(len(left), np.nan)
        window_means[nonempty] = (
            sums[right[nonempty]] - sums[left[nonempty]]
        ) / window_counts[nonempty]
        y[valid_windows] = window_means
    else:
        for i in np.flatnonzero(valid_windows):
            in_window = (t >= starts[i]) & (t < ends[i]) & np.isfinite(dff)
            if in_window.any():
                y[i] = np.mean(dff[in_window])

    valid = np.isfinite(y)
    if valid.sum() < 5:
        return dict(
            slope=np.nan,
            intercept=np.nan,
            slope_p=np.nan,
            total_drift=np.nan,
            mean_dff=np.nan,
            mean_p=np.nan,
            n_trials=int(valid.sum()),
            per_trial_mean=y,
        )
    t0 = t[0] if len(t) else 0.0
    mid_times = (starts + ends) / 2.0 - t0
    x_v, y_v = mid_times[valid], y[valid]
    reg = linregress(x_v, y_v)
    _, mean_p = ttest_1samp(y_v, popmean=0)
    span = float(x_v.max() - x_v.min())
    return dict(
        slope=float(reg.slope),
        intercept=float(reg.intercept),
        slope_p=float(reg.pvalue),
        total_drift=float(reg.slope) * span,
        mean_dff=float(y_v.mean()),
        mean_p=float(mean_p),
        n_trials=int(valid.sum()),
        per_trial_mean=y,
    )


def _pregocue_plot_name(fiber, method: str, stage: str) -> str:
    """File name of the pre-event regression plot, shared by the figure and its QC reference.

    Follows the other plots' pattern: ``ROI{fiber}_dff-{method}`` plus the plot type, then
    ``_mc-iso-IRLS`` for the motion-corrected stage (no suffix for the dF/F stage).
    """
    suffix = {"dff": "", "motion_corrected": "_mc-iso-IRLS"}[stage]
    return f"ROI{fiber}_dff-{method}_pregocue-regression{suffix}.png"


def plot_pregocue_regression(
    df_fip_pp: pd.DataFrame,
    fiber: str,
    channels: list[str],
    method: str,
    fig_path: Path,
    starts: np.ndarray,
    ends: np.ndarray,
    event_label: str,
) -> dict:
    """Plot per-trial pre-event dF/F against window midpoint time (session
    seconds, zero-based) with an OLS trend line, per channel -- a QC check
    for within-session baseline drift.

    One figure per stage: dF/F before motion correction ("dff", isolates the
    baseline fit) and after ("motion_corrected", the production output),
    matching the per-stage metrics of `create_pregocue_metric`.

    Parameters
    ----------
    df_fip_pp : pd.DataFrame
        Preprocessed fiber photometry dataframe (see `plot_dff`).
    starts, ends : np.ndarray
        Per-trial window start/end times (seconds, same clock as
        `time_fip`) -- see `_get_pregocue_windows`.
    event_label : str
        "GoCue" or "reward" -- used in the plot title/axis label.

    Returns
    -------
    dict
        `{channel: {"dff": stats, "motion_corrected": stats}}` (see
        `_pregocue_drift_stats` for the per-stage stats).
    """
    colors = {"G": "#009E73", "Iso": "#0072B2", "R": "#D55E00"}
    channels = sorted(channels)
    stage_cols = (("dff", "dFF"), ("motion_corrected", "motion_corrected"))
    fig_path.mkdir(parents=True, exist_ok=True)

    stats = {ch: {} for ch in channels}
    for stage, col in stage_cols:
        fig, axes = plt.subplots(
            1, len(channels), figsize=(4.5 * len(channels), 4), squeeze=False
        )
        for c, ch in enumerate(channels):
            ax = axes[0, c]
            df = df_fip_pp[
                (df_fip_pp.channel == ch)
                & (df_fip_pp.fiber_number == fiber)
                & (df_fip_pp.preprocess == method)
            ]
            color = colors.get(ch, f"C{c}")
            t = df.time_fip.values
            s = _pregocue_drift_stats(df[col].values, t, starts, ends)
            stats[ch][stage] = s

            # Zero-based like the other QC plots' time axis (plot_dff,
            # plot_motion_correction); matches what _pregocue_drift_stats
            # itself regresses against.
            t0 = t[0] if len(t) else 0.0
            mid_times = (starts + ends) / 2.0 - t0
            valid = np.isfinite(s["per_trial_mean"])
            ax.scatter(
                mid_times[valid], s["per_trial_mean"][valid] * 100, s=8, alpha=0.5, c=color
            )
            if np.isfinite(s["slope"]):
                ax.plot(
                    mid_times[valid],
                    (s["intercept"] + s["slope"] * mid_times[valid]) * 100,
                    c="k",
                    lw=1.5,
                )
            ax.axhline(0, c="k", ls="--", lw=0.8)
            ax.set_title(ch, color=color, fontsize=9)
            ax.set_xlabel("Session time [s]")
            if c == 0:
                ax.set_ylabel(rf"pre-{event_label} $\Delta$F/F [%]")
            ax.annotate(
                f"mean={s['mean_dff']*100:.3f}% (p={s['mean_p']:.2g})\n"
                f"slope={s['slope']*100:.2e}%/s (p={s['slope_p']:.2g})\n"
                f"n={s['n_trials']}",
                xy=(0.03, 0.97),
                xycoords="axes fraction",
                va="top",
                fontsize=8,
            )

        plt.suptitle(
            f"Pre-{event_label} $\\Delta F/F_0$ regression ({stage})   "
            f"Method: {method},  ROI: {fiber}",
            y=1.02,
        )
        plt.tight_layout()

        fig_file = fig_path / _pregocue_plot_name(fiber, method, stage)
        plt.savefig(fig_file, dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close()

    return stats


#: LaTeX of the fitted baseline F0(t) per method, shown in the baseline-level metric's description.
BASELINE_FORMULAS = {
    "poly": "$$a t^4 + b t^3 + c t^2 + d t + e$$",
    "exp": "$$a \exp(-b t) + c \exp(-d t)$$",
    "tri-exp": "$$a \exp(-b t) + c \exp(-d t) + e \exp(-f t) + g$$",
    "bright": (
        "$$b_{inf} \cdot (1 + b_{slow}\exp(-t/t_{slow}) + b_{fast}\exp(-t/t_{fast}) + "
        "b_{rapid}\exp(-t/t_{rapid})) \cdot (1 - b_{bright}\exp(-t/t_{bright}))$$"
    ),
    "bright-v2": (
        "$$b_{inf} + b_1\exp(-t/\\tau_1) + b_2\exp(-t/\\tau_2) + b_3\exp(-t/\\tau_3) + "
        "b_{bright}\exp(-t/\\tau_{bright})$$"
    ),
}


#: The ratio is asymmetric around 1 (transient contamination pushes F0 up, so
#: the upper tail is long), so the bounds apply to `ratio` itself, not to a
#: symmetric `|ratio - 1|` band. Set for the MAD noise estimate, whose ratio is
#: rarely below 1.
CALIBRATION_PASS_LOWER = 0.9
CALIBRATION_PASS_UPPER = 1.4
CALIBRATION_FAIL_UPPER = 2.5
CALIBRATION_FAIL_LOWER = 0.8


def _worst_status(statuses):
    """Worst per-channel status: FAIL > Pending > PASS (the
    `aind_qcportal_schema.CheckboxMetric` convention)."""
    if Status.FAIL in statuses:
        return Status.FAIL
    if not statuses or Status.PENDING in statuses:
        return Status.PENDING
    return Status.PASS


def _auto_status_history(status):
    """Single-entry status_history for an automatically-computed status."""
    return [
        QCStatus(
            evaluator="Pending review" if status == Status.PENDING else "Automatic",
            timestamp=dt.now(),
            status=status,
        )
    ]


def _rounded(values, decimals):
    """`values` as a list rounded for the stored QC table (NaN stays NaN).

    Applied after the status is decided, so the limits see full precision.
    """
    return np.round(np.asarray(values, dtype=float), decimals).tolist()


def create_calibration_metric(fiber, method, ratio_by_channel):
    """Create the calibration-ratio QC metric from `{channel: ratio}`.

    dF/F stage only (see `_calibration_ratio`): after motion correction its
    sigma assumes high-frequency noise that `motion_correct`'s final filter
    suppresses, which would inflate the ratio by the attenuation.

    Per channel, a NaN ratio stays Pending; otherwise FAIL outside
    `[CALIBRATION_FAIL_LOWER, CALIBRATION_FAIL_UPPER]`, PASS in
    `[CALIBRATION_PASS_LOWER, CALIBRATION_PASS_UPPER)`, else Pending. The
    overall status is the worst across channels.
    """
    channel_statuses = []
    for ratio in ratio_by_channel.values():
        if not np.isfinite(ratio):
            channel_statuses.append(Status.PENDING)
        elif ratio < CALIBRATION_FAIL_LOWER or ratio > CALIBRATION_FAIL_UPPER:
            channel_statuses.append(Status.FAIL)
        elif CALIBRATION_PASS_LOWER <= ratio < CALIBRATION_PASS_UPPER:
            channel_statuses.append(Status.PASS)
        else:
            channel_statuses.append(Status.PENDING)

    status = _worst_status(channel_statuses)

    return QCMetric(
        name=f"Calibration ratio of ROI {fiber} using method '{method}'",
        reference=f"dff-qc/ROI{fiber}_dff-{method}.png",
        status_history=_auto_status_history(status),
        value={
            "index": list(ratio_by_channel),
            "ratio": _rounded(list(ratio_by_channel.values()), 4),
        },
        description=(
            "Per-channel calibration ratio (dF/F stage only, noise from the "
            "MAD estimate). Expected near 1. Pending if NaN; else fails if ratio outside "
            f"[{CALIBRATION_FAIL_LOWER:g}, {CALIBRATION_FAIL_UPPER:g}], "
            f"passes if in [{CALIBRATION_PASS_LOWER:g}, "
            f"{CALIBRATION_PASS_UPPER:g}), else Pending. Worst channel "
            "status wins."
        ),
    )


#: |mean dF/F| and |total_drift| [%] bounds for auto-pass/fail; values in
#: between stay Pending.
DRIFT_FAIL_THRESHOLD_PCT = 5.0
DRIFT_PASS_THRESHOLD_PCT = 1.0
#: Trials needed to trust mean_dff/total_drift; fewer is Pending (typically a
#: session without a GoCue-based Delay period).
DRIFT_MIN_TRIALS = 20


def create_pregocue_metric(fiber, method, event_label, stats_by_channel):
    """Create one QC metric per stage for pre-event dF/F drift across trials.

    `stats_by_channel` is `{channel: {stage: stats}}`, with `stage` "dff"
    (before motion correction) or "motion_corrected" (after); see
    `_pregocue_drift_stats` and aind-fip-dff#75. Values are channel-indexed
    so the QC portal renders a table.

    Per channel (Iso excluded after motion correction, where it is 0 by
    construction): Pending below `DRIFT_MIN_TRIALS` trials; otherwise FAIL if
    `|mean_dff|` or `|total_drift|` exceeds `DRIFT_FAIL_THRESHOLD_PCT`, PASS
    if both are under `DRIFT_PASS_THRESHOLD_PCT`, else Pending. Both are
    checked so a session that drifts but starts and ends near 0 is caught.
    The overall status is the worst across channels.

    Returns
    -------
    list of QCMetric
        One per stage present in `stats_by_channel`.
    """
    channels = list(stats_by_channel.keys())
    stages = sorted({stage for stats in stats_by_channel.values() for stage in stats})
    # `intercept` is left out: it only draws the regression line in the plot.
    fields = ["mean_dff", "mean_p", "slope", "slope_p", "total_drift", "n_trials"]

    metrics = []
    for stage in stages:
        # Channel-indexed so each column keeps one dtype (`n_trials` stays an
        # int next to tiny p-values).
        present = [ch for ch in channels if stats_by_channel[ch].get(stage) is not None]
        value = {"index": present}
        for f in fields:
            value[f] = [stats_by_channel[ch][stage][f] for ch in present]

        channel_statuses = []
        for ch in present:
            if stage == "motion_corrected" and ch == "Iso":
                continue
            s = stats_by_channel[ch][stage]
            worst_pct = max(
                abs(s[f]) * 100 if np.isfinite(s[f]) else np.inf
                for f in ("mean_dff", "total_drift")
            )
            if s["n_trials"] < DRIFT_MIN_TRIALS:
                channel_statuses.append(Status.PENDING)
            elif worst_pct > DRIFT_FAIL_THRESHOLD_PCT:
                channel_statuses.append(Status.FAIL)
            elif worst_pct < DRIFT_PASS_THRESHOLD_PCT:
                channel_statuses.append(Status.PASS)
            else:
                channel_statuses.append(Status.PENDING)

        status = _worst_status(channel_statuses)

        metrics.append(
            QCMetric(
                name=(
                    f"Pre-{event_label} dF/F drift of ROI {fiber} using "
                    f"method '{method}' ({stage})"
                ),
                reference=f"dff-qc/{_pregocue_plot_name(fiber, method, stage)}",
                status_history=_auto_status_history(status),
                value=value,
                description=(
                    f"Per-channel pre-{event_label} dF/F mean and OLS "
                    "slope (each with a p-value), implied total drift, "
                    "and trial count -- a within-session baseline-drift "
                    "check. Pending below "
                    f"{DRIFT_MIN_TRIALS} trials; else fails if |mean| or "
                    f"|total_drift| > {DRIFT_FAIL_THRESHOLD_PCT:g}%, "
                    f"passes if both < {DRIFT_PASS_THRESHOLD_PCT:g}%, "
                    "else Pending. Worst channel status wins."
                ),
            )
        )
    return metrics


#: Worst |baseline level| [%] over the start/middle/end windows for
#: auto-pass/fail; values in between stay Pending.
BASELINE_LEVEL_PASS_PCT = 1.0
BASELINE_LEVEL_FAIL_PCT = 5.0
#: Below this fraction of baseline samples the trace is dominated by
#: transients, the histogram mode is not the baseline, and the channel stays
#: Pending.
BASELINE_LEVEL_MIN_FRACTION = 0.9


def create_baseline_level_metric(fiber, method, stats_by_channel):
    """Create the baseline-level QC metric from `{channel: baseline_levels(...)}`.

    Levels are fractions (None where the recording is too short) and are
    reported in percent. Per-channel status as in the metric description.
    """
    channels = list(stats_by_channel)
    keys = ("start", "mid", "end")
    levels = np.array(
        [
            [stats_by_channel[ch][k] * 100 if stats_by_channel[ch] else np.nan for k in keys]
            for ch in channels
        ]
    ).reshape(len(channels), len(keys))
    worst = np.abs(levels).max(axis=1)
    frac_baseline = [
        stats_by_channel[ch]["frac_baseline"] if stats_by_channel[ch] else np.nan
        for ch in channels
    ]

    channel_statuses = []
    for w, frac in zip(worst, frac_baseline):
        if not np.isfinite(w) or frac < BASELINE_LEVEL_MIN_FRACTION:
            channel_statuses.append(Status.PENDING)
        elif w > BASELINE_LEVEL_FAIL_PCT:
            channel_statuses.append(Status.FAIL)
        elif w < BASELINE_LEVEL_PASS_PCT:
            channel_statuses.append(Status.PASS)
        else:
            channel_statuses.append(Status.PENDING)

    value = {"index": channels}
    value.update({f"{k}_pct": _rounded(levels[:, i], 3) for i, k in enumerate(keys)})
    value["worst_pct"] = _rounded(worst, 3)
    value["frac_baseline"] = _rounded(frac_baseline, 3)

    return QCMetric(
        name=f"Baseline level at start, middle and end of ROI {fiber} using method '{method}'",
        reference=f"dff-qc/ROI{fiber}_dff-{method}.png",
        status_history=_auto_status_history(_worst_status(channel_statuses)),
        value=value,
        description=(
            "Per-channel dF/F baseline level [%] in the first, middle and "
            f"last {BASELINE_WINDOW_S // 60} min (a sixth of the recording if "
            f"shorter than {6 * BASELINE_WINDOW_S // 60} min; mode of the 1 Hz low-passed "
            "trace); 0 if F0 tracks the baseline, negative if F0 is too high. "
            f"Pending below {BASELINE_LEVEL_MIN_FRACTION:g} baseline fraction "
            "(transient-dominated) or if too short; else fails if the worst "
            f"|level| > {BASELINE_LEVEL_FAIL_PCT:g}%, passes if < "
            f"{BASELINE_LEVEL_PASS_PCT:g}%, else Pending. Worst channel status wins. "
            f"F0 is fitted as $${BASELINE_FORMULAS[method].strip('$')}$$ "
            "(fitted parameters: `outputs` in processing.json)."
        ),
    )


#: Noise inflation by the Iso subtraction (see `noise_inflation`) for
#: auto-pass/fail; values in between stay Pending.
NOISE_INFLATION_PASS = 1.1
NOISE_INFLATION_FAIL = 2.0


def create_motion_noise_metric(fiber, method, stats_by_channel):
    """Create the motion-correction QC metric from `{channel: (coefficient, noise_inflation)}`.

    Covers the non-Iso channels. Per-channel status as in the metric description.
    """
    channels = list(stats_by_channel)
    coefficient = [stats_by_channel[ch][0] for ch in channels]
    noise_infl = [stats_by_channel[ch][1] for ch in channels]
    channel_statuses = []
    for infl in noise_infl:
        if not np.isfinite(infl):
            channel_statuses.append(Status.PENDING)
        elif infl > NOISE_INFLATION_FAIL:
            channel_statuses.append(Status.FAIL)
        elif infl < NOISE_INFLATION_PASS:
            channel_statuses.append(Status.PASS)
        else:
            channel_statuses.append(Status.PENDING)

    value = {
        "index": channels,
        "coefficient": _rounded(coefficient, 4),
        "noise_inflation": _rounded(noise_infl, 4),
    }

    return QCMetric(
        name=f"Motion correction of ROI {fiber} using method '{method}'",
        reference=f"dff-qc/ROI{fiber}_dff-{method}_mc-iso-IRLS.png",
        status_history=_auto_status_history(_worst_status(channel_statuses)),
        value=value,
        description=(
            "Per-channel Iso regression coefficient and the factor by which "
            "the Iso subtraction raises the MAD noise estimate of the "
            "channel (1 = none). Pending if NaN; else fails if > "
            f"{NOISE_INFLATION_FAIL:g}, passes if < {NOISE_INFLATION_PASS:g}, "
            "else Pending. Worst channel status wins."
        ),
    )


def create_curation_metric(fiber, method, stats_by_channel):
    """Create the data curation QC metric from `{channel: curation_metrics(...)}`.

    Informational, for curating sessions in the QC portal: it has no limits and always passes,
    so it never holds the evaluation's status at Pending.
    """
    channels = list(stats_by_channel)
    value = {"index": channels}
    value.update(
        {k: _rounded([stats_by_channel[ch][k] for ch in channels], 4) for k in CURATION_METRICS}
    )
    return QCMetric(
        name=f"Data curation metrics of ROI {fiber} using method '{method}'",
        reference=f"dff-qc/ROI{fiber}_dff-{method}_mc-iso-IRLS.png",
        status_history=_auto_status_history(Status.PASS),
        value=value,
        description=(
            "Per-channel metrics of the motion-corrected dF/F for data curation (the SNRs on "
            "its longest finite run, the others on all finite frames): `snr` (95th "
            "percentile peak height over the first-difference "
            "noise), `snr_envelope` (tonic + phasic SNR of the envelope + rise-rate "
            "estimator), excess `kurtosis` and `skewness`. NaN if not computable (e.g. too "
            "few peaks). Informational: no limits, always passes."
        ),
    )


def create_evaluation(method, metrics):
    """Create a QC evaluation for a specific preprocessing method.

    Parameters
    ----------
    method : str
        The preprocessing method being evaluated.
    metrics : list of QCMetric
        The metrics included in this evaluation.

    Returns
    -------
    QCEvaluation
        The created quality control evaluation.
    """
    name = f"Preprocessing using method '{method}'"
    return QCEvaluation(
        name=name,
        modality=Modality.FIB,
        stage=Stage.PROCESSING,
        metrics=metrics,
        allow_failed_metrics=False,
        description=(
            "Review the preprocessing plots to ensure accurate "
            "baseline (dF/F) and motion correction."
        ),
    )


def _process1channel(
    channel, df_fip, fiber_number, pp_name, b_percentile=0.7, n_frame_to_cut=100
):
    """Helper function to process a single channel (must be at module level for pickling)."""
    df_fip_iter = df_fip[
        (df_fip["fiber_number"] == fiber_number) & (df_fip["channel"] == channel)
    ].copy()

    NM_values = df_fip_iter["signal"].values
    timestamps = df_fip_iter["time_fip"].values
    _t0 = time.perf_counter()
    NM_preprocessed, NM_fitting_params, NM_fit = chunk_processing(
        NM_values,
        timestamps - np.nanmin(timestamps),
        method=pp_name,
        n_frame_to_cut=n_frame_to_cut,
        b_percentile=b_percentile,
        trace_id=f"{channel}_{fiber_number}",
    )
    fit_time_s = time.perf_counter() - _t0
    params_str = ", ".join(f"{v:.5g}" for v in NM_fitting_params.values())
    logging.info(
        f"Fitted parameters for {channel:>3}{fiber_number} "
        f"using method '{pp_name}' ({fit_time_s:.3f}s):  {params_str}"
    )
    df_fip_iter.loc[:, "dFF"] = NM_preprocessed
    df_fip_iter.loc[:, "preprocess"] = pp_name
    df_fip_iter.loc[:, "F0"] = NM_fit

    NM_fitting_params.update(
        {
            "preprocess": pp_name,
            "channel": channel,
            "fiber_number": fiber_number,
            "fit_time_s": fit_time_s,
        }
    )
    df_pp_params_ses = pd.DataFrame(NM_fitting_params, index=[0])
    return df_fip_iter, df_pp_params_ses


def _fiber_n_frame_to_cut(df_fip, fiber_number, channels, crop_start_s):
    """Frames covering `crop_start_s` for one fiber: the same for all its channels, from the
    timestamps of the first one."""
    df = df_fip[(df_fip["fiber_number"] == fiber_number) & (df_fip["channel"] == channels[0])]
    try:
        return n_frames_to_cut(df["time_fip"].to_numpy(dtype=float), crop_start_s)
    except ValueError as e:
        raise ValueError(f"Fiber {fiber_number}: {e}") from e


def _process1fiber(
    fiber_number,
    df_fip,
    channels,
    pp_name,
    cutoff_freq_motion,
    cutoff_freq_noise,
    serial,
    b_percentile=0.7,
    crop_start_s=5.0,
):
    """Helper function to process a single fiber (must be at module level for pickling).

    Parameters
    ----------
    fiber_number : str
        Fiber/ROI number.
    df_fip : pd.DataFrame
        Raw fiber photometry dataframe.
    channels : np.ndarray
        Array of channel names.
    pp_name : str
        Preprocessing method name.
    cutoff_freq_motion : float
        Cutoff frequency for motion filtering.
    cutoff_freq_noise : float
        Cutoff frequency for noise filtering.
    serial : bool
        Whether to process channels serially.
    b_percentile : float, optional
        Percentile for baseline calculation (see `tc_dFF`) -- 'poly'/'exp'/
        'tri-exp' only, no effect on 'bright'/'bright-v2'. Default is
        0.7 (median of the lowest 70%), matching `chunk_processing`'s own
        default.

    Returns
    -------
    tuple
        Contains five elements:
        - df_1fiber : pd.DataFrame
            Dataframe with preprocessed fiber photometry signals.
        - df_pp_params : pd.DataFrame
            Dataframe with the parameters of the preprocessing.
        - coeff : dict
            Dictionary mapping channels to regression coefficients for motion correction.
        - intercept : dict
            Dictionary mapping channels to regression intercepts for motion correction.
        - weight : dict
            Dictionary mapping channels to IRLS weights for motion correction.
    """
    n_cut = _fiber_n_frame_to_cut(df_fip, fiber_number, channels, crop_start_s)
    # dF/F - process each channel
    if serial:
        res = [
            _process1channel(ch, df_fip, fiber_number, pp_name, b_percentile, n_cut)
            for ch in channels
        ]
    else:
        res = Parallel(n_jobs=len(channels), backend="threading")(
            delayed(_process1channel)(
                ch, df_fip, fiber_number, pp_name, b_percentile, n_cut
            )
            for ch in channels
        )

    df_1fiber = pd.concat([r[0] for r in res], ignore_index=True)
    df_pp_params = pd.concat([r[1] for r in res])

    # Motion correction
    df_dff_iter = pd.DataFrame(  # convert to #frames x #channels
        np.column_stack(
            [df_1fiber[df_1fiber["channel"] == c]["dFF"].values for c in channels]
        ),
        columns=channels,
    )
    # Run motion correction
    df_mc_iter, df_filt_iter, coeff, intercept, weight = motion_correct(
        df_dff_iter,
        cutoff_freq_motion=cutoff_freq_motion,
        cutoff_freq_noise=cutoff_freq_noise,
        n_frame_to_cut=n_cut,
    )
    # Convert back to a table with columns channel and signal
    df_1fiber["motion_corrected"] = df_mc_iter.melt(
        var_name="channel", value_name="motion_corrected"
    ).motion_corrected
    df_1fiber["filtered"] = df_filt_iter.melt(
        var_name="channel", value_name="filtered"
    ).filtered
    return df_1fiber, df_pp_params, coeff, intercept, weight


def write_fit_timing(df_pp_params: pd.DataFrame, output_dir: Path) -> None:
    """Write per-(method, fiber, channel) fit timing to `dff_timing.csv`.

    This is the time of each fit, not cumulative processing time. Under
    `--parallel` (threading), `fit_time_s` can include contention with sibling
    channels, so it is only precise for a serial (`--serial`, the default) run.
    """
    df_pp_params[["preprocess", "channel", "fiber_number", "fit_time_s"]].to_csv(
        Path(output_dir) / "dff_timing.csv", index=False
    )


def process_nwb_file(
    nwb_file_path: Path,
    args,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict,
    dict,
    dict,
    list,
    Union[np.ndarray, None],
    Union[np.ndarray, None],
    Union[str, None],
]:
    """Process a single NWB file: compute dF/F and motion correction.

    Parameters
    ----------
    nwb_file_path : Path
        Path to the NWB file to process (will be written to).
    args : argparse.Namespace
        Command-line arguments containing processing parameters.

    Returns
    -------
    tuple
        Contains:
        - df_fip_pp : pd.DataFrame
            Preprocessed dataframe with dF/F and motion-corrected traces.
        - df_pp_params : pd.DataFrame
            Fitting parameters for each fiber/channel/method.
        - coeffs : dict
            Regression coefficients by method.
        - intercepts : dict
            Regression intercepts by method.
        - weights : dict
            IRLS weights by method.
        - methods : list
            List of preprocessing methods used.
        - pregocue_starts, pregocue_ends : np.ndarray or None
            Per-trial pre-event window start/end times, for the pre-event
            drift QC plot/metric. None if neither a GoCue-based Delay
            period nor a reward time is present.
        - event_label : str or None
            "GoCue" or "reward", matching the windows; None if they are None.
    """
    # Open NWB file and convert to dataframe
    with NWBZarrIO(path=str(nwb_file_path), mode="r") as io:
        nwb_file = io.read()
        df_fip = nwb_utils.nwb_to_dataframe(nwb_file)
        pregocue_starts, pregocue_ends, event_label = _get_pregocue_windows(nwb_file)

    df_fip_pp = pd.DataFrame()
    df_pp_params = pd.DataFrame()
    coeffs, intercepts, weights = {}, {}, {}
    fiber_numbers = df_fip["fiber_number"].unique()
    channels = df_fip["channel"].unique()
    channels = channels[~pd.isna(channels)]

    for pp_name in args.dff_methods:
        if pp_name not in ["poly", "exp", "tri-exp", "bright", "bright-v2"]:
            continue

        if args.serial:
            res = [
                _process1fiber(
                    fib,
                    df_fip,
                    channels,
                    pp_name,
                    args.cutoff_freq_motion,
                    args.cutoff_freq_noise,
                    args.serial,
                    args.b_percentile,
                    args.crop_start_s,
                )
                for fib in fiber_numbers
            ]
        else:
            res = Parallel(n_jobs=-1)(
                delayed(_process1fiber)(
                    fib,
                    df_fip[df_fip.fiber_number == str(fib)],
                    channels,
                    pp_name,
                    args.cutoff_freq_motion,
                    args.cutoff_freq_noise,
                    args.serial,
                    args.b_percentile,
                    args.crop_start_s,
                )
                for fib in fiber_numbers
            )

        df_fip_pp = pd.concat([df_fip_pp] + [r[0] for r in res])
        df_pp_params = pd.concat([df_pp_params] + [r[1] for r in res])
        # Key by fiber number, not list position: fibers need not be 0..N-1
        # (e.g. an NWB with only fiber 1).
        coeffs[pp_name] = {str(fib): r[2] for fib, r in zip(fiber_numbers, res)}
        intercepts[pp_name] = {str(fib): r[3] for fib, r in zip(fiber_numbers, res)}
        weights[pp_name] = {str(fib): r[4] for fib, r in zip(fiber_numbers, res)}

    methods = list(df_fip_pp.preprocess.unique())

    # Write back to NWB
    with NWBZarrIO(path=str(nwb_file_path), mode="r+") as io:
        nwb_file = io.read()

        for method in methods:
            for signal, suffix in (
                ("dFF", f"_dff-{method}"),
                ("motion_corrected", f"_dff-{method}_mc-iso-IRLS"),
            ):
                # format the processed traces as dict for conversion to nwb
                dict_from_df = nwb_utils.split_fip_traces(
                    df_fip_pp[df_fip_pp.preprocess == method], signal=signal
                )
                # and add them to the original nwb
                nwb_file = nwb_utils.attach_dict_fip(nwb_file, dict_from_df, suffix)

        io.write(nwb_file)
        logging.info(
            "Successfully updated the nwb with preprocessed data"
            f" using methods {methods}"
        )

    return (
        df_fip_pp,
        df_pp_params,
        coeffs,
        intercepts,
        weights,
        methods,
        pregocue_starts,
        pregocue_ends,
        event_label,
    )


def _plot_both(
    fiber,
    method,
    df_fip_pp,
    channels,
    output_dir,
    coeffs,
    intercepts,
    weights,
    cutoff_freq_motion,
    cutoff_freq_noise,
    pregocue_starts=None,
    pregocue_ends=None,
    event_label=None,
    crop_start_s=5.0,
):
    """Helper function to plot both dff and motion correction (must be at
    module level for pickling). Returns `plot_pregocue_regression`'s stats
    (or None) for the caller to reuse instead of recomputing."""
    output_dir = Path(output_dir)
    plot_dff(
        df_fip_pp,
        fiber,
        channels,
        method,
        output_dir / "dff-qc",
        n_frame_to_cut=_fiber_n_frame_to_cut(df_fip_pp, fiber, channels, crop_start_s),
    )
    plot_motion_correction(
        df_fip_pp,
        fiber,
        channels,
        method,
        output_dir / "dff-qc",
        coeffs,
        intercepts,
        weights,
        cutoff_freq_motion,
        cutoff_freq_noise,
    )
    if pregocue_starts is not None:
        return plot_pregocue_regression(
            df_fip_pp,
            fiber,
            channels,
            method,
            output_dir / "dff-qc",
            pregocue_starts,
            pregocue_ends,
            event_label,
        )
    return None


#: Names of the fitted baseline parameters per method, in the order of `df_pp_params`' columns.
FIT_PARAMETER_NAMES = {
    "poly": [*"abcde"],
    "exp": [*"abcd"],
    "tri-exp": [*"abcdefg"],
    "bright": [
        "b_inf",
        "b_slow",
        "b_fast",
        "b_rapid",
        "b_bright",
        "t_slow",
        "t_fast",
        "t_rapid",
        "t_bright",
    ],
    "bright-v2": [
        "b_inf",
        "b1",
        "tau1",
        "b2",
        "tau2",
        "b3",
        "tau3",
        "b_bright",
        "tau_bright",
    ],
}


def fit_parameters(df_pp_params, coeffs, intercepts):
    """Fitted parameters as `{method: {fiber: {channel: {name: value}}}}`.

    The baseline (F0) parameters of every channel, plus `motion_coefficient`
    and `motion_intercept` of the regression on Iso (`coeffs` and
    `intercepts`, indexed as `[method][fiber][channel]`), so that all
    channels have the same keys. Iso is the regressor: 1 and 0 by
    construction. A channel too short to fit has NaN, written as null.
    Recorded as `outputs` of the dF/F process in `processing.json`.
    """
    out = {}
    for _, row in df_pp_params.iterrows():
        method, names = row["preprocess"], FIT_PARAMETER_NAMES[row["preprocess"]]
        fiber, channel = str(row["fiber_number"]), row["channel"]
        params = {name: float(row[i]) for i, name in enumerate(names)}
        if channel in coeffs[method][fiber]:
            params["motion_coefficient"] = float(coeffs[method][fiber][channel])
            params["motion_intercept"] = float(intercepts[method][fiber][channel])
        out.setdefault(method, {}).setdefault(fiber, {})[channel] = params
    return out


def generate_qc_plots(
    df_fip_pp: pd.DataFrame,
    coeffs: dict,
    intercepts: dict,
    weights: dict,
    methods: list,
    args,
    output_dir: Path,
    pregocue_starts: Union[np.ndarray, None] = None,
    pregocue_ends: Union[np.ndarray, None] = None,
    event_label: Union[str, None] = None,
) -> QualityControl:
    """Generate QC plots and return QualityControl object.

    Parameters
    ----------
    df_fip_pp : pd.DataFrame
        Preprocessed fiber photometry dataframe.
    coeffs : dict
        Regression coefficients by method.
    intercepts : dict
        Regression intercepts by method.
    weights : dict
        IRLS weights by method.
    methods : list
        List of preprocessing methods used.
    args : argparse.Namespace
        Command-line arguments.
    output_dir : Path
        Output directory for QC plots.
    pregocue_starts, pregocue_ends : np.ndarray or None, optional
        Per-trial pre-event window start/end times for the pre-event drift
        QC plot and metric; see `_get_pregocue_windows`. Skipped if None.
    event_label : str or None, optional
        "GoCue" or "reward", matching the windows.

    Returns
    -------
    QualityControl
        Quality control object with evaluations.
    """
    channels = df_fip_pp["channel"].unique()
    fibers = df_fip_pp["fiber_number"].unique()

    # Prepare arguments for parallel plotting
    plot_args = [
        (
            fiber,
            method,
            df_fip_pp[
                (df_fip_pp.fiber_number == fiber) & (df_fip_pp.preprocess == method)
            ],
            channels,
            output_dir,
            coeffs,
            intercepts,
            weights,
            args.cutoff_freq_motion,
            args.cutoff_freq_noise,
            pregocue_starts,
            pregocue_ends,
            event_label,
            args.crop_start_s,
        )
        for fiber, method in itertools.product(fibers, methods)
    ]

    if args.serial:
        plot_results = [_plot_both(*args_tuple) for args_tuple in plot_args]
    else:
        plot_results = Parallel(n_jobs=-1)(
            delayed(_plot_both)(*args_tuple) for args_tuple in plot_args
        )
    # {(fiber, method): plot_pregocue_regression's stats or None}, reused below.
    pregocue_by_fiber_method = {
        (args_tuple[0], args_tuple[1]): result
        for args_tuple, result in zip(plot_args, plot_results)
    }

    evaluations = []
    for method in methods:
        metrics = []
        for fiber in fibers:
            ratio_by_channel, drift_by_channel = {}, {}
            level_by_channel, noise_by_channel = {}, {}
            curation_by_channel = {}
            for ch in channels:
                df = df_fip_pp[
                    (df_fip_pp.channel == ch)
                    & (df_fip_pp.fiber_number == fiber)
                    & (df_fip_pp.preprocess == method)
                ]
                if df.empty:
                    continue
                # Calibration ratio is "dff"-stage only -- see
                # create_calibration_metric's docstring for why. Drift
                # stats (below) don't share that problem, so those are
                # still computed at both stages.
                ratio_dff, _ = _calibration_ratio(df.dFF.values, 0)
                ratio_by_channel[ch] = ratio_dff
                fs = 1 / np.nanmedian(np.diff(df.time_fip.values))
                level_by_channel[ch] = baseline_levels(df.dFF.values, fs)
                if ch != "Iso":
                    noise_by_channel[ch] = (
                        coeffs[method][str(fiber)][ch],
                        noise_inflation(
                            df.dFF.values,
                            df.motion_corrected.values,
                            MOTION_CORRECT_FS,
                            args.cutoff_freq_noise,
                        ),
                    )
                    # On the trace that is analyzed downstream; Iso's corrected trace is 0.
                    curation_by_channel[ch] = curation_metrics(df.motion_corrected.values, fs)
                if pregocue_starts is not None:
                    # Reuse the plotting pass's own stats; recompute only
                    # if unexpectedly missing.
                    reused = (pregocue_by_fiber_method.get((fiber, method)) or {}).get(ch)
                    drift_by_channel[ch] = reused or {
                        "dff": _pregocue_drift_stats(
                            df.dFF.values, df.time_fip.values, pregocue_starts, pregocue_ends
                        ),
                        "motion_corrected": _pregocue_drift_stats(
                            df.motion_corrected.values,
                            df.time_fip.values,
                            pregocue_starts,
                            pregocue_ends,
                        ),
                    }
            metrics.append(create_calibration_metric(fiber, method, ratio_by_channel))
            metrics.append(create_baseline_level_metric(fiber, method, level_by_channel))
            if pregocue_starts is not None:
                metrics.extend(
                    create_pregocue_metric(fiber, method, event_label, drift_by_channel)
                )
            metrics.append(create_motion_noise_metric(fiber, method, noise_by_channel))
            metrics.append(create_curation_metric(fiber, method, curation_by_channel))
        evaluations.append(create_evaluation(method, metrics))

    # Create QC object and save
    qc = QualityControl(evaluations=evaluations)
    qc.write_standard_file(output_directory=output_dir / "dff-qc")
    return qc


def _b_percentile_type(s: str) -> float | str:
    """argparse type for --b_percentile: a fraction in (0, 1], or "mode"
    -- tc_dFF's own long-standing (0, 1] fraction convention."""
    if s.lower() == "mode":
        return "mode"
    try:
        val = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'--b_percentile must be a fraction in (0, 1] or "mode", got {s!r}'
        )
    if not (0 < val <= 1):
        raise argparse.ArgumentTypeError(
            f"--b_percentile must be in (0, 1], got {val}"
        )
    return val


def _crop_start_s_type(s: str) -> float:
    """argparse type for --crop_start_s: finite and not negative."""
    val = float(s)
    if not (np.isfinite(val) and val >= 0):
        raise argparse.ArgumentTypeError(
            f"--crop_start_s must be a finite number >= 0 s, got {val:g}"
        )
    return val


def main():
    start_time = dt.now()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_pattern",
        type=str,
        default=r"/data/fib_raw_nwb/nwb.zarr",
        help="Source pattern to find nwb input files",
    )
    parser.add_argument(
        "-o", "--output-dir", type=str, default="/results/", help="Output directory"
    )
    parser.add_argument(
        "--fiber_path",
        type=str,
        default="/data/fiber_raw_data",
        help="Directory of fiber raw data",
    )
    parser.add_argument(
        "--dff_methods",
        nargs="+",
        default=["poly", "exp", "bright-v2"],
        help=(
            "List of dff methods to run. Available options are:\n"
            "  'poly': Fit with 4th order polynomial using ordinary least squares (OLS)\n"
            "  'exp': Fit with biphasic exponential using OLS\n"
            "  'tri-exp': Fit with triphasic exponential using OLS\n"
            "  'bright': Robust fit with [Bi- or Tri-phasic exponential decay "
            "(bleaching)] x [Increasing saturating exponential (brightening)] using "
            "iteratively reweighted least squares (IRLS)\n"
            "  'bright-v2': Robust fit with a sum-of-exponentials baseline (bleaching, "
            "optionally with a brightening term) selected and fit via "
            "aind_ophys_utils.nonlinear_fit (see utils.preprocess.tc_brightfit_v2); "
            "much faster than 'bright'"
        ),
    )
    parser.add_argument(
        "--b_percentile",
        type=_b_percentile_type,
        default=0.7,
        help=(
            "Percentile (or 'mode') for baseline calculation in tc_dFF -- "
            "'poly'/'exp'/'tri-exp' only, no effect on 'bright'/'bright-v2'. "
            "A fraction in (0, 1]: the plain median of the lowest "
            "`b_percentile` fraction of the whole ratio distribution is "
            "subtracted (e.g. 0.7 == median of the lowest 70%%, 1.0 == plain "
            "median of everything). 'mode': the half-sample mode of the "
            "whole ratio distribution instead. Default is 0.7 (median of "
            "the lowest 70%%), matching production."
        ),
    )
    parser.add_argument(
        "--cutoff_freq_motion",
        type=float,
        default=0.05,
        help=(
            "Cutoff frequency of the lowpass Butterworth filter that's only "
            "applied for estimating the regression coefficient, in Hz."
        ),
    )
    parser.add_argument(
        "--cutoff_freq_noise",
        type=float,
        default=3,
        help=(
            "Cutoff frequency of the lowpass Butterworth filter "
            "that's applied to filter out noise, in Hz."
        ),
    )
    parser.add_argument(
        "--crop_start_s",
        type=_crop_start_s_type,
        default=5.0,
        help=(
            "Seconds cropped from the start of each fiber before fitting, to leave out the "
            "start-up transient or an off-level start. Their dF/F is NaN. Meant for seconds "
            "to a few minutes: after a crop of tens of minutes the bright-v2 fit may add a fast "
            "term that overshoots the first seconds after the crop."
        ),
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Do not use multiple processes and threads to parallelize fibers and channels.",
    )
    parser.add_argument("--no_qc", action="store_true", help="Skip QC plots.")
    args = parser.parse_args()
    fiber_path = Path(args.fiber_path)
    output_dir = Path(args.output_dir)
    data_desc_fp = next(fiber_path.rglob("data_description.json"))
    with open(data_desc_fp, "r") as j:
        data_name = json.load(j).get("name")
    # Setup logging
    setup_logging_from_metadata(fiber_path)
    logging.info("Begin processing...", extra={"event_type": "stage_start"})
    # Create the destination directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "nwb").mkdir(parents=True, exist_ok=True)
    nwb_path = output_dir / "nwb" / (data_name + ".nwb")
    # Find all files matching the source pattern
    source_paths = glob.glob(args.source_pattern)
    if not source_paths:
        logging.error(
            "No NWB file found! Did you specify the correct source_pattern?"
        )
        raise FileNotFoundError(
            f"No files matched source_pattern: {args.source_pattern}"
        )

    # Copy each matching file to the destination directory
    for source_path in source_paths:
        destination_path = nwb_path
        shutil.copytree(source_path, destination_path)

        # Fiber data is present if the NWB has fiber signals in acquisition.
        acquisition = zarr.open(str(destination_path), mode="r").get("acquisition")
        has_fiber = acquisition is not None and any(
            entry.startswith(("G_", "R_", "Iso_", "Signal_")) for entry in acquisition.keys()
        )
        if not has_fiber and (
            (fiber_path / "FIP").is_dir() or (fiber_path / "fib").is_dir()
        ):
            logging.warning(
                "Raw fiber directory is present but no fiber data "
                f"was written to NWB file: {destination_path}. "
                "This is likely due to an issue during NWB packaging, e.g. "
                "'FIP data is present, but HARP timestamps are missing'"
            )

        if has_fiber:
            # Print the path to ensure correctness
            logging.info(f"Processing NWB file: {destination_path}")

            # Process the NWB file
            (
                df_fip_pp,
                df_pp_params,
                coeffs,
                intercepts,
                weights,
                methods,
                pregocue_starts,
                pregocue_ends,
                event_label,
            ) = process_nwb_file(destination_path, args)

            write_fit_timing(df_pp_params, output_dir)

            # Generate QC plots if requested
            if not args.no_qc:
                generate_qc_plots(
                    df_fip_pp,
                    coeffs,
                    intercepts,
                    weights,
                    methods,
                    args,
                    output_dir,
                    pregocue_starts,
                    pregocue_ends,
                    event_label,
                )

            process_name = (
                ProcessName.DF_F_ESTIMATION
            )  # append DataProcess to processing.json
            output_parameters = fit_parameters(df_pp_params, coeffs, intercepts)

        else:
            logging.info("NO Fiber but only Behavior data, preprocessing not needed")
            qc_dir = output_dir / "dff-qc"
            qc_dir.mkdir(parents=True, exist_ok=True)
            qc_file_path = qc_dir / "no_fip_to_qc.txt"
            # Create an empty file
            qc_file_path.write_text(
                "FIP data files are missing. This may be a behavior session."
            )
            process_name = None  # update processing.json w/o appending DataProcess
            output_parameters = None

        write_output_metadata(
            metadata=vars(args),
            json_dir=fiber_path,
            process_name=process_name,
            input_fp=source_path,
            output_fp=output_dir,
            start_date_time=start_time,
            output_parameters=output_parameters,
        )

    # Iterate over all .json files in the source directory
    for filename in ["subject.json", "procedures.json", "session.json", "rig.json"]:
        src_file = fiber_path / filename
        if src_file.exists():
            dest_file = output_dir / filename
            shutil.copy2(src_file, dest_file)
            logging.info(f"Copied: {src_file} to {dest_file}")
    logging.info("Capsule stage completed", extra={"event_type": "stage_complete"})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error("Pipeline stage failed", extra={"event_type": "stage_error"})
        logging.exception(e)
        raise
