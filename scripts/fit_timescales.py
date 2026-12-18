"""Fits a simple exponential spin up to a given dataset."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from gains.analysis.analyse_spin_up import (
    LabeledCoordinate,
    fit_spin_up,
    get_angular_coords,
    get_angular_speed_vs_time,
)
from gains.analysis.spin_up_models import spin_up_exp
from gains.params.single_spin_up_rotating import parameters as default_params
from gains.utils.misc import extract_numerical_suffix
from gains.utils.parsers import SimulationCLI

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = SimulationCLI(
        profiling_option=True,
        place_all_outputs_under="outputs",
        sim_name="two_fluid_spin_up",
    )

    parser.add_argument("--fig_dir")
    parser.add_argument(
        "--frequency-cutoff",
        type=float,
        default=0.0005,
        help="Minimum frequency to include in Fourier analysis of the residuals",
    )
    args = vars(parser.parse_args())

    PARAMS = parser.parse_args_and_get_params(logger, default_params=default_params)
    PARAMS["fig_dir"] = args["fig_dir"]
    PARAMS["frequency_min"] = args["frequency_cutoff"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )

    r_check, theta_check = get_angular_coords(
        PARAMS["output_dir"] / "AZ_avg_equator_s1.h5", "u_n_phi"
    )

    r_label = LabeledCoordinate(r_check, "r")
    path_list = sorted(
        (p for p in Path(PARAMS["output_dir"]).iterdir() if p.suffix == ".h5"),
        key=extract_numerical_suffix,
    )
    rs = [0.3, 0.5, 0.9]
    cols = ["#e69f00", "#0072b2", "#cc79a7"]
    omega_r, times = get_angular_speed_vs_time(
        r_label, 0.3, "u_n_phi", PARAMS["nwrites"], path_list, PARAMS["Ntheta"]
    )

    popt, pcov = fit_spin_up(
        spin_up_exp, {"delta_omega": PARAMS["Delta_Omega"]}, ["tau_sf"], times, omega_r
    )

    perr = np.sqrt(np.diag(pcov))
    pcorr = pcov / np.outer(perr, perr)

    logger.info("tau_su = %.3f \u00b1 %.3f", popt[0], np.sqrt(pcov[0, 0]))

    fig, axs = plt.subplots(2, 1, height_ratios=[3, 1], sharex=True, figsize=(8, 8))
    ax1 = axs[0]
    ax2 = axs[1]

    ax1.plot(times, omega_r, label="Data", color="#3594cc")
    ax1.plot(
        times,
        spin_up_exp(times, popt[0], PARAMS["Delta_Omega"]),
        label="Fitted",
        color="#ea7f1b",
        linestyle="dashed",
    )
    ax1.legend()
    ax1.set_ylabel(r"$\Delta \Omega$")

    residuals = omega_r - spin_up_exp(times, popt[0], PARAMS["Delta_Omega"])

    ax2.scatter(times, residuals * 10**5, s=0.5, color="#666666")
    ax2.axhline(linestyle="dashed", color="#D3D3D3", linewidth=0.8)
    ax2.set_xlabel(r"Time ($\Omega_0^{-1}$)")
    ax2.set_ylabel(r"Residuals ($10^{-5} \ \Omega_0$)")
    plt.subplots_adjust(hspace=0.05)
    fig.savefig(Path(PARAMS["fig_dir"]) / "exponential_fit.pdf", bbox_inches="tight")

    plt.close(fig)
    # FFT processing for oscillatory behaiviour

    fft_mags = np.abs(np.fft.rfft(residuals))
    frequencies = np.fft.rfftfreq(len(residuals), d=1.0)

    fig, ax = plt.subplots()

    peaks, properties = find_peaks(fft_mags, prominence=0.0001)

    ax.plot(frequencies, fft_mags, color="#24476b", linewidth=1.3, zorder=2)

    for i, peak in enumerate(peaks):
        if frequencies[peak] > PARAMS["frequency_min"]:
            logger.info(f"Peak at f={frequencies[peak]:.4f}")
            if i == 0:
                ax.scatter(
                    frequencies[peak],
                    fft_mags[peak],
                    label="identified peaks",
                    zorder=3,
                    s=38,
                    color="#d9534f",
                )
            else:
                ax.scatter(
                    frequencies[peak], fft_mags[peak], zorder=3, s=38, color="#d9534f"
                )

    ax.set_xlabel(r"Frequency ($\Omega_0$)", fontsize=14)
    ax.set_ylabel("Amplitude (a.u)")

    fig.savefig(Path(PARAMS["fig_dir"]) / "residual_fft.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots()

    for i, r in enumerate(rs):
        omega_r, times = get_angular_speed_vs_time(
            r_label, r, "u_n_phi", PARAMS["nwrites"], path_list, PARAMS["Ntheta"]
        )
        popt, pcov = fit_spin_up(
            spin_up_exp,
            {"delta_omega": PARAMS["Delta_Omega"]},
            ["tau_sf"],
            times,
            omega_r,
        )
        residuals = omega_r - spin_up_exp(times, popt[0], PARAMS["Delta_Omega"])
        ax.plot(times, residuals, label="r=" + str(r), color=cols[i])
        fft_mags = np.abs(np.fft.rfft(residuals))
        frequencies = np.fft.rfftfreq(len(residuals), d=1.0)
        peaks, properties = find_peaks(fft_mags, prominence=0.0001)

    ax.legend()
    ax.set_xlabel(r"Time ($\Omega_0^{-1}$)")
    ax.set_ylabel(r"Residuals ($\Omega_0$)")
    fig.savefig(Path(PARAMS["fig_dir"]) / "Residual_compare.pdf", bbox_inches="tight")
