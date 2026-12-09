"""
Plot the absorbance added since dry, dA = -log10(R / R_dry), per moisture step of D1 and L1.
Question: is dA the water band at 970 nm, or mostly a flat rise across all bands (darkening)?

Rows: dA per step | dA minus its value at 925 nm (shape only) | the two parts against moisture.
Per band, only unsaturated shots are used (dry reference too), so bands below ~920 nm are patchy.

Run from the repo folder: python scripts/plot_delta_absorbance.py [output.png]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from helpers import capture_log

SPECTRA_FILE = Path(__file__).resolve().parent.parent / "data" / "images_parsed" / "spectra.csv"
RANGE_NM = (850, 1005)
SHOULDER_NM = 925      # "flat part" = dA here; "band part" = dA(970) - dA(925)
CENTER_NM = 970
SERIES_COLOURS = {"D1": "#1f5fa8", "L1": "#d9822b"}


def load():
    log = capture_log.load_capture_log()
    shots = log[log["usable"] & log["series"].isin(["D1", "L1"])].copy()
    shots["step"] = shots["step"].astype(int)
    spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
    spectra = spectra[spectra["wavelength_nm"].between(*RANGE_NM)].merge(
        shots[["image", "series", "step", "moisture_wb_pct"]], on="image")
    spectra.loc[spectra["saturated"], "reflectance_mean"] = np.nan
    return spectra


def delta_absorbance(spectra):
    """Step-mean dA per (series, step) and band, NaN where no unsaturated shot."""
    step_mean = spectra.groupby(["series", "step", "wavelength_nm"]).agg(
        R=("reflectance_mean", "mean"), moisture=("moisture_wb_pct", "mean")).reset_index()
    dry = step_mean[step_mean["step"] == 0][["series", "wavelength_nm", "R"]].rename(columns={"R": "R_dry"})
    step_mean = step_mean.merge(dry, on=["series", "wavelength_nm"])
    step_mean["dA"] = -np.log10(step_mean["R"] / step_mean["R_dry"])
    return step_mean


def value_at(curve, nm):
    return curve.iloc[(curve["wavelength_nm"] - nm).abs().argmin()]["dA"]


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("delta_absorbance.png")
    data = delta_absorbance(load())
    cmap = plt.get_cmap("Blues")
    norm = plt.Normalize(0, 75)

    fig, axes = plt.subplots(3, 2, figsize=(11, 11), constrained_layout=True)
    parts = []
    for column, series in enumerate(["D1", "L1"]):
        for step, curve in data[data["series"] == series].groupby("step"):
            curve = curve.sort_values("wavelength_nm")
            colour = cmap(0.25 + 0.75 * norm(curve["moisture"].iloc[0]))
            shoulder = value_at(curve, SHOULDER_NM)
            axes[0, column].plot(curve["wavelength_nm"], curve["dA"], color=colour, lw=1.5)
            axes[1, column].plot(curve["wavelength_nm"], curve["dA"] - shoulder, color=colour, lw=1.5)
            parts.append({"series": series, "moisture": curve["moisture"].iloc[0],
                          "flat": shoulder, "band": value_at(curve, CENTER_NM) - shoulder})
        axes[0, column].set_title(f"{series}: dA = -log10(R / R_dry)")
        axes[1, column].set_title(f"{series}: dA minus dA at {SHOULDER_NM} nm (shape only)")
        for row in (0, 1):
            axes[row, column].axvspan(923, 1004, color="0.92", zorder=0)
            axes[row, column].axhline(0, color="0.6", lw=0.8)
            axes[row, column].set_xlabel("wavelength (nm)")
    axes[0, 0].set_ylabel("dA")
    axes[1, 0].set_ylabel("dA - dA(925)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:2, :], label="moisture (%)", shrink=0.6)

    parts = pd.DataFrame(parts)
    for column, (part, title) in enumerate([("flat", f"flat part: dA at {SHOULDER_NM} nm"),
                                            ("band", f"band part: dA({CENTER_NM}) - dA({SHOULDER_NM})")]):
        ax = axes[2, column]
        for series, group in parts.groupby("series"):
            ax.plot(group["moisture"], group[part], "o-", color=SERIES_COLOURS[series], ms=6, lw=1.5, label=series)
        ax.set_title(title)
        ax.set_xlabel("moisture (%)")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.92", lw=0.6)

    fig.savefig(output, dpi=130)
    print(parts.round(4).to_string())
    print(f"saved {output}")


if __name__ == "__main__":
    main()
