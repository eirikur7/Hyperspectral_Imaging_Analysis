"""
Fit a line on two shoulder ranges of the spectrum (default 850-920 and 990-1000 nm, 2nd order), fill it in under the
water band at 970 nm, and plot the actual spectrum against the generated line. Left/right arrow = previous/next image.
Spectra from data/images_parsed/spectra_all.csv; saturated bands are marked red (don't trust them).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from helpers import capture_log

IMAGES = ["100", "135", "141", "183", "188", "270", "186", "272"]   # anything in spectra_all.csv, e.g. "086_banana_flesh"
SHOULDERS_NM = [(900, 940), (995, 1000)]     # the line is fitted on these ranges
LINE_ORDER = 3                               # 1 = straight line, 2 = curve (2nd order)
DIP_RANGE_NM = (960, 980)                    # the dip = mean of 1 - R / line over this range
PLOT_RANGE_NM = (840, 1000)

spectra = pd.read_csv(REPO / "data/images_parsed/spectra_all.csv", dtype={"image": str, "source_image": str})
log = capture_log.load_capture_log().set_index("image")
position = 0
fig, (ax_spectrum, ax_ratio) = plt.subplots(1, 2, figsize=(14, 5.5))


def show():
    image = IMAGES[position]
    rows = spectra[spectra["image"] == image]
    wavelengths = rows["wavelength_nm"].to_numpy(dtype=float)
    reflectance = rows["reflectance_mean"].to_numpy(dtype=float)
    saturated = rows["saturated"].to_numpy(dtype=bool)

    # 1. Fit the line on the shoulder bands (saturated bands left out)
    on_shoulders = np.zeros(len(wavelengths), bool)
    for low, high in SHOULDERS_NM:
        on_shoulders |= (wavelengths >= low) & (wavelengths <= high)
    used = on_shoulders & ~saturated
    coefficients = np.polyfit(wavelengths[used], reflectance[used], LINE_ORDER)
    line = np.polyval(coefficients, wavelengths)

    # 2. The dip: how far the spectrum is below the line around 970 nm
    relative = 1 - reflectance / line
    in_dip = (wavelengths >= DIP_RANGE_NM[0]) & (wavelengths <= DIP_RANGE_NM[1])
    dip = relative[in_dip].mean()

    # 3. Plot
    shown = (wavelengths >= PLOT_RANGE_NM[0]) & (wavelengths <= PLOT_RANGE_NM[1])
    ax_spectrum.clear()
    ax_spectrum.plot(wavelengths[shown], reflectance[shown], color="black", label="actual spectrum")
    ax_spectrum.plot(wavelengths[shown], line[shown], "--", color="tab:blue", label="generated line")
    ax_spectrum.plot(wavelengths[used], reflectance[used], "o", color="tab:blue", markersize=3, label="bands the line is fitted on")
    bad = shown & saturated
    if bad.any():
        ax_spectrum.plot(wavelengths[bad], reflectance[bad], "x", color="red", label="saturated (not used)")
    ax_spectrum.fill_between(wavelengths[in_dip], reflectance[in_dip], line[in_dip], color="tab:orange", alpha=0.3, label="dip")
    ax_spectrum.set_xlabel("wavelength (nm)")
    ax_spectrum.set_ylabel("reflectance")
    ax_spectrum.legend(fontsize=8)
    ax_spectrum.grid(alpha=0.3)

    ax_ratio.clear()
    ax_ratio.plot(wavelengths[shown], relative[shown], color="black")
    ax_ratio.axhline(0, color="tab:blue", linestyle="--")
    ax_ratio.axvspan(*DIP_RANGE_NM, color="tab:orange", alpha=0.2)
    ax_ratio.set_title(f"1 - R / line   (dip = {dip:.4f})")
    ax_ratio.set_xlabel("wavelength (nm)")
    ax_ratio.grid(alpha=0.3)

    source = rows["source_image"].iloc[0]
    info = ""
    if source in log.index and isinstance(log.loc[source, "series"], str):
        row = log.loc[source]
        info = f"{row['series']} step {row['step']}, {row['moisture_wb_pct']:.1f} % moisture, {row['tint_ms']} ms"
    fig.suptitle(f"{image}   {info}   ({position + 1}/{len(IMAGES)}, arrows = next/previous)")
    fig.canvas.draw_idle()


def on_key(event):
    global position
    if event.key == "right":
        position = min(position + 1, len(IMAGES) - 1)
    elif event.key == "left":
        position = max(position - 1, 0)
    else:
        return
    show()


for key in ("keymap.back", "keymap.forward"):
    plt.rcParams[key] = []
fig.canvas.mpl_connect("key_press_event", on_key)
show()
plt.tight_layout()
plt.show()
