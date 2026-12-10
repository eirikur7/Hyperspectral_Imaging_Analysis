"""
Shoulder dip for every spectrum in spectra_all.csv (no dry reference needed, so it also works live): a curve is fitted on
the shoulders of the 970 nm water band and 1 - R / curve is the dip. Same settings as archive/testing/test_dip_line/dip_line.py.
Saves data/images_parsed/shoulder_spectrum_split_steps_all.csv, laid out like dip_spectrum_split_steps_all.csv.
Run parse_spectra_all.py first.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" can be imported
from helpers import capture_log, hsi_loading

SPECTRA_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "spectra_all.csv"
OUTPUT_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "shoulder_spectrum_split_steps_all.csv"
SPLIT_FILE = hsi_loading.REPO_FOLDER / "data" / "dnn_dataset" / "dip_spectrum_split_steps.csv"   # split copied from here
OTHER_SPLIT = "test"   # split of rows that are not in SPLIT_FILE or are saturated here (B1, banana, glass, ...)

SHOULDERS_NM = [(850, 950), (995, 1000)]   # the curve is fitted on these ranges (a saturated band = row marked saturated)
CURVE_ORDER = 3                            # 1 = straight line, 2 = 2nd order, 3 = 3rd order
DIP_RANGE_NM = (960, 980)                  # shoulder_dip = mean of 1 - R / curve over this range
SPECTRUM_RANGE_NM = (930, 1000)            # 1 - R / curve is also saved per band over this range


def fit_curve(wavelengths, reflectance, use_band):
    """Fit the curve on the bands marked in use_band; return it for every band."""
    coefficients = np.polyfit(wavelengths[use_band], reflectance[use_band], CURVE_ORDER)
    return np.polyval(coefficients, wavelengths)


# Data: one row per spectrum, one column per band
spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str, "source_image": str})
reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
saturated = spectra.pivot(index="image", columns="wavelength_nm", values="saturated").astype(bool)
wavelengths = reflectance.columns.to_numpy(dtype=float)
log = capture_log.load_capture_log().set_index("image")

# Which bands are used for what
on_shoulders = np.zeros(len(wavelengths), bool)
for low, high in SHOULDERS_NM:
    on_shoulders |= (wavelengths >= low) & (wavelengths <= high)
in_dip = (wavelengths >= DIP_RANGE_NM[0]) & (wavelengths <= DIP_RANGE_NM[1])
in_spectrum = (wavelengths >= SPECTRUM_RANGE_NM[0]) & (wavelengths <= SPECTRUM_RANGE_NM[1])

# The dip of every spectrum
rows = []
for image in reflectance.index:
    values = reflectance.loc[image].to_numpy(dtype=float)
    bad = saturated.loc[image].to_numpy(dtype=bool)
    use_band = on_shoulders & ~bad
    curve = fit_curve(wavelengths, values, use_band)
    relative = 1 - values / curve

    row = {"image": image,
           "saturated": bool((bad & (on_shoulders | in_spectrum)).any()),   # don't use: the curve is wrong (checked)
           "shoulder_dip": relative[in_dip].mean()}
    for nm, value in zip(wavelengths[in_spectrum], relative[in_spectrum]):
        row[f"dip_{nm:.2f}"] = value   # same column names as the old dip spectrum
    rows.append(row)
table = pd.DataFrame(rows).set_index("image")

# Info per spectrum from the log of its source image
source_image = spectra.drop_duplicates("image").set_index("image")["source_image"]
info = pd.DataFrame(index=table.index)
info["source_image"] = source_image
info["series"] = info["source_image"].map(log["series"])
info["step"] = info["source_image"].map(log["step"]).astype("Int64")
info["usable"] = info["source_image"].map(log["usable"])

# Split: the same as the training file for usable, unsaturated rows; everything else OTHER_SPLIT
split_of = pd.read_csv(SPLIT_FILE, dtype={"image": str}).set_index("image")["split"]
split = table.index.map(split_of).fillna(OTHER_SPLIT).to_series(index=table.index)
split[table["saturated"]] = OTHER_SPLIT

output = pd.concat([info, table], axis=1)
output["moisture_wb_pct"] = info["source_image"].map(log["moisture_wb_pct"])
output["split"] = split
output.to_csv(OUTPUT_FILE)
print(f"saved {len(output)} rows to {OUTPUT_FILE}")
print(f"saturated (not used): {output['saturated'].sum()}")
print(output["split"].value_counts().to_string())
