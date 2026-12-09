"""
The dip spectrum (as in dip_spectrum_split_steps.csv) for every spectrum in spectra_all.csv, including B1, the banana
and the glass areas: saves data/images_parsed/dip_spectrum_split_steps_all.csv. Run parse_spectra_all.py first.
Dip spectrum = -log10(R / R_dry) minus the straight line between 930 and 1000 nm (parse_dry_reference_dips.ipynb).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" and "models" can be imported
from helpers import capture_log, hsi_loading
from models.pls.model import dip_spectrum, nearest_band, LINE_LEFT_NM, LINE_RIGHT_NM

SPECTRA_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "spectra_all.csv"
SPLIT_FILE = hsi_loading.REPO_FOLDER / "data" / "dnn_dataset" / "dip_spectrum_split_steps.csv"   # split copied from here
OUTPUT_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "dip_spectrum_split_steps_all.csv"
DRY_STEP = 0

# Images that are not in a series of their own: whose dry reference they use
DRY_REFERENCE_OF = {"086": "L1"}   # banana: no dry banana, so "compared with dry fish meal" (L1, as in banana_and_glass)

# Rows that are not in SPLIT_FILE (B1, banana, glass, not usable) get this split
OTHER_SPLIT = "test"


# Data: one row per spectrum, one column per band; the capture log
spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str, "source_image": str})
reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
saturated_table = spectra.pivot(index="image", columns="wavelength_nm", values="saturated").astype(bool)
wavelengths = reflectance.columns.values
source_image = spectra.drop_duplicates("image").set_index("image")["source_image"]
log = capture_log.load_capture_log().set_index("image")

# Saturated = a saturated band inside the dip spectrum (930-1000 nm), as in parse_dry_reference_dips.ipynb
first, last = nearest_band(wavelengths, LINE_LEFT_NM), nearest_band(wavelengths, LINE_RIGHT_NM)
saturated = saturated_table.iloc[:, first:last + 1].any(axis=1)

# Info per spectrum from the log of its source image
table = pd.DataFrame(index=reflectance.index)
table["source_image"] = source_image
table["series"] = table["source_image"].map(log["series"])
table["step"] = table["source_image"].map(log["step"]).astype("Int64")
table["usable"] = table["source_image"].map(log["usable"])
table["saturated"] = saturated
table["moisture_wb_pct"] = table["source_image"].map(log["moisture_wb_pct"])
table["dry_reference"] = table["source_image"].map(DRY_REFERENCE_OF).fillna(table["series"])

# Dry spectrum per series = mean of its usable, unsaturated step 0 shots (circles only)
dry_spectra = {}
for series in table["dry_reference"].unique():
    is_dry = ((table["series"] == series) & (table["step"] == DRY_STEP) & table["usable"].astype(bool)
              & ~table["saturated"] & (table.index == table["source_image"]))
    dry_images = table.index[is_dry]
    dry_spectra[series] = reflectance.loc[dry_images].mean().values
    print(f"{series}: dry = mean of {', '.join(dry_images)}")

# Dip spectrum of every row, against its own dry reference
dry = np.array([dry_spectra[series] for series in table["dry_reference"]])
dip_values, dip_nm = dip_spectrum(reflectance.values, dry, wavelengths)
dip_table = pd.DataFrame(dip_values, index=table.index, columns=[f"dip_{nm:.2f}" for nm in dip_nm])

# Split: the same as the training file; everything else OTHER_SPLIT
split_of = pd.read_csv(SPLIT_FILE, dtype={"image": str}).set_index("image")["split"]
table["split"] = table.index.map(split_of).fillna(OTHER_SPLIT)

# Save (column order like the training file, extra info columns after image)
output = pd.concat([table.drop(columns=["moisture_wb_pct", "split"]), dip_table, table[["moisture_wb_pct", "split"]]], axis=1)
output.index.name = "image"
output.to_csv(OUTPUT_FILE)
print(f"saved {len(output)} rows to {OUTPUT_FILE}")
print(output["split"].value_counts().to_string())
