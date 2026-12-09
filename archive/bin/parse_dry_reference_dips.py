"""
Water dip of every image, measured against the dry spectrum of its own series (step 0 = dry, the baseline).
Two methods, each saves its own csv in data/images_parsed. Choose at the bottom of the file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" can be imported
from helpers import capture_log, hsi_loading

PARSED_FOLDER = hsi_loading.REPO_FOLDER / "data" / "images_parsed"
SPECTRA_FILE = PARSED_FOLDER / "spectra.csv"
RATIO_FIT_FILE = PARSED_FOLDER / "dry_reference_dip_ratio_fit.csv"
ABSORBANCE_SPECTRUM_FILE = PARSED_FOLDER / "dry_reference_dip_absorbance_spectrum.csv"

DRY_STEP = 0

# Method 1 (ratio fit)
LEFT_SHOULDER_NM = (920, 940)       # outside the water dip: a straight line is fitted here
RIGHT_SHOULDER_NM = (995, 1005)
DIP_SEARCH_NM = (950, 990)          # the lowest point is searched here
DIP_HALF_WIDTH_NM = 10              # dip = mean within +- this of the lowest point

# Method 2 (absorbance spectrum)
LINE_LEFT_NM = 930                  # straight line between these two bands
LINE_RIGHT_NM = 1000


# Data: reflectance per image (rows) and band (columns), 915-1005 nm
spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
spectra = spectra[(spectra["wavelength_nm"] >= 915) & (spectra["wavelength_nm"] <= 1005)]
reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
saturated = spectra.pivot(index="image", columns="wavelength_nm", values="saturated").any(axis=1)
wavelengths = reflectance.columns.values

# Only images that belong to a series
log = capture_log.load_capture_log()
log = log[log["series"].notna() & log["image"].isin(reflectance.index)]
reflectance = reflectance.loc[log["image"]]
saturated = saturated.loc[log["image"]]

# Dry spectrum of every image = mean of the step 0 shots of its series (usable and not saturated)
dry = reflectance.copy()
for series, series_log in log.groupby("series"):
    is_dry = (series_log["step"] == DRY_STEP) & series_log["usable"] & ~saturated[series_log["image"]].values
    dry_images = series_log["image"][is_dry]
    dry.loc[series_log["image"]] = reflectance.loc[dry_images].mean().values
    print(f"{series}: dry = mean of {', '.join(dry_images)}")


def dip_ratio_fit():
    """
    1. ratio = R / R_dry                      (1 = same as dry)
    2. Fit a straight line to the ratio on the shoulders and divide by it (removes darkening and tilt)
    3. dip = 1 - mean around the lowest point between 950 and 990 nm
    """
    on_shoulders = (((wavelengths >= LEFT_SHOULDER_NM[0]) & (wavelengths <= LEFT_SHOULDER_NM[1]))
                    | ((wavelengths >= RIGHT_SHOULDER_NM[0]) & (wavelengths <= RIGHT_SHOULDER_NM[1])))
    in_search = (wavelengths >= DIP_SEARCH_NM[0]) & (wavelengths <= DIP_SEARCH_NM[1])

    rows = []
    for image in reflectance.index:
        # 1. Ratio to dry
        ratio = reflectance.loc[image].values / dry.loc[image].values

        # 2. Straight line on the shoulders, divide it out
        slope, intercept = np.polyfit(wavelengths[on_shoulders], ratio[on_shoulders], 1)
        line = intercept + slope * wavelengths
        relative = ratio / line

        # 3. Lowest point, and the mean around it
        lowest_nm = wavelengths[in_search][np.argmin(relative[in_search])]
        near_lowest = np.abs(wavelengths - lowest_nm) <= DIP_HALF_WIDTH_NM
        dip = 1 - relative[near_lowest].mean()

        rows.append({"image": image, "dip": dip, "dip_position_nm": lowest_nm, "saturated": saturated[image]})

    pd.DataFrame(rows).to_csv(RATIO_FIT_FILE, index=False)
    print(f"saved {RATIO_FIT_FILE}")


def dip_absorbance_spectrum():
    """
    1. A = -log10(R / R_dry)                  (0 = same as dry, > 0 = absorbs more = more water)
    2. Subtract the straight line between A(930) and A(1000) (removes darkening)
    3. Keep every band from 930 to 1000 nm: the whole shape of the water dip (24 numbers per image)
    """
    # 1. Absorbance compared with dry
    absorbance = -np.log10(reflectance / dry)

    # 2. Straight line between the two shoulder bands, subtract it
    left_nm = wavelengths[np.argmin(np.abs(wavelengths - LINE_LEFT_NM))]
    right_nm = wavelengths[np.argmin(np.abs(wavelengths - LINE_RIGHT_NM))]
    left = absorbance[left_nm].values[:, None]
    right = absorbance[right_nm].values[:, None]
    line = left + (wavelengths - left_nm) / (right_nm - left_nm) * (right - left)
    dip = absorbance - line

    # 3. Keep 930-1000 nm (the two end bands are 0, because the line goes through them)
    dip = dip.loc[:, left_nm:right_nm]
    dip.columns = [f"dip_{nm:.2f}" for nm in dip.columns]
    dip["saturated"] = saturated

    dip.to_csv(ABSORBANCE_SPECTRUM_FILE)
    print(f"saved {ABSORBANCE_SPECTRUM_FILE}")


dip_ratio_fit()
dip_absorbance_spectrum()
