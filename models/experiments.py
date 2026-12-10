"""
What every model is trained and tested on, in one place, so the dip line, PLS and SVR are compared fairly.

Data (made by Eirikur's make_dnn_datasets.py), one row per usable image of D1, L1, D2, L2: the dip spectrum
(22 bands, 933-997 nm), moisture and Eirikur's held-out-steps split. Two versions of the dip spectrum (INPUTS):
  dry_reference   -log10(R / R_dry) minus the straight line 930-1000 nm; needs a dry image of the sample
  shoulder        1 - R / curve, the curve fitted on the shoulders of the water band (scripts/parse_shoulder_dips.py);
                  no dry image needed. Fewer rows: shots saturated on the shoulders (850-950 nm) are left out.
The old dip (no dry reference) is added from data/images_parsed/spectra.csv, the shoulder dip (one number,
mean over 960-980 nm) from shoulder_dip_split_steps.csv.

Tests (name = what the model is trained on; the saved model files use this name):
  train_D1_L1_D2_L2   trained on D1, L1, D2, L2 (most steps), tested on the left-out steps of all four
                      (Eirikur's split column)
  train_D1_L1         trained on D1, L1 (all steps), tested on D2, L2: second session, lamp and panel moved
  train_L1_D2_L2      trained on three samples (all steps), tested on the fourth, never seen:
  train_D1_D2_L2        the most realistic test, since a dryer always sees a new sample
  train_D1_L1_L2
  train_D1_L1_D2

Settings of a model (PLS components, SVR gamma, C, epsilon) are chosen by cross-validation on the training
rows only (FOLDS). The dry step (step 0) is never scored: with a dry reference it sits at ~0 by construction.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from models.dip_line.model import WET_THRESHOLD_PCT, dip_depth

REPO_FOLDER = Path(__file__).resolve().parent.parent
INPUTS = {
    "dry_reference": REPO_FOLDER / "data" / "dnn_dataset" / "dip_spectrum_split_steps.csv",
    "shoulder": REPO_FOLDER / "data" / "dnn_dataset" / "shoulder_spectrum_split_steps.csv",
}
SHOULDER_DIP_FILE = REPO_FOLDER / "data" / "dnn_dataset" / "shoulder_dip_split_steps.csv"
SPECTRA_FILE = REPO_FOLDER / "data" / "images_parsed" / "spectra.csv"
SAMPLES = ["D1", "L1", "D2", "L2"]
DRY_STEP = 0

# How the training rows are split into cross-validation folds:
#   "by_step":   5 folds, all shots of a step stay together, every fold has steps from every sample
#   "by_sample": one sample per fold: fit on the others, check on that one (as the neural net: 4 folds by series)
# by_step for PLS and SVR: with three training samples, by_sample leaves a whole sample (often its session partner)
# out of every fold, so the cross-validation mostly measures the session offset and picks too simple a model.
FOLDS = "by_step"
N_FOLDS_BY_STEP = 5
WITHIN_BEST = 0.10    # choose the simplest setting whose cross-validation RMSE is within 10 % of the best


def load_data(input="dry_reference"):
    """One row per image: series, step, moisture, split, the dip spectrum of this input (band columns),
    the old dip and the shoulder dip. Returns the table and the names of the band columns."""
    data = pd.read_csv(INPUTS[input], dtype={"image": str})
    band_columns = [column for column in data.columns if column.startswith("dip_")]

    spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
    reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
    data["old_dip"] = dip_depth(reflectance.loc[data["image"]].values, reflectance.columns.values)

    shoulder_dip = pd.read_csv(SHOULDER_DIP_FILE, dtype={"image": str}).set_index("image")["shoulder_dip"]
    data["shoulder_dip"] = data["image"].map(shoulder_dip)      # missing where the shoulders are saturated
    return data, band_columns


def model_name(method, input, test_name):
    """File name without .json: pls_train_D1_L1 (dry reference) or pls_shoulder_train_D1_L1."""
    return f"{method}_{test_name}" if input == "dry_reference" else f"{method}_{input}_{test_name}"


def band_wavelengths(band_columns):
    return np.array([float(column[len("dip_"):]) for column in band_columns])


def tests(data):
    """{test name: (train rows, test rows)} as True/False arrays over the rows of data."""
    series = data["series"].values
    held_out = (data["split"] == "test").values
    result = {
        "train_D1_L1_D2_L2": (~held_out, held_out),
        "train_D1_L1": (np.isin(series, ["D1", "L1"]), np.isin(series, ["D2", "L2"])),
    }
    for left_out in SAMPLES:
        trained_on = [sample for sample in SAMPLES if sample != left_out]
        result["train_" + "_".join(trained_on)] = (series != left_out, series == left_out)
    return result


def trained_on(test_name):
    """'train_D1_L1' -> 'D1, L1'"""
    return ", ".join(test_name[len("train_"):].split("_"))


def scored(data):
    """True for rows that may be scored (everything except the dry step)."""
    return (data["step"] != DRY_STEP).values


def folds(data):
    """Cross-validation folds over the rows of data: list of (fit rows, check rows) index arrays."""
    if FOLDS == "by_step":
        groups = data["series"] + "_" + data["step"].astype(str)
        splitter = GroupKFold(n_splits=N_FOLDS_BY_STEP)
    elif FOLDS == "by_sample":
        groups = data["series"]
        splitter = LeaveOneGroupOut()
    else:
        raise ValueError(f"unknown FOLDS {FOLDS!r}")
    return list(splitter.split(data, groups=groups))


def cross_validation_rmse(fit_and_estimate, X, y, data):
    """RMSE over all left-out predictions of the folds (dry step not scored).
    fit_and_estimate(X_fit, y_fit, X_check) -> estimates for X_check."""
    estimated = np.full(len(y), np.nan)
    for fit_rows, check_rows in folds(data):
        estimated[check_rows] = fit_and_estimate(X[fit_rows], y[fit_rows], X[check_rows])
    keep = scored(data)
    return float(np.sqrt(np.mean((estimated[keep] - y[keep]) ** 2)))


def score_line(name, true, estimated):
    """One printed line: how well the estimates match."""
    error = estimated - true
    right = (estimated > WET_THRESHOLD_PCT) == (true > WET_THRESHOLD_PCT)
    print(f"  {name:<20} {len(true):>3} images   average error {np.abs(error).mean():5.1f}   "
          f"RMSE {np.sqrt(np.mean(error ** 2)):5.1f}   bias {error.mean():+5.1f}   wet/dry right {100 * right.mean():3.0f} %")


def print_test_scores(data, test_rows, estimated):
    """Scores on the test rows: all together, then per tested sample."""
    keep = test_rows & scored(data)
    y = data["moisture_wb_pct"].values
    score_line("test, all", y[keep], estimated[keep])
    for sample in sorted(data.loc[keep, "series"].unique()):
        in_sample = keep & (data["series"] == sample).values
        score_line(f"test, {sample}", y[in_sample], estimated[in_sample])
