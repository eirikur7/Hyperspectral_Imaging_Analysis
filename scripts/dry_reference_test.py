"""
Does a per-sample dry reference remove the offset between the samples (D1 dark, L1 light)?

The idea: before the sample gets wet, take its dry (step 0) spectrum. Later shots are compared
with that dry spectrum, so what's left is the change caused by water, not the sample's own colour.

Four models, all on the 923-1004 nm range (no saturated bands there):
  dip            moisture = a + b * dip depth                        (models/dip_line, no reference)
  dip - dry      moisture = a + b * (dip depth - dip depth of the sample's dry mean spectrum)
  PLS raw        PLS on the reflectance spectrum
  PLS log ratio  PLS on dA = -log10(R / R_dry): the absorbance added since dry
  ... detrended  same, but each dA curve minus its straight-line fit (923-1001 nm), so the
                 broadband darkening (offset + tilt, not monotonic in moisture) is removed

Two tests, both leave whole steps out (the shots of one step are near-copies):
  cross-series   fit on one sample, test on the other = the honest "new sample" test
  pooled LOSO    fit on both samples, leave one step out at a time

Step 0 is never scored: with a dry reference its shots sit at ~0 by construction, which would
flatter the result. It is still used to fit the models (as a real dryer would know its dry product).
The 6 % starting moisture is a guess (see other/report.md), so every number here carries it.

Run from the repo folder: python scripts/dry_reference_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" and "models" can be imported
from helpers import capture_log
from models.dip_line import model

SPECTRA_FILE = Path(__file__).resolve().parent.parent / "data" / "images_parsed" / "spectra.csv"
BAND_RANGE_NM = (923, 1005)        # all usable shots are unsaturated here
DRY_STEP = 0
PLS_COMPONENTS = [1, 2, 3]
DETREND_MAX_NM = 1001   # leaves out the 1003 nm edge band
WET_THRESHOLD_PCT = model.WET_THRESHOLD_PCT


# ---------- data ----------

def load_shots():
    """Usable shots (capture log rows) and their circle spectra over BAND_RANGE_NM."""
    log = capture_log.load_capture_log()
    shots = log[log["usable"] & log["series"].isin(["D1", "L1"])].copy()
    shots["step"] = shots["step"].astype(int)
    shots = shots.set_index("image")

    spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
    reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
    reflectance = reflectance.loc[shots.index]
    keep = (reflectance.columns >= BAND_RANGE_NM[0]) & (reflectance.columns <= BAND_RANGE_NM[1])
    return shots, reflectance.loc[:, keep]


def dry_spectra(shots, reflectance):
    """Mean step 0 spectrum of each series, as a (shots, bands) array lined up with the shots."""
    dry_mean = {series: reflectance[(shots["series"] == series) & (shots["step"] == DRY_STEP)].mean()
                for series in shots["series"].unique()}
    return np.array([dry_mean[series].values for series in shots["series"]])


def features(shots, reflectance):
    """One feature matrix per model, rows lined up with the shots."""
    wavelengths = reflectance.columns.values
    R = reflectance.values
    R_dry = dry_spectra(shots, reflectance)
    dip = model.dip_depth(R, wavelengths)
    dip_dry = model.dip_depth(R_dry, wavelengths)
    return {
        "dip": dip[:, None],
        "dip - dry": (dip - dip_dry)[:, None],
        "PLS raw": R,
        "PLS log ratio": -np.log10(R / R_dry),
        "PLS log ratio detrended": detrend(-np.log10(R / R_dry), wavelengths),
    }


def detrend(dA, wavelengths):
    """Remove each spectrum's straight-line fit (offset + tilt = the broadband darkening) over
    923-DETREND_MAX_NM, and drop the bands above it (the last band, 1003 nm, has an edge drop)."""
    keep = wavelengths <= DETREND_MAX_NM
    x = wavelengths[keep] - wavelengths[keep].mean()
    dA = dA[:, keep]
    slope = dA @ x / (x @ x)
    return dA - dA.mean(axis=1, keepdims=True) - np.outer(slope, x)


# ---------- models ----------

def fit_line(X, y):
    slope, intercept = np.polyfit(X[:, 0], y, 1)
    return lambda X_new: intercept + slope * X_new[:, 0]


def fit_pls(X, y, components):
    """PLS1 regression (NIPALS), X and y mean-centred, not scaled (all bands are reflectance)."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    E, f = X - x_mean, y - y_mean
    W, P, Q = [], [], []
    for _ in range(components):
        w = E.T @ f
        w /= np.linalg.norm(w)
        t = E @ w
        p = E.T @ t / (t @ t)
        q = f @ t / (t @ t)
        E = E - np.outer(t, p)
        f = f - q * t
        W.append(w), P.append(p), Q.append(q)
    W, P, Q = np.array(W).T, np.array(P).T, np.array(Q)
    coef = W @ np.linalg.solve(P.T @ W, Q)
    return lambda X_new: y_mean + (X_new - x_mean) @ coef


def fitter(name, components=None):
    if name.startswith("PLS"):
        return lambda X, y: fit_pls(X, y, components)
    return fit_line


# ---------- tests ----------

def score(true, estimated):
    error = estimated - true
    wet_right = (estimated > WET_THRESHOLD_PCT) == (true > WET_THRESHOLD_PCT)
    return {"RMSE": np.sqrt(np.mean(error ** 2)), "bias": error.mean(), "wet/dry right %": 100 * wet_right.mean()}


def cross_series(X, shots, fit, train_series, test_series, score_dry_step=False):
    y = shots["moisture_wb_pct"].values
    train = (shots["series"] == train_series).values
    test = (shots["series"] == test_series).values.copy()
    if not score_dry_step:
        test &= (shots["step"] != DRY_STEP).values
    predict = fit(X[train], y[train])
    return score(y[test], predict(X[test]))


def pooled_loso(X, shots, fit):
    """Leave one (series, step) out at a time, dry steps not scored."""
    y = shots["moisture_wb_pct"].values
    estimated = np.full(len(y), np.nan)
    for series, step in shots[["series", "step"]].drop_duplicates().itertuples(index=False):
        if step == DRY_STEP:
            continue
        held_out = ((shots["series"] == series) & (shots["step"] == step)).values
        predict = fit(X[~held_out], y[~held_out])
        estimated[held_out] = predict(X[held_out])
    scored = ~np.isnan(estimated)
    return score(y[scored], estimated[scored])


def main():
    shots, reflectance = load_shots()
    all_features = features(shots, reflectance)
    print(f"{len(shots)} shots, {reflectance.shape[1]} bands {reflectance.columns[0]:.0f}-{reflectance.columns[-1]:.0f} nm, "
          f"moisture std {shots['moisture_wb_pct'].std():.1f} %. Step {DRY_STEP} not scored unless stated.\n")

    variants = [("dip", None), ("dip - dry", None)]
    variants += [(name, k) for name in ["PLS raw", "PLS log ratio", "PLS log ratio detrended"] for k in PLS_COMPONENTS]

    rows = []
    for name, components in variants:
        X, fit = all_features[name], fitter(name, components)
        label = name if components is None else f"{name} ({components} comp.)"
        for test_name, result in [
            ("D1 -> L1", cross_series(X, shots, fit, "D1", "L1")),
            ("L1 -> D1", cross_series(X, shots, fit, "L1", "D1")),
            ("pooled LOSO", pooled_loso(X, shots, fit)),
        ]:
            rows.append({"model": label, "test": test_name, **result})

    # The 6 Dec quick check scored step 0 too; repeat that to see how much it flattered
    for train_series, test_series in [("D1", "L1"), ("L1", "D1")]:
        result = cross_series(all_features["dip - dry"], shots, fit_line, train_series, test_series, score_dry_step=True)
        rows.append({"model": "dip - dry, step 0 scored", "test": f"{train_series} -> {test_series}", **result})

    table = pd.DataFrame(rows)
    for column in ["RMSE", "bias"]:
        print(f"{column} (% moisture):")
        print(table.pivot(index="model", columns="test", values=column).round(1).to_string(), "\n")
    print(f"wet/dry right (%), threshold {WET_THRESHOLD_PCT} %:")
    print(table.pivot(index="model", columns="test", values="wet/dry right %").round(0).to_string())


if __name__ == "__main__":
    main()
