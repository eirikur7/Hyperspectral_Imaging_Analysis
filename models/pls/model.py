"""
Model "pls": moisture from the dry-referenced dip spectrum, with PLS (number of components chosen in train.py).
    x         = dip spectrum: -log10(R / R_dry) minus the straight line between 930 and 1000 nm,
                at the 22 bands between them (933-997 nm; the two end bands are always 0)
    moisture  = y_mean + (x - x_mean) . weights          (x_mean, y_mean and weights come from train.py)
    wet       = moisture > WET_THRESHOLD_PCT

Training reads the dip spectrum from data/dnn_dataset (made by scripts/parse_dry_reference_dips.ipynb
and data/dnn_dataset/make_dnn_datasets.py), the same files the neural net uses. dip_spectrum() below
repeats that calculation for new spectra, e.g. the lines in main.py; keep the two the same.

The dry reference R_dry is not part of the model: it belongs to the sample and the setup (in a dryer,
a reading of the dried product). So predict() needs it as an extra input.

Second input, "shoulder" (no dry reference): x = 1 - R / curve at the same 22 bands, the curve a 3rd-order fit
to the shoulders of the water band (scripts/parse_shoulder_dips.py; shoulder_spectrum() below repeats it).
A model's json says which input it was trained on ("input"); predict() picks the matching calculation.
"""
import json

import numpy as np

from models.dip_line.model import WET_THRESHOLD_PCT     # one wet/dry limit for all models

COMPONENT_CHOICES = [1, 2, 3, 4, 5]     # train.py picks one by cross-validation (models/experiments.py)
LINE_LEFT_NM = 930      # straight line between these two bands (same as parse_dry_reference_dips.ipynb)
LINE_RIGHT_NM = 1000

# Shoulder input: the same settings as scripts/parse_shoulder_dips.py
SHOULDERS_NM = [(850, 950), (995, 1000)]
SHOULDER_CURVE_ORDER = 3
SHOULDER_DIP_RANGE_NM = (960, 980)      # the one-number shoulder dip: mean of 1 - R / curve over this range


def nearest_band(wavelengths, nm):
    """Index of the band closest to nm."""
    return int(np.argmin(np.abs(np.asarray(wavelengths) - nm)))


def dip_spectrum(reflectance, dry_reflectance, wavelengths):
    """-log10(R / R_dry) minus the straight line between LINE_LEFT_NM and LINE_RIGHT_NM, for one spectrum
    (bands,) or many (n, bands). Returns the values and wavelengths of the bands between the two line bands."""
    wavelengths = np.asarray(wavelengths, dtype=float)
    absorbance = -np.log10(np.asarray(reflectance) / np.asarray(dry_reflectance))
    left, right = nearest_band(wavelengths, LINE_LEFT_NM), nearest_band(wavelengths, LINE_RIGHT_NM)
    fraction = (wavelengths - wavelengths[left]) / (wavelengths[right] - wavelengths[left])
    line = absorbance[..., [left]] + fraction * (absorbance[..., [right]] - absorbance[..., [left]])
    inside = slice(left + 1, right)        # leave out the two line bands: always 0
    return (absorbance - line)[..., inside], wavelengths[inside]


def shoulder_curve(reflectance, wavelengths):
    """The shoulder curve (3rd order, fitted on SHOULDERS_NM) of many spectra (n, bands), at every band.
    All spectra are fitted together in one least-squares solve (fast, e.g. every pixel of an image); spectra
    with a NaN on the shoulders (saturated) are fitted one by one on their finite bands."""
    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)
    on_shoulders = np.zeros(len(wavelengths), bool)
    for low, high in SHOULDERS_NM:
        on_shoulders |= (wavelengths >= low) & (wavelengths <= high)
    x = (wavelengths - 950) / 50       # centred and scaled: the same curve, but a better-conditioned fit
    powers = np.vander(x, SHOULDER_CURVE_ORDER + 1)        # (bands, order + 1)

    curves = np.full_like(reflectance, np.nan)
    complete = np.isfinite(reflectance[:, on_shoulders]).all(axis=1)
    if complete.any():
        coefficients = np.linalg.lstsq(powers[on_shoulders], reflectance[complete][:, on_shoulders].T, rcond=None)[0]
        curves[complete] = (powers @ coefficients).T
    for row in np.flatnonzero(~complete):
        use = on_shoulders & np.isfinite(reflectance[row])
        if use.sum() > SHOULDER_CURVE_ORDER:
            curves[row] = np.polyval(np.polyfit(x[use], reflectance[row, use], SHOULDER_CURVE_ORDER), x)
    return curves


def shoulder_dip(reflectance, wavelengths):
    """One number per spectrum: the mean of 1 - R / shoulder curve over SHOULDER_DIP_RANGE_NM
    (as scripts/parse_shoulder_dips.py). reflectance: (n, bands)."""
    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)
    in_dip = (wavelengths >= SHOULDER_DIP_RANGE_NM[0]) & (wavelengths <= SHOULDER_DIP_RANGE_NM[1])
    curves = shoulder_curve(reflectance[:, :], wavelengths)
    return (1 - reflectance[:, in_dip] / curves[:, in_dip]).mean(axis=1)


def shoulder_spectrum(reflectance, wavelengths):
    """1 - R / curve for one spectrum (bands,) or many (n, bands), the curve fitted on SHOULDERS_NM.
    Returns the values and wavelengths of the same 22 bands as dip_spectrum(). NaN bands (all pixels
    saturated) are left out of the fit."""
    wavelengths = np.asarray(wavelengths, dtype=float)
    one_spectrum = np.ndim(reflectance) == 1
    reflectance = np.atleast_2d(np.asarray(reflectance, dtype=float))
    relative = 1 - reflectance / shoulder_curve(reflectance, wavelengths)
    left, right = nearest_band(wavelengths, LINE_LEFT_NM), nearest_band(wavelengths, LINE_RIGHT_NM)
    inside = slice(left + 1, right)
    values = relative[:, inside]
    return (values[0] if one_spectrum else values), wavelengths[inside]


def model_input(model, reflectance, wavelengths, dry_reflectance=None):
    """The input x of a trained model ("input" in its json: dry_reference or shoulder) for new spectra."""
    if model.get("input", "dry_reference") == "shoulder":
        x, x_wavelengths = shoulder_spectrum(reflectance, wavelengths)
    else:
        if dry_reflectance is None:
            raise ValueError("this model needs the dry reference spectrum of the sample")
        x, x_wavelengths = dip_spectrum(reflectance, dry_reflectance, wavelengths)
    if not np.allclose(x_wavelengths, model["wavelengths_nm"], atol=0.5):
        raise ValueError("the spectrum does not have the bands this model was trained on")
    return x


def fit(X, y, components):
    """PLS1 regression (NIPALS). X and y are mean-centred, not scaled (all bands are in the same unit).
    Returns x_mean, y_mean and one weight per band."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    E, f = X - x_mean, y - y_mean
    W, P, Q = [], [], []
    for _ in range(components):
        w = E.T @ f                     # the spectral shape that goes most with the (remaining) moisture
        w /= np.linalg.norm(w)
        t = E @ w                       # score: how much of that shape each shot has
        p = E.T @ t / (t @ t)
        q = f @ t / (t @ t)
        E = E - np.outer(t, p)          # remove what this component explains, then look for the next one
        f = f - q * t
        W.append(w), P.append(p), Q.append(q)
    W, P, Q = np.array(W).T, np.array(P).T, np.array(Q)
    weights = W @ np.linalg.solve(P.T @ W, Q)    # all components folded into one weight per band
    return x_mean, y_mean, weights


def load(model_file):
    """Read a trained model (a json file made by train.py)."""
    with open(model_file) as file:
        return json.load(file)


def predict(model, reflectance, wavelengths, dry_reflectance=None):
    """Spectrum in -> (moisture in %, wet True/False) out.
    reflectance: one spectrum (bands,) or many (n, bands), over all camera bands (at least 850-1000 nm).
    dry_reflectance: the dry reference spectrum of the same sample and setup, same bands
    (only for models trained on the dry_reference input)."""
    x = model_input(model, reflectance, wavelengths, dry_reflectance)
    moisture = model["y_mean"] + (x - np.array(model["x_mean"])) @ np.array(model["weights"])
    return moisture, moisture > WET_THRESHOLD_PCT
