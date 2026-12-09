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
"""
import json

import numpy as np

from models.dip_line.model import WET_THRESHOLD_PCT     # one wet/dry limit for all models

COMPONENT_CHOICES = [1, 2, 3, 4, 5]     # train.py picks the one with the lowest error on the validation steps
LINE_LEFT_NM = 930      # straight line between these two bands (same as parse_dry_reference_dips.ipynb)
LINE_RIGHT_NM = 1000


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


def predict(model, reflectance, wavelengths, dry_reflectance):
    """Spectrum in -> (moisture in %, wet True/False) out.
    reflectance: one spectrum (bands,) or many (n, bands), over all camera bands (at least 930-1000 nm).
    dry_reflectance: the dry reference spectrum of the same sample and setup, same bands."""
    x, x_wavelengths = dip_spectrum(reflectance, dry_reflectance, wavelengths)
    if not np.allclose(x_wavelengths, model["wavelengths_nm"], atol=0.5):
        raise ValueError("the spectrum does not have the bands this model was trained on")
    moisture = model["y_mean"] + (x - np.array(model["x_mean"])) @ np.array(model["weights"])
    return moisture, moisture > WET_THRESHOLD_PCT
