"""
Model "svr": moisture from the dry-referenced dip spectrum, with support vector regression (RBF kernel).
    x         = dip spectrum (same as the pls model: models/pls/model.py dip_spectrum), 22 bands 933-997 nm
    z         = (x - band_mean) / band_std                    each band rescaled with the training rows
    moisture  = intercept + sum_i weight_i * exp(-gamma * |z - support_vector_i|^2)
    wet       = moisture > WET_THRESHOLD_PCT

train.py fits it with scikit-learn and saves everything above as json, so predicting needs only numpy.
Like the pls model, predict() needs the dry reference spectrum of the sample as an extra input.
"""
import json

import numpy as np

from models.dip_line.model import WET_THRESHOLD_PCT     # one wet/dry limit for all models
from models.pls.model import dip_spectrum              # one copy of the input calculation


def load(model_file):
    """Read a trained model (a json file made by train.py)."""
    with open(model_file) as file:
        return json.load(file)


def estimate(model, x):
    """Moisture from dip spectra x: (bands,) or (n, bands), the bands in model["wavelengths_nm"]."""
    z = (np.asarray(x) - np.array(model["band_mean"])) / np.array(model["band_std"])
    support_vectors = np.array(model["support_vectors"])
    squared_distance = ((z[..., None, :] - support_vectors) ** 2).sum(axis=-1)    # to every support vector
    return model["intercept"] + np.exp(-model["gamma"] * squared_distance) @ np.array(model["weights"])


def predict(model, reflectance, wavelengths, dry_reflectance):
    """Spectrum in -> (moisture in %, wet True/False) out.
    reflectance: one spectrum (bands,) or many (n, bands), over all camera bands (at least 930-1000 nm).
    dry_reflectance: the dry reference spectrum of the same sample and setup, same bands."""
    x, x_wavelengths = dip_spectrum(reflectance, dry_reflectance, wavelengths)
    if not np.allclose(x_wavelengths, model["wavelengths_nm"], atol=0.5):
        raise ValueError("the spectrum does not have the bands this model was trained on")
    moisture = estimate(model, x)
    return moisture, moisture > WET_THRESHOLD_PCT
