"""
Model "dip_line": moisture from the depth of the 970 nm water dip, with a straight line.
    dip depth = 1 - R(970) / (straight line between R(930) and R(1000), at 970 nm)
    moisture  = intercept + slope * dip depth        (slope and intercept come from train.py)
    wet       = moisture > WET_THRESHOLD_PCT
"""
import json

import numpy as np

WET_THRESHOLD_PCT = 20     # <-- wet/dry limit in % moisture. Change it here (used by train.py and main.py)

# Wavelengths of the dip: two "shoulders" and the center
DIP_LEFT_NM = 930
DIP_CENTER_NM = 970
DIP_RIGHT_NM = 1000


def nearest_band(wavelengths, nm):
    """Index of the band closest to nm."""
    return int(np.argmin(np.abs(np.asarray(wavelengths) - nm)))


def dip_depth(reflectance, wavelengths):
    """Depth of the 970 nm dip for one spectrum (bands,) or many spectra (n, bands).
    0 = no dip, 0.05 = the reflectance at 970 nm is 5 % below the straight line."""
    reflectance = np.asarray(reflectance)
    left = nearest_band(wavelengths, DIP_LEFT_NM)
    center = nearest_band(wavelengths, DIP_CENTER_NM)
    right = nearest_band(wavelengths, DIP_RIGHT_NM)

    # Height of the straight line (left shoulder -> right shoulder) at the center wavelength
    fraction = (wavelengths[center] - wavelengths[left]) / (wavelengths[right] - wavelengths[left])
    line_at_center = reflectance[..., left] + fraction * (reflectance[..., right] - reflectance[..., left])
    return 1 - reflectance[..., center] / line_at_center


def load(model_file):
    """Read a trained model (a json file made by train.py)."""
    with open(model_file) as file:
        return json.load(file)


def predict(model, reflectance, wavelengths):
    """Spectrum in -> (moisture in %, wet True/False) out."""
    moisture = model["intercept"] + model["slope"] * dip_depth(reflectance, wavelengths)
    return moisture, moisture > WET_THRESHOLD_PCT
