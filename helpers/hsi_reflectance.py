"""
Calculate the reflectance spectrum of the material circle in one image:
reflectance = (circle pixel - dark) / mean(white box - dark), for every band.
"""
import warnings

import numpy as np
import pandas as pd

from helpers import hsi_loading, hsi_rois
from helpers.hsi_loading import SENSOR_MAX_VALUE


def circle_reflectance_pixels(image, area_mask=None):
    """Reflectance of every pixel in the material circle.
    area_mask: optional (rows, columns) True/False array to use other pixels instead of the circle
    (e.g. the test areas in data/rois_test_areas.json). "circle" below then means those pixels.

    Returns a dict with:
      reflectance       (circle pixels, bands), saturated circle pixels are NaN
      white_counts      (bands,) mean white box signal after removing dark
      circle_counts     (bands,) mean circle signal after removing dark
      white_saturated   (white pixels, bands) True where the white box pixel is at 4095
      circle_saturated  (circle pixels, bands) True where the circle pixel is at 4095
    """
    # 1. Load the image, its dark reference and its ROIs
    cube = hsi_loading.load_cube(image)
    dark = hsi_loading.load_dark(image)
    rois = hsi_rois.load_rois(image)
    if rois is None:
        raise ValueError(f"image {image} has no ROIs: draw them with scripts/draw_rois.py")
    white_box, material_circle = hsi_rois.white_box_and_circle(rois)

    # 2. Pick out the pixels inside the white box and the circle -> (pixels, bands)
    image_shape = cube.shape[:2]
    white_mask = hsi_rois.white_box_mask(image_shape, white_box)
    circle_mask = hsi_rois.material_circle_mask(image_shape, material_circle) if area_mask is None else area_mask

    white_pixels = cube[white_mask].astype(np.float32)
    circle_pixels = cube[circle_mask].astype(np.float32)

    # 3. Remember which pixels are saturated (before removing dark)
    white_saturated = white_pixels >= SENSOR_MAX_VALUE
    circle_saturated = circle_pixels >= SENSOR_MAX_VALUE

    # 4. Remove the dark signal
    white_pixels = white_pixels - dark[white_mask]
    circle_pixels = circle_pixels - dark[circle_mask]

    # 5. One white value per band: the mean over the whole white box
    white_counts = white_pixels.mean(axis=0)

    # 6. Reflectance of each circle pixel. Saturated pixels have an unknown value -> NaN
    reflectance = circle_pixels / white_counts
    reflectance[circle_saturated] = np.nan

    return {
        "reflectance": reflectance,
        "white_counts": white_counts,
        "circle_counts": circle_pixels.mean(axis=0),
        "white_saturated": white_saturated,
        "circle_saturated": circle_saturated,
    }


def circle_spectrum_table(image, area_mask=None, name=None) -> pd.DataFrame:
    """One row per band with statistics of the circle reflectance (the format of spectra.csv).
    area_mask: other pixels instead of the circle (see circle_reflectance_pixels); name: what goes in the image column."""
    result = circle_reflectance_pixels(image, area_mask)
    reflectance = result["reflectance"]

    # A band where every circle pixel is saturated is all NaN: that gives NaN plus a warning we don't need
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        table = pd.DataFrame({
            "image": name or hsi_loading.image_name(image),
            "wavelength_nm": hsi_loading.load_wavelengths(image),
            "reflectance_mean": np.nanmean(reflectance, axis=0),
            "reflectance_std": np.nanstd(reflectance, axis=0),
            "reflectance_median": np.nanmedian(reflectance, axis=0),
            "reflectance_p5": np.nanpercentile(reflectance, 5, axis=0),
            "reflectance_p25": np.nanpercentile(reflectance, 25, axis=0),
            "reflectance_p75": np.nanpercentile(reflectance, 75, axis=0),
            "reflectance_p95": np.nanpercentile(reflectance, 95, axis=0),
            "white_counts_mean": result["white_counts"],
            "circle_counts_mean": result["circle_counts"],
            "white_saturated_pct": 100 * result["white_saturated"].mean(axis=0),
            "circle_saturated_pct": 100 * result["circle_saturated"].mean(axis=0),
        })

    # Mark bands we should not trust: any saturated pixel in the white box or the circle.
    # The values are kept, so they can still be plotted (marked).
    table["saturated"] = (table["white_saturated_pct"] > 0) | (table["circle_saturated_pct"] > 0)
    return table
