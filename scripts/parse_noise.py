"""
Measure sensor noise and per-line dip depth in every moisture series image, for analysis/integration_time.ipynb.
Needs the raw images, so it lives here (like parse_images.py) and the notebook only reads the csv files.

Output 1: data/images_parsed/noise_white.csv, one row per image per band:
  image, wavelength_nm
  white_counts_mean   mean white box signal, dark removed
  The white panel is uniform and each column of the upright image is a separate exposure (scan line), so the
  difference between neighbouring columns at the same row is noise. Same detector pixel in both, so fixed
  pattern differences between pixels cancel. That difference is split in two:
  line_common_rel_std the part shared by the whole line (all pixels brighter or darker together, e.g. lamp
                      flicker), as a fraction of the signal: std of the line mean, relative
  pixel_var           the rest: noise of one pixel on its own (counts^2), var(difference - line part) / 2
  saturated           True if any white box pixel is at 4095 in this band (don't use the row)

Output 2: data/images_parsed/line_dips.csv, one row per scan line through the circle:
  image, column, pixel_count, dip_depth (930/970/1000 nm, like models/dip_line)

Run from the repo folder: python scripts/parse_noise.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" and "models" can be imported
from helpers import capture_log, hsi_lines, hsi_loading, hsi_rois
from helpers.hsi_loading import SENSOR_MAX_VALUE
from models.dip_line import model

OUTPUT_FOLDER = hsi_loading.REPO_FOLDER / "data" / "images_parsed"
SERIES = ["D1", "L1"]


def white_noise_table(image):
    cube = hsi_loading.load_cube(image)
    dark = hsi_loading.load_dark(image)
    white_box, _ = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))
    mask = hsi_rois.white_box_mask(cube.shape[:2], white_box)
    rows, columns = np.where(mask)
    box = (slice(rows.min(), rows.max() + 1), slice(columns.min(), columns.max() + 1))

    raw = cube[box]                                            # (rows, columns, bands)
    signal = raw.astype(np.float32) - dark[box]
    neighbour_difference = np.diff(signal, axis=1)             # column to column = scan line to scan line
    line_part = neighbour_difference.mean(axis=0)              # (column pairs, bands): shared by the whole line
    mean = signal.mean(axis=(0, 1))
    return pd.DataFrame({
        "image": image,
        "wavelength_nm": hsi_loading.load_wavelengths(image),
        "white_counts_mean": mean,
        "pixel_var": (neighbour_difference - line_part).var(axis=(0, 1)) / 2,
        "line_common_rel_std": np.sqrt(line_part.var(axis=0) / 2) / mean,
        "saturated": (raw >= SENSOR_MAX_VALUE).any(axis=(0, 1)),
    })


def line_dip_table(image):
    lines = hsi_lines.circle_lines(image)
    return pd.DataFrame({
        "image": image,
        "column": lines["columns"],
        "pixel_count": lines["pixel_count"],
        "dip_depth": model.dip_depth(lines["reflectance"], lines["wavelengths"]),
    })


def main():
    log = capture_log.load_capture_log()
    raw_images = set(hsi_loading.list_raw_images())
    images = [image for image in log.loc[log["series"].isin(SERIES), "image"]
              if image in raw_images and hsi_rois.has_rois(image)]

    noise, dips = [], []
    for number, image in enumerate(images, start=1):
        print(f"{image}: parsing ({number}/{len(images)})")
        noise.append(white_noise_table(image))
        dips.append(line_dip_table(image))

    pd.concat(noise, ignore_index=True).to_csv(OUTPUT_FOLDER / "noise_white.csv", index=False)
    pd.concat(dips, ignore_index=True).to_csv(OUTPUT_FOLDER / "line_dips.csv", index=False)
    print(f"saved noise_white.csv and line_dips.csv ({len(images)} images) to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
