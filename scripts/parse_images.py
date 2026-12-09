"""
Extract the circle reflectance spectrum of every image (in the capture log, with ROIs)
and save it to data/images_parsed/spectra.csv, so analysis doesn't need the raw images.

Output: one row per image per band (about 85 images x 204 bands). Columns:
  image                      image number, e.g. "099" (join with the capture log for series, step, moisture)
  wavelength_nm              centre wavelength of the band
  reflectance_mean / _std / _median
                             reflectance statistics over the circle pixels (saturated pixels left out)
  reflectance_p5 / _p25 / _p75 / _p95
                             percentiles: 5 / 25 / 75 / 95 % of the circle pixels have a lower reflectance
  white_counts_mean          mean sensor signal in the white box, dark removed
  circle_counts_mean         mean sensor signal in the circle, dark removed
  white_saturated_pct        % of white box pixels at the sensor maximum (4095) in this band
  circle_saturated_pct       % of circle pixels at the sensor maximum (4095) in this band
  saturated                  True if any white box or circle pixel is saturated in this band:
                             don't use the reflectance there (kept so it can be plotted, marked)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" can be imported
from helpers import capture_log, hsi_loading, hsi_reflectance, hsi_rois

OUTPUT_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "spectra.csv"


def main():
    # 1. Which images to parse: in the capture log, with ROIs and a raw cube
    log = capture_log.load_capture_log()
    raw_images = set(hsi_loading.list_raw_images())

    images_to_parse = []
    for image in log["image"]:
        if image not in raw_images:
            print(f"{image}: skipped, no raw image")
        elif not hsi_rois.has_rois(image):
            print(f"{image}: skipped, no ROIs")
        else:
            images_to_parse.append(image)
            
            
    print(images_to_parse)

    print()
    
    # 2. Make the spectrum table of each image (one row per band)
    tables = []
    for number, image in enumerate(images_to_parse, start=1):
        print(f"{image}: parsing ({number}/{len(images_to_parse)})")
        tables.append(hsi_reflectance.circle_spectrum_table(image))

    # 3. Put all images in one table and save it
    spectra = pd.concat(tables, ignore_index=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    spectra.to_csv(OUTPUT_FILE, index=False)
    print(f"saved {len(images_to_parse)} images to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
