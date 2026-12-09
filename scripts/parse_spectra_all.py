"""
Like parse_images.py, but also the special test areas (banana, glass): saves data/images_parsed/spectra_all.csv.
Normal images: the circle in rois.json. Images in data/rois_test_areas.json: one spectrum per test area instead,
named <image>_<area>, e.g. 086_banana_flesh. Same columns as spectra.csv, plus source_image and area.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" can be imported
from helpers import capture_log, hsi_loading, hsi_reflectance, hsi_rois

TEST_AREAS_FILE = hsi_loading.REPO_FOLDER / "data" / "rois_test_areas.json"
OUTPUT_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "spectra_all.csv"


def main():
    test_areas = json.loads(TEST_AREAS_FILE.read_text())

    # 1. Which images: in the capture log, with ROIs and a raw cube (as parse_images.py)
    log = capture_log.load_capture_log()
    raw_images = set(hsi_loading.list_raw_images())
    images = [image for image in log["image"] if image in raw_images and hsi_rois.has_rois(image)]
    skipped = [image for image in log["image"] if image not in images]
    print(f"{len(images)} images, skipped (no raw image or no ROIs): {', '.join(skipped)}")

    # 2. One table per image (circle), or one per test area
    tables = []
    for number, image in enumerate(images, start=1):
        if image in test_areas:
            for area, box in test_areas[image].items():
                name = f"{image}_{area}"
                print(f"{name}: parsing ({number}/{len(images)})")
                image_shape = hsi_loading.load_cube(image).shape[:2]
                area_mask = hsi_rois.white_box_mask(image_shape, (box["row0"], box["row1"], box["col0"], box["col1"]))
                table = hsi_reflectance.circle_spectrum_table(image, area_mask, name)
                table.insert(1, "source_image", image)
                table.insert(2, "area", area)
                tables.append(table)
        else:
            print(f"{image}: parsing ({number}/{len(images)})")
            table = hsi_reflectance.circle_spectrum_table(image)
            table.insert(1, "source_image", image)
            table.insert(2, "area", "circle")
            tables.append(table)

    # 3. Save
    spectra = pd.concat(tables, ignore_index=True)
    spectra.to_csv(OUTPUT_FILE, index=False)
    print(f"saved {spectra['image'].nunique()} spectra to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
