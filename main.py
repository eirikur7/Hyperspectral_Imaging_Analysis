"""
Live moisture pipeline: one image goes in line by line, like a line camera above a conveyor.
For every line: get the line's spectrum -> model -> moisture (%) and wet/dry -> show.
Switch model: change the import and MODEL_FILE below (dip_line or dnn_01). Type another image number in the window to run it.
"""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so "helpers" and "models" can be imported
from helpers import capture_log, hsi_lines, hsi_loading, hsi_rois
from helpers.live_window import LiveWindow
from models.dnn_01 import model          # or: from models.dip_line import model

MODEL_FILE = Path(__file__).resolve().parent / "models" / "dnn_01" / "trial_30.keras"   # or models/dip_line/dip_line_L1.json
START_IMAGE = None     # e.g. "183" to run an image right away; None waits for one to be typed
MIN_LINE_FILL = 0.5     # skip lines with fewer circle pixels than half the longest line (circle edges)


def true_moisture(image):
    """Moisture from the capture log, or None if the image is not in a moisture series (e.g. the banana)."""
    log = capture_log.load_capture_log().set_index("image")
    if image in log.index and not math.isnan(log.loc[image, "moisture_wb_pct"]):
        return log.loc[image, "moisture_wb_pct"]
    return None


def series_label(image):
    """E.g. "D1 (dark), step 4", or None if the image is not in a moisture series."""
    log = capture_log.load_capture_log().set_index("image")
    if image not in log.index or not isinstance(log.loc[image, "series"], str):
        return None
    names = {"D1": "dark", "L1": "light"}
    series = log.loc[image, "series"]
    return f"{series} ({names.get(series, '')}), step {int(log.loc[image, 'step'])}"


def can_run(image, window):
    if image not in hsi_loading.list_raw_images():
        window.message(f"Image {image}: no raw image in data/images_raw")
        return False
    if not hsi_rois.has_rois(image):
        window.message(f"Image {image}: no ROIs yet, draw them with scripts/draw_rois.py")
        return False
    return True


def main():
    trained_model = model.load(MODEL_FILE)
    window = LiveWindow(model.WET_THRESHOLD_PCT, MODEL_FILE.stem)

    image = START_IMAGE
    if image is None:
        window.message("Type an image number below and press Enter")
        image = window.wait_for_image()
    while image is not None:
        if can_run(image, window):
            lines = hsi_lines.circle_lines(image, MIN_LINE_FILL)
            window.start_image(image, lines, true_moisture(image), series_label(image))

            # The conveyor: one line at a time
            for number, reflectance in enumerate(lines["reflectance"]):
                moisture, wet = model.predict(trained_model, reflectance, lines["wavelengths"])
                window.show_line(number, reflectance, moisture, wet)
                if window.requested_image:      # the user asked for another image
                    break

        image = window.wait_for_image()


if __name__ == "__main__":
    main()
