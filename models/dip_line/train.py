"""
Train the "dip_line" model: fit moisture = intercept + slope * dip depth on the training steps,
test it on the steps left out, and save it as a json file next to this script.
Run from the repo folder: python models/dip_line/train.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_FOLDER.parent.parent))     # repo folder, so "helpers" and "models" can be imported
from helpers import capture_log
from models.dip_line import model

SPECTRA_FILE = MODEL_FOLDER.parent.parent / "data" / "images_parsed" / "spectra.csv"

# Which series each saved model is trained on: one file per version, e.g. dip_line_both.json
TRAINING_VERSIONS = {
    "both": ["D1", "L1"],
    "L1": ["L1"],
}

# Steps left out of the fit and used as the test (spread over the range, more in the middle)
#   D1 step 2 = 20 %, step 6 = 41 %      L1 step 1 = 15 %, step 4 = 29 %, step 9 = 60 %
TEST_STEPS = {
    "D1": [2, 6],
    "L1": [1, 4, 9],
}


def load_shots():
    """One row per usable shot with its series, step, moisture and dip depth."""
    log = capture_log.load_capture_log()
    shots = log[log["usable"]].copy()
    shots["step"] = shots["step"].astype(int)

    # Circle spectrum of each shot (from scripts/parse_images.py), one column per wavelength
    spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
    reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
    reflectance = reflectance.loc[shots["image"]]

    shots["dip"] = model.dip_depth(reflectance.values, reflectance.columns.values)
    shots["is_test"] = [step in TEST_STEPS.get(series, []) for series, step in zip(shots["series"], shots["step"])]
    return shots


def test_model(trained, test_shots):
    """Print how well the model does on the test shots."""
    moisture = trained["intercept"] + trained["slope"] * test_shots["dip"]
    true_moisture = test_shots["moisture_wb_pct"]
    error = np.sqrt(np.mean((moisture - true_moisture) ** 2))      # typical error (RMSE)
    right = (moisture > model.WET_THRESHOLD_PCT) == (true_moisture > model.WET_THRESHOLD_PCT)

    print(f"  test shots: {len(test_shots)}, typical error: {error:.1f} % moisture, "
          f"wet/dry right: {right.mean() * 100:.0f} % (threshold {model.WET_THRESHOLD_PCT} %)")
    table = pd.DataFrame({"series": test_shots["series"], "step": test_shots["step"],
                          "true %": true_moisture, "estimated %": moisture})
    print(table.groupby(["series", "step"]).mean().round(1).to_string())


def main():
    shots = load_shots()

    for version, series_list in TRAINING_VERSIONS.items():
        used = shots[shots["series"].isin(series_list)]
        train_shots = used[~used["is_test"]]
        test_shots = used[used["is_test"]]

        # Fit the straight line moisture = intercept + slope * dip
        slope, intercept = np.polyfit(train_shots["dip"], train_shots["moisture_wb_pct"], 1)
        trained = {
            "model": "dip_line",
            "version": version,
            "slope": slope,
            "intercept": intercept,
            "trained_on_series": series_list,
            "test_steps": {series: TEST_STEPS.get(series, []) for series in series_list},
            "trained_date": str(date.today()),
        }

        print(f"\nModel dip_line_{version}: moisture = {intercept:.1f} + {slope:.1f} * dip "
              f"({len(train_shots)} training shots)")
        test_model(trained, test_shots)

        model_file = MODEL_FOLDER / f"dip_line_{version}.json"
        model_file.write_text(json.dumps(trained, indent=2))
        print(f"  saved {model_file.name}")


if __name__ == "__main__":
    main()
