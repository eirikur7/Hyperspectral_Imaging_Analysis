"""
The dip line as a baseline on the same tests as PLS and SVR (models/experiments.py):
moisture = intercept + slope * one dip value, fitted on the training rows, scored on the test rows.

Three versions of the dip value:
  old_dip        1 - R(970) / straight line between R(930) and R(1000), no dry reference (as in Demo 1)
  dry_dip        the dry-referenced dip spectrum at 970 nm: -log10(R / R_dry) minus the straight line,
                 i.e. dip(now) - dip(dry) in absorbance
  shoulder_dip   mean of 1 - R / shoulder curve over 960-980 nm, no dry reference (scripts/parse_shoulder_dips.py);
                 fitted and scored on the rows of the shoulder input (shoulders not saturated)

Saves dip_line_<version>_<test>.json next to this script. The dip line has no settings to choose,
so no cross-validation. models/dip_line/train.py (dip_line_both.json, used by main.py) is separate.

Run from the repo folder: python models/dip_line/train_tests.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

MODEL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_FOLDER.parent.parent))     # repo folder, so "models" can be imported
from models import experiments

DIP_CENTER_NM = 970


def main():
    datasets = {input: experiments.load_data(input)[0] for input in experiments.INPUTS}
    band_columns = [column for column in datasets["dry_reference"].columns if column.startswith("dip_")]
    wavelengths = experiments.band_wavelengths(band_columns)
    center_column = band_columns[int(np.argmin(np.abs(wavelengths - DIP_CENTER_NM)))]
    # version: (input whose rows are used, column with the dip value)
    features = {"old_dip": ("dry_reference", "old_dip"), "dry_dip": ("dry_reference", center_column),
                "shoulder_dip": ("shoulder", "shoulder_dip")}

    for version, (input, column) in features.items():
        data = datasets[input]
        x_all, y_all = data[column].values, data["moisture_wb_pct"].values
        for test_name, (train_rows, test_rows) in experiments.tests(data).items():
            slope, intercept = np.polyfit(x_all[train_rows], y_all[train_rows], 1)
            estimated = intercept + slope * x_all
            print(f"\ndip_line_{version}_{test_name}: moisture = {intercept:.1f} + {slope:.0f} * dip")
            experiments.print_test_scores(data, test_rows, estimated)

            trained = {
                "model": "dip_line",
                "version": f"{version}_{test_name}",
                "feature": version,
                "feature_column": column,
                "input": input,
                "trained_on": experiments.trained_on(test_name),
                "slope": float(slope),
                "intercept": float(intercept),
                "trained_date": str(date.today()),
            }
            (MODEL_FOLDER / f"dip_line_{version}_{test_name}.json").write_text(json.dumps(trained, indent=2))


if __name__ == "__main__":
    main()
