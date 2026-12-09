"""
Train the "pls" model: 2-component PLS on the dry-referenced dip spectrum, test it, and save it as a
json file next to this script.

Reads the same csv files as the neural net (data/dnn_dataset, made by make_dnn_datasets.py), so both
models get the same rows, inputs and split:
  steps   held-out steps of all four series are the test          -> pls_steps.json
  run     train on run 1 (D1, L1), test on all of run 2 (D2, L2)  -> pls_run.json
Training uses the train and validation rows: PLS has no settings to tune, so validation is just more data.
The dry step (step 0) is never scored: with a dry reference it sits at ~0 by construction.

Run from the repo folder: python models/pls/train.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_FOLDER = Path(__file__).resolve().parent
REPO_FOLDER = MODEL_FOLDER.parent.parent
sys.path.insert(0, str(REPO_FOLDER))     # so "models" can be imported
from models.pls import model

DATASET_FOLDER = REPO_FOLDER / "data" / "dnn_dataset"
SPLITS = {
    "steps": "dip_spectrum_split_steps.csv",
    "run": "dip_spectrum_split_run.csv",
}
DRY_STEP = 0


def score(name, true, estimated):
    """One line: how well the estimates match."""
    error = estimated - true
    right = (estimated > model.WET_THRESHOLD_PCT) == (true > model.WET_THRESHOLD_PCT)
    print(f"  {name:<32} {len(true):>3} shots   RMSE {np.sqrt(np.mean(error ** 2)):5.1f} %   "
          f"bias {error.mean():+5.1f} %   wet/dry right {100 * right.mean():3.0f} %")


def main():
    for split_name, file_name in SPLITS.items():
        data = pd.read_csv(DATASET_FOLDER / file_name, dtype={"image": str})
        band_columns = [column for column in data.columns if column.startswith("dip_")]
        wavelengths = np.array([float(column[len("dip_"):]) for column in band_columns])
        X = data[band_columns].values
        y = data["moisture_wb_pct"].values
        train = (data["split"] != "test").values
        test = (data["split"] == "test").values
        scored = (data["step"] != DRY_STEP).values

        x_mean, y_mean, weights = model.fit(X[train], y[train])
        estimated = y_mean + (X - x_mean) @ weights

        print(f"\nModel pls_{split_name}: {file_name}, {len(band_columns)} bands "
              f"{wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm, {model.COMPONENTS} components, "
              f"{train.sum()} training shots")
        score("training shots (fit, not a test)", y[train & scored], estimated[train & scored])
        score("test", y[test & scored], estimated[test & scored])
        for series in sorted(data.loc[test, "series"].unique()):
            in_series = (data["series"] == series).values
            score(f"  test, {series}", y[test & scored & in_series], estimated[test & scored & in_series])

        if split_name == "steps":
            table = pd.DataFrame({"series": data["series"], "step": data["step"],
                                  "true %": y, "estimated %": estimated})[test & scored]
            print(table.groupby(["series", "step"]).mean().round(1).to_string())

        trained = {
            "model": "pls",
            "version": split_name,
            "components": model.COMPONENTS,
            "line_nm": [model.LINE_LEFT_NM, model.LINE_RIGHT_NM],
            "wavelengths_nm": wavelengths.tolist(),
            "x_mean": x_mean.tolist(),
            "y_mean": float(y_mean),
            "weights": weights.tolist(),
            "dataset": file_name,
            "trained_on_series": sorted(data.loc[train, "series"].unique().tolist()),
            "trained_date": str(date.today()),
        }
        model_file = MODEL_FOLDER / f"pls_{split_name}.json"
        model_file.write_text(json.dumps(trained, indent=2))
        print(f"  saved {model_file.name}")


if __name__ == "__main__":
    main()
