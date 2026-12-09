"""
Train the "pls" model on the dry-referenced dip spectrum, test it, and save it as a json file next to this script.

Reads the same csv files as the neural net (data/dnn_dataset, made by make_dnn_datasets.py), so both
models get the same rows, inputs and split:
  pls_train_D1_L1_D2_L2.json   trained on D1, L1, D2, L2 (most steps), tested on the left-out steps of all four
  pls_train_D1_L1.json         trained on D1, L1, tested on D2, L2 (all steps)

For each split:
  1. choose the number of components: fit on the train rows only, score on the validation rows,
     keep the smallest number within 10 % of the lowest validation error (model.COMPONENT_CHOICES).
     The validation set is small (4-8 steps), so the exact minimum is partly noise: when more
     components do not clearly help, the simpler model wins
  2. refit with that number on train + validation, and score once on the test rows
The test rows are never used to choose anything.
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
    "train_D1_L1_D2_L2": "dip_spectrum_split_steps.csv",
    "train_D1_L1": "dip_spectrum_split_run.csv",
}
DRY_STEP = 0
WITHIN_BEST = 0.10    # take the fewest components whose validation RMSE is within 10 % of the best


def rmse(true, estimated):
    return np.sqrt(np.mean((estimated - true) ** 2))


def score(name, true, estimated):
    """One line: how well the estimates match."""
    error = estimated - true
    right = (estimated > model.WET_THRESHOLD_PCT) == (true > model.WET_THRESHOLD_PCT)
    print(f"  {name:<32} {len(true):>3} shots   RMSE {rmse(true, estimated):5.1f} %   "
          f"bias {error.mean():+5.1f} %   wet/dry right {100 * right.mean():3.0f} %")


def estimate(X, fitted):
    x_mean, y_mean, weights = fitted
    return y_mean + (X - x_mean) @ weights


def main():
    for split_name, file_name in SPLITS.items():
        data = pd.read_csv(DATASET_FOLDER / file_name, dtype={"image": str})
        band_columns = [column for column in data.columns if column.startswith("dip_")]
        wavelengths = np.array([float(column[len("dip_"):]) for column in band_columns])
        X = data[band_columns].values
        y = data["moisture_wb_pct"].values
        scored = (data["step"] != DRY_STEP).values
        train = (data["split"] == "train").values
        validation = (data["split"] == "validation").values
        test = (data["split"] == "test").values

        print(f"\nModel pls_{split_name}: {file_name}, {len(band_columns)} bands "
              f"{wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm")

        # 1. Choose the number of components on the validation rows
        print(f"  choosing components: fit on {train.sum()} train shots, "
              f"score on {(validation & scored).sum()} validation shots")
        validation_rmse = {}
        for components in model.COMPONENT_CHOICES:
            fitted = model.fit(X[train], y[train], components)
            validation_rmse[components] = rmse(y[validation & scored], estimate(X[validation & scored], fitted))
            print(f"    {components} components: validation RMSE {validation_rmse[components]:5.1f} %")
        best = min(validation_rmse.values())
        components = min(k for k, value in validation_rmse.items() if value <= best * (1 + WITHIN_BEST))
        print(f"  -> {components} components (fewest within {WITHIN_BEST:.0%} of the best, {best:.1f} %)")

        # 2. Refit on train + validation, score once on test
        fit_rows = train | validation
        x_mean, y_mean, weights = model.fit(X[fit_rows], y[fit_rows], components)
        estimated = estimate(X, (x_mean, y_mean, weights))
        print(f"  final fit on {fit_rows.sum()} shots (train + validation)")
        score("fitted shots (not a test)", y[fit_rows & scored], estimated[fit_rows & scored])
        score("test", y[test & scored], estimated[test & scored])
        for series in sorted(data.loc[test, "series"].unique()):
            in_series = (data["series"] == series).values
            score(f"  test, {series}", y[test & scored & in_series], estimated[test & scored & in_series])

        trained = {
            "model": "pls",
            "version": split_name,
            "components": components,
            "validation_rmse": {str(k): round(v, 2) for k, v in validation_rmse.items()},
            "line_nm": [model.LINE_LEFT_NM, model.LINE_RIGHT_NM],
            "wavelengths_nm": wavelengths.tolist(),
            "x_mean": x_mean.tolist(),
            "y_mean": float(y_mean),
            "weights": weights.tolist(),
            "dataset": file_name,
            "trained_on_series": sorted(data.loc[fit_rows, "series"].unique().tolist()),
            "trained_date": str(date.today()),
        }
        model_file = MODEL_FOLDER / f"pls_{split_name}.json"
        model_file.write_text(json.dumps(trained, indent=2))
        print(f"  saved {model_file.name}")


if __name__ == "__main__":
    main()
