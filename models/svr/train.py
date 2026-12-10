"""
Train the "svr" model (RBF kernel) on the dry-referenced dip spectrum, test it, and save it as json.

Same data and rows as the pls model (data/dnn_dataset):
  svr_train_D1_L1_D2_L2.json   trained on D1, L1, D2, L2 (most steps), tested on the left-out steps of all four
  svr_train_D1_L1.json         trained on D1, L1, tested on D2, L2 (all steps)

For each model:
  1. choose gamma, C and epsilon by cross-validation on the non-test rows (FOLDS below):
     every combination in the grid is fitted on the other folds and checked on the left-out fold;
     score = RMSE over all left-out predictions (dry step not scored)
  2. keep the combinations within 10 % of the best, and take the simplest:
     smallest gamma (smoothest curve), then smallest C, then largest epsilon
  3. refit on all non-test rows and check once on the test rows
The test rows are never used to choose anything. The bands are rescaled (mean 0, std 1) inside every fit,
with that fit's training rows only.

Run from the repo folder: python models/svr/train.py
"""
import json
import sys
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

MODEL_FOLDER = Path(__file__).resolve().parent
REPO_FOLDER = MODEL_FOLDER.parent.parent
sys.path.insert(0, str(REPO_FOLDER))     # so "models" can be imported
from models.svr import model

DATASET_FOLDER = REPO_FOLDER / "data" / "dnn_dataset"
MODELS = {   # saved as svr_<name>.json: dataset
    "train_D1_L1_D2_L2": "dip_spectrum_split_steps.csv",
    "train_D1_L1": "dip_spectrum_split_run.csv",
}

# How the non-test rows are split into cross-validation folds. Must match the neural net (still to check):
#   "by_step":   5 folds, all shots of a step stay together, every fold has steps from every sample
#   "by_sample": one sample per fold (D1, L1, D2, L2): fit on the others, check on that one
FOLDS = "by_step"
N_FOLDS_BY_STEP = 5

GAMMAS = [0.001, 0.003, 0.01, 0.03, 0.1]      # bump width: small = smooth, almost a straight line
CS = [1, 10, 100, 1000, 10000]                # how hard to push the points into the tube
EPSILONS = [0.5, 1, 2, 4]                     # tube half-width, moisture percentage points
WITHIN_BEST = 0.10
DRY_STEP = 0


def make_svr(gamma, C, epsilon):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", gamma=gamma, C=C, epsilon=epsilon))


def fold_splitter(data):
    """The folds and the group label of every row."""
    if FOLDS == "by_step":
        return GroupKFold(n_splits=N_FOLDS_BY_STEP), data["series"] + "_" + data["step"].astype(str)
    if FOLDS == "by_sample":
        return LeaveOneGroupOut(), data["series"]
    raise ValueError(f"unknown FOLDS {FOLDS!r}")


def cross_validation_rmse(X, y, data, scored, gamma, C, epsilon):
    """RMSE over all left-out predictions, dry step not scored."""
    splitter, groups = fold_splitter(data)
    estimated = np.full(len(y), np.nan)
    for fit_rows, check_rows in splitter.split(X, y, groups):
        estimated[check_rows] = make_svr(gamma, C, epsilon).fit(X[fit_rows], y[fit_rows]).predict(X[check_rows])
    return np.sqrt(np.mean((estimated[scored] - y[scored]) ** 2))


def score(name, true, estimated):
    error = estimated - true
    right = (estimated > model.WET_THRESHOLD_PCT) == (true > model.WET_THRESHOLD_PCT)
    print(f"  {name:<32} {len(true):>3} shots   RMSE {np.sqrt(np.mean(error ** 2)):5.1f} %   "
          f"bias {error.mean():+5.1f} %   wet/dry right {100 * right.mean():3.0f} %")


def main():
    for name, file_name in MODELS.items():
        data = pd.read_csv(DATASET_FOLDER / file_name, dtype={"image": str})
        band_columns = [column for column in data.columns if column.startswith("dip_")]
        wavelengths = np.array([float(column[len("dip_"):]) for column in band_columns])
        test = (data["split"] == "test").values
        fit_data = data[~test].reset_index(drop=True)
        X, y = fit_data[band_columns].values, fit_data["moisture_wb_pct"].values
        scored = (fit_data["step"] != DRY_STEP).values

        print(f"\nModel svr_{name}: {file_name}, {len(band_columns)} bands, {len(fit_data)} non-test shots, "
              f"folds: {FOLDS}")

        # 1. Cross-validation over the grid
        grid = []
        for gamma, C, epsilon in product(GAMMAS, CS, EPSILONS):
            grid.append({"gamma": gamma, "C": C, "epsilon": epsilon,
                         "cv_rmse": cross_validation_rmse(X, y, fit_data, scored, gamma, C, epsilon)})
        grid = pd.DataFrame(grid)

        # 2. Simplest combination within 10 % of the best
        best = grid["cv_rmse"].min()
        close = grid[grid["cv_rmse"] <= best * (1 + WITHIN_BEST)]
        chosen = close.sort_values(["gamma", "C", "epsilon"], ascending=[True, True, False]).iloc[0]
        print(f"  best cross-validation RMSE {best:.1f} %, {len(close)} of {len(grid)} combinations within 10 %")
        print(f"  -> gamma {chosen['gamma']}, C {chosen['C']:.0f}, epsilon {chosen['epsilon']} "
              f"(cross-validation RMSE {chosen['cv_rmse']:.1f} %)")

        # 3. Refit on all non-test rows, check once on test
        svr = make_svr(chosen["gamma"], chosen["C"], chosen["epsilon"]).fit(X, y)
        scaler, regressor = svr.named_steps["standardscaler"], svr.named_steps["svr"]
        trained = {
            "model": "svr",
            "version": name,
            "gamma": float(chosen["gamma"]),
            "C": float(chosen["C"]),
            "epsilon": float(chosen["epsilon"]),
            "folds": FOLDS,
            "wavelengths_nm": wavelengths.tolist(),
            "band_mean": scaler.mean_.tolist(),
            "band_std": scaler.scale_.tolist(),
            "support_vectors": regressor.support_vectors_.tolist(),
            "weights": regressor.dual_coef_[0].tolist(),
            "intercept": float(regressor.intercept_[0]),
            "cross_validation_grid": grid.round(3).to_dict(orient="records"),
            "dataset": file_name,
            "trained_on_series": sorted(fit_data["series"].unique().tolist()),
            "trained_date": str(date.today()),
        }
        print(f"  final fit on {len(fit_data)} shots: {len(regressor.support_)} support vectors")

        # The saved json must give the same numbers as scikit-learn
        X_all, y_all = data[band_columns].values, data["moisture_wb_pct"].values
        from_json = model.estimate(trained, X_all)
        assert np.allclose(from_json, svr.predict(X_all), atol=1e-6), "json model differs from scikit-learn"

        scored_all = (data["step"] != DRY_STEP).values
        score("fitted shots (not a test)", y_all[~test & scored_all], from_json[~test & scored_all])
        score("test", y_all[test & scored_all], from_json[test & scored_all])
        for series in sorted(data.loc[test, "series"].unique()):
            in_series = (data["series"] == series).values
            score(f"  test, {series}", y_all[test & scored_all & in_series], from_json[test & scored_all & in_series])

        model_file = MODEL_FOLDER / f"svr_{name}.json"
        model_file.write_text(json.dumps(trained, indent=1))
        print(f"  saved {model_file.name}")


if __name__ == "__main__":
    main()
