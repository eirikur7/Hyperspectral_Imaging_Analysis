"""
Train the "svr" model (RBF kernel) for every test in models/experiments.py and both inputs (experiments.INPUTS),
and save one json file per test next to this script: svr_<test>.json on the dry-referenced dip spectrum
(e.g. svr_train_D1_L1.json), svr_shoulder_<test>.json on the shoulder spectrum (no dry reference).

For each test:
  1. choose gamma, C and epsilon by cross-validation on the training rows (experiments.FOLDS)
  2. keep the combinations within 10 % of the best, and take the simplest:
     smallest gamma (smoothest curve), then smallest C, then largest epsilon
  3. fit on all training rows and score once on the test rows
The test rows are never used to choose anything. The bands are rescaled (mean 0, std 1) inside every fit,
with that fit's training rows only. The dry step is never scored.

Run from the repo folder: python models/svr/train.py
"""
import json
import sys
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

MODEL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_FOLDER.parent.parent))     # repo folder, so "models" can be imported
from models import experiments
from models.svr import model

GAMMAS = [0.001, 0.003, 0.01, 0.03, 0.1]      # bump width: small = smooth, almost a straight line
CS = [1, 10, 100, 1000, 10000]                # how hard to push the points into the tube
EPSILONS = [0.5, 1, 2, 4]                     # tube half-width, moisture percentage points


def make_svr(gamma, C, epsilon):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", gamma=gamma, C=C, epsilon=epsilon))


def main():
    for input in experiments.INPUTS:
        train(input)


def train(input):
    data, band_columns = experiments.load_data(input)
    wavelengths = experiments.band_wavelengths(band_columns)
    X_all, y_all = data[band_columns].values, data["moisture_wb_pct"].values
    print(f"\n===== input: {input}, {len(data)} images, {len(band_columns)} bands, folds: {experiments.FOLDS}")

    for test_name, (train_rows, test_rows) in experiments.tests(data).items():
        train_data = data[train_rows].reset_index(drop=True)
        X, y = X_all[train_rows], y_all[train_rows]

        # 1. Cross-validation over the grid
        grid = pd.DataFrame([
            {"gamma": gamma, "C": C, "epsilon": epsilon,
             "cv_rmse": experiments.cross_validation_rmse(
                 lambda X_fit, y_fit, X_check: make_svr(gamma, C, epsilon).fit(X_fit, y_fit).predict(X_check),
                 X, y, train_data)}
            for gamma, C, epsilon in product(GAMMAS, CS, EPSILONS)])

        # 2. Simplest combination within 10 % of the best
        best = grid["cv_rmse"].min()
        close = grid[grid["cv_rmse"] <= best * (1 + experiments.WITHIN_BEST)]
        chosen = close.sort_values(["gamma", "C", "epsilon"], ascending=[True, True, False]).iloc[0]

        # 3. Fit on all training rows, score on the test rows
        svr = make_svr(chosen["gamma"], chosen["C"], chosen["epsilon"]).fit(X, y)
        scaler, regressor = svr.named_steps["standardscaler"], svr.named_steps["svr"]
        trained = {
            "model": "svr",
            "version": test_name,
            "input": input,
            "trained_on": experiments.trained_on(test_name),
            "gamma": float(chosen["gamma"]),
            "C": float(chosen["C"]),
            "epsilon": float(chosen["epsilon"]),
            "folds": experiments.FOLDS,
            "wavelengths_nm": wavelengths.tolist(),
            "band_mean": scaler.mean_.tolist(),
            "band_std": scaler.scale_.tolist(),
            "support_vectors": regressor.support_vectors_.tolist(),
            "weights": regressor.dual_coef_[0].tolist(),
            "intercept": float(regressor.intercept_[0]),
            "cross_validation_grid": grid.round(3).to_dict(orient="records"),
            "trained_date": str(date.today()),
        }

        # The saved json must give the same numbers as scikit-learn
        estimated = model.estimate(trained, X_all)
        assert np.allclose(estimated, svr.predict(X_all), atol=1e-6), "json model differs from scikit-learn"

        name = experiments.model_name("svr", input, test_name)
        print(f"\n{name}: {train_rows.sum()} training images, best cross-validation RMSE {best:.1f}, "
              f"chosen gamma {chosen['gamma']}, C {chosen['C']:.0f}, epsilon {chosen['epsilon']} "
              f"(cross-validation RMSE {chosen['cv_rmse']:.1f}), {len(regressor.support_)} support vectors")
        experiments.print_test_scores(data, test_rows, estimated)
        (MODEL_FOLDER / f"{name}.json").write_text(json.dumps(trained, indent=1))


if __name__ == "__main__":
    main()
