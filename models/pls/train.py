"""
Train the "pls" model for every test in models/experiments.py and both inputs (experiments.INPUTS),
and save one json file per test next to this script: pls_<test>.json on the dry-referenced dip spectrum
(e.g. pls_train_D1_L1.json), pls_shoulder_<test>.json on the shoulder spectrum (no dry reference).

For each test:
  1. choose the number of components by cross-validation on the training rows (experiments.FOLDS):
     the fewest components within 10 % of the best cross-validation RMSE
  2. fit with that number on all training rows, and score once on the test rows
The test rows are never used to choose anything. The dry step is never scored.

Run from the repo folder: python models/pls/train.py
"""
import json
import sys
from datetime import date
from pathlib import Path

MODEL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_FOLDER.parent.parent))     # repo folder, so "models" can be imported
from models import experiments
from models.pls import model


def estimate(X, fitted):
    x_mean, y_mean, weights = fitted
    return y_mean + (X - x_mean) @ weights


def main():
    for input in experiments.INPUTS:
        train(input)


def train(input):
    data, band_columns = experiments.load_data(input)
    wavelengths = experiments.band_wavelengths(band_columns)
    X_all, y_all = data[band_columns].values, data["moisture_wb_pct"].values
    print(f"\n===== input: {input}, {len(data)} images, {len(band_columns)} bands "
          f"{wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm, folds: {experiments.FOLDS}")

    for test_name, (train_rows, test_rows) in experiments.tests(data).items():
        train_data = data[train_rows].reset_index(drop=True)
        X, y = X_all[train_rows], y_all[train_rows]

        # 1. Number of components by cross-validation on the training rows
        cv_rmse = {}
        for components in model.COMPONENT_CHOICES:
            cv_rmse[components] = experiments.cross_validation_rmse(
                lambda X_fit, y_fit, X_check: estimate(X_check, model.fit(X_fit, y_fit, components)),
                X, y, train_data)
        best = min(cv_rmse.values())
        components = min(k for k, value in cv_rmse.items() if value <= best * (1 + experiments.WITHIN_BEST))

        # 2. Fit on all training rows, score on the test rows
        x_mean, y_mean, weights = model.fit(X, y, components)
        estimated = estimate(X_all, (x_mean, y_mean, weights))
        name = experiments.model_name("pls", input, test_name)
        print(f"\n{name}: {train_rows.sum()} training images, cross-validation RMSE "
              + ", ".join(f"{k}: {v:.1f}" for k, v in cv_rmse.items()) + f" -> {components} components")
        experiments.print_test_scores(data, test_rows, estimated)

        trained = {
            "model": "pls",
            "version": test_name,
            "input": input,
            "trained_on": experiments.trained_on(test_name),
            "components": components,
            "folds": experiments.FOLDS,
            "cross_validation_rmse": {str(k): round(v, 2) for k, v in cv_rmse.items()},
            "line_nm": [model.LINE_LEFT_NM, model.LINE_RIGHT_NM],
            "wavelengths_nm": wavelengths.tolist(),
            "x_mean": x_mean.tolist(),
            "y_mean": float(y_mean),
            "weights": weights.tolist(),
            "trained_date": str(date.today()),
        }
        (MODEL_FOLDER / f"{name}.json").write_text(json.dumps(trained, indent=2))


if __name__ == "__main__":
    main()
