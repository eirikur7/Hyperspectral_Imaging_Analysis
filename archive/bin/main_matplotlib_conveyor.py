"""
Live moisture pipeline: a moisture series moves under the camera on a belt, wettest first, like the product in a dryer.
The camera reads one line at a time. For every line: spectrum -> model input -> moisture (%) and wet/dry -> show.
The estimate shown is of the last AVERAGE_LINES lines together, across image changes like a belt (their reflectance
averaged first, so the model gets a smooth spectrum like the image means it was trained on): a single line is noisy.

The belt comes from data/demo/conveyor_<series>.npz (made once by scripts/make_demo_cache.py from the raw images),
so no raw image is loaded here. The model runs live on every line.
Switch model: change MODEL_FILE: a pls or svr json (the json says which input it needs), or a neural net .keras file
from a run folder in models/dnn (loaded with TensorFlow/Keras, its scalers.pkl from the run folder; DNN_INPUT says
which input it was trained on).
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

REPO_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_FOLDER))   # so "helpers" and "models" can be imported
from helpers.conveyor_window import ConveyorWindow
from models.dip_line.model import WET_THRESHOLD_PCT
from models.pls import model as pls
from models.svr import model as svr

# CONVEYOR_FILE = REPO_FOLDER / "data" / "demo" / "conveyor_D1.npz"
CONVEYOR_FILE = REPO_FOLDER / "data" / "demo" / "conveyor_L2.npz"


# MODEL_FILE = REPO_FOLDER / "models" / "pls" / "pls_shoulder_train_L1_D2_L2.json"   # trained without D1
MODEL_FILE = (REPO_FOLDER / "models" / "dnn" / "DNN_fitted_dip_depth_50trials_2026-12-10_141115" / "models"
              / "trial_24.keras")     # trained on D1, L1, D2, L2 with the left-out steps held out: saw most D1 steps
# MODEL_FILE = REPO_FOLDER / "models" / "svr" / "svr_shoulder_train_D1_L1_D2_L2.json"   # same training rows as the net
DNN_INPUT = "shoulder"                # the dip spectrum the neural net was trained on (the run's data.yaml)
DNN_TRAINED_ON = "D1, L1, D2, L2"
AVERAGE_LINES = 20        # the estimate uses this many of the last lines together
LINES_PER_SECOND = 20     # belt speed
FRAMES_PER_SECOND = 12    # screen updates; lower = lighter


def estimate(model, x):
    """Moisture from model inputs x (n, bands)."""
    if model["model"] == "pls":
        return model["y_mean"] + (x - np.array(model["x_mean"])) @ np.array(model["weights"])
    if model["model"] == "svr":
        return svr.estimate(model, x)
    if model["model"] == "dnn":
        scalers = model["scalers"]
        z = (x - scalers["inputs"].mean_) / scalers["inputs"].scale_
        output = np.asarray(model["net"](z.astype(np.float32), training=False))[:, 0]
        return output * scalers["outputs"].scale_[0] + scalers["outputs"].mean_[0]
    raise ValueError(f"unknown model {model['model']!r}")


def load_model(model_file):
    """A pls or svr json, or a neural net (.keras file in a run folder, with the run's scalers.pkl)."""
    if model_file.suffix != ".keras":
        return pls.load(model_file)
    import joblib
    import keras
    scalers = joblib.load(model_file.parent.parent / "scalers.pkl")
    return {"model": "dnn", "input": DNN_INPUT, "trained_on": DNN_TRAINED_ON, "scalers": scalers,
            "net": keras.models.load_model(model_file),
            "wavelengths_nm": [float(name[len("dip_"):]) for name in scalers["inputs"].feature_names_in_]}


def main():
    conveyor = dict(np.load(CONVEYOR_FILE))
    model = load_model(MODEL_FILE) 
    reflectance, wavelengths, dry = conveyor["reflectance"], conveyor["wavelengths"], conveyor["dry_reflectance"]
    n_lines = len(reflectance)

    def model_input(spectra):
        return pls.model_input(model, spectra, wavelengths, dry)

    # Fixed y range for the input plot, from a quick look at every 20th line
    sample = model_input(reflectance[::20])
    spread = np.abs(sample).max()
    uses_shoulder = model.get("input", "dry_reference") == "shoulder"

    model_text = (f"model: {MODEL_FILE.stem} (trained on {model['trained_on']}; "
                  f"{'no dry reference' if uses_shoulder else 'dry reference of ' + str(conveyor['series'])})    "
                  f"average of {AVERAGE_LINES} lines")
    window = ConveyorWindow(conveyor, WET_THRESHOLD_PCT, model_text, np.array(model["wavelengths_nm"]),
                            (-0.3 * spread, 1.1 * spread),
                            "1 - R / shoulder curve" if uses_shoulder else "absorbance gained since dry")

    single = np.full(n_lines, np.nan)
    mean = np.full(n_lines, np.nan)
    state = {"next": 0, "paused": False, "budget": 0.0, "x": np.zeros(len(model["wavelengths_nm"]))}
    lines_per_frame = LINES_PER_SECOND / FRAMES_PER_SECOND

    def step(_frame):
        if state["paused"] or state["next"] >= n_lines:
            return window.animated
        state["budget"] += lines_per_frame
        first = state["next"]
        last = min(first + int(state["budget"]), n_lines) - 1
        if last < first:
            return window.animated
        state["budget"] -= last - first + 1

        # The pipeline for this frame's lines (one model call for all of them): each line on its own,
        # and each line together with the AVERAGE_LINES - 1 lines before it
        lines = range(first, last + 1)
        single[first:last + 1] = estimate(model, model_input(reflectance[first:last + 1]))
        averaged = np.array([reflectance[max(0, line - AVERAGE_LINES + 1):line + 1].mean(axis=0) for line in lines])
        x = model_input(averaged)
        mean[first:last + 1] = estimate(model, x)
        state["x"] = x[-1]
        state["next"] = last + 1

        image = conveyor["image_of_line"][last]
        image_text = (f"{conveyor['series']}, image {conveyor['images'][image]} (step {conveyor['steps'][image]})    "
                      f"true moisture {conveyor['true_moisture'][last]:.1f} %")
        return window.show(first, last, image_text, single, mean, state["x"])

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "r":
            single[:], mean[:] = np.nan, np.nan
            state.update(next=0, budget=0.0)
            window.reset()

    window.figure.canvas.mpl_connect("key_press_event", on_key)
    animation = FuncAnimation(window.figure, step, interval=1000 / FRAMES_PER_SECOND, blit=True,
                              cache_frame_data=False)
    plt.show()
    return animation


if __name__ == "__main__":
    main()
