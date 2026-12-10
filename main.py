"""
Live moisture pipeline: a moisture series moves under the camera on a belt, wettest first, like the product in a dryer.
The camera reads one line at a time. For every line: spectrum -> model input -> moisture (%) and wet/dry -> show.
The estimate shown is of the last AVERAGE_LINES lines together (their reflectance averaged first): a single line is noisy.

The belt comes from data/demo/conveyor_<series>.npz (made once by scripts/make_demo_cache.py from the raw images),
so no raw image is loaded here. The model runs live on every line.
Switch model: change MODEL_FILE (a pls or svr json; the json says whether it needs the dry reference).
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

CONVEYOR_FILE = REPO_FOLDER / "data" / "demo" / "conveyor_D1.npz"
MODEL_FILE = REPO_FOLDER / "models" / "pls" / "pls_shoulder_train_L1_D2_L2.json"   # trained without D1
AVERAGE_LINES = 15        # estimate from the last 15 lines together
LINES_PER_SECOND = 20     # belt speed
FRAMES_PER_SECOND = 12    # screen updates; lower = lighter


def estimate(model, x):
    """Moisture from model inputs x (n, bands)."""
    if model["model"] == "pls":
        return model["y_mean"] + (x - np.array(model["x_mean"])) @ np.array(model["weights"])
    if model["model"] == "svr":
        return svr.estimate(model, x)
    raise ValueError(f"unknown model {model['model']!r}")


def main():
    conveyor = dict(np.load(CONVEYOR_FILE))
    model = pls.load(MODEL_FILE)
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
    state = {"next": 0, "paused": False, "budget": 0.0}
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

        # The pipeline, line by line: single line, and the last AVERAGE_LINES lines together
        for line in range(first, last + 1):
            single[line] = estimate(model, model_input(reflectance[line:line + 1]))[0]
            averaged = reflectance[max(0, line - AVERAGE_LINES + 1):line + 1].mean(axis=0, keepdims=True)
            x = model_input(averaged)
            mean[line] = estimate(model, x)[0]
        state["next"] = last + 1

        image = conveyor["image_of_line"][last]
        image_text = (f"{conveyor['series']}, image {conveyor['images'][image]} (step {conveyor['steps'][image]})    "
                      f"true moisture {conveyor['true_moisture'][last]:.1f} %")
        return window.show(first, last, image_text, single, mean, x[0])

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
