"""
Live moisture demo: a moisture series (or a test material) moves under the camera on a belt, wettest first, like the
product in a dryer. The camera reads one line at a time; each line's spectrum -> model input -> moisture and wet/dry.
The estimate shown is of the last few lines together (their reflectance averaged first): a single line is noisy.

Everything is chosen in the window: the belt (series or material), which models are shown (tick boxes), speed,
averaging, what colours the belt (dip strength per pixel, or a model's moisture). Keys: space, r, arrows.
The belts come from data/demo/conveyor_<name>.npz (made once by scripts/make_demo_cache.py from the raw images).
Add or remove models in MODELS below.
"""
import sys
from pathlib import Path

REPO_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_FOLDER))   # so "helpers" and "models" can be imported

from PySide6 import QtGui, QtWidgets

from helpers.demo_window import DemoWindow
from models.dip_line.model import WET_THRESHOLD_PCT

CONVEYORS = ["D1", "L1", "D2", "L2", "B1", "banana", "glass"]   # data/demo/conveyor_<name>.npz
START_CONVEYOR = "D1"
AVERAGE_LINES = 20
LINES_PER_SECOND = 60

# The models that can be ticked in the window. file: relative to models/; "{train}" = the training set, filled in by
# the window: train_D1_L1_D2_L2, or with "only models that never saw this series" the other three samples.
# Neural nets: a .keras file in a run folder of models/dnn (with the run's scalers.pkl); say which input they were
# trained on (the run's data.yaml: shoulder_spectrum_* = shoulder, dip_spectrum_* = dry_reference) and on what.
MODELS = [
    {"label": "Dip line (shoulder dip)", "file": "dip_line/dip_line_shoulder_dip_{train}.json",
     "colour": "#f4d35e", "show": True},
    {"label": "PLS (shoulder)", "file": "pls/pls_shoulder_{train}.json", "colour": "#4ea8de", "show": True},
    {"label": "SVR (shoulder)", "file": "svr/svr_shoulder_{train}.json", "colour": "#c77dff"},
    {"label": "Neural net (shoulder)",
     "file": "dnn/DNN_fitted_dip_depth_50trials_2026-12-10_141115/models/trial_24.keras",
     "input": "shoulder", "trained_on": "D1, L1, D2, L2", "colour": "#7cfc9a", "show": True},
    {"label": "PLS (dry reference)", "file": "pls/pls_{train}.json", "colour": "#ee6c4d"},
    {"label": "SVR (dry reference)", "file": "svr/svr_{train}.json", "colour": "#ff99c8"},
    {"label": "Neural net (dry reference)",
     "file": "dnn/DNN_spectrum_dip_depth_TestL1_50trials_2026-12-10_153510/models/trial_14.keras",
     "input": "dry_reference", "trained_on": "D1, D2, L2", "colour": "#2ec4b6"},
    {"label": "Dip line 930/970/1000 (Demo 1)", "file": "dip_line/dip_line_old_dip_{train}.json", "colour": "#9a9a9a"},
]


def dark_palette(app):
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    for role, colour in [(QtGui.QPalette.Window, "#1c1f24"), (QtGui.QPalette.WindowText, "#e0e0e0"),
                         (QtGui.QPalette.Base, "#14161a"), (QtGui.QPalette.AlternateBase, "#24272d"),
                         (QtGui.QPalette.Text, "#e0e0e0"), (QtGui.QPalette.Button, "#2a2e35"),
                         (QtGui.QPalette.ButtonText, "#e0e0e0"), (QtGui.QPalette.Highlight, "#4ea8de"),
                         (QtGui.QPalette.ToolTipBase, "#2a2e35"), (QtGui.QPalette.ToolTipText, "#e0e0e0")]:
        palette.setColor(role, QtGui.QColor(colour))
    app.setPalette(palette)


def main():
    app = QtWidgets.QApplication(sys.argv)
    dark_palette(app)
    conveyor_files = {name: REPO_FOLDER / "data" / "demo" / f"conveyor_{name}.npz" for name in CONVEYORS
                      if (REPO_FOLDER / "data" / "demo" / f"conveyor_{name}.npz").exists()}
    window = DemoWindow(conveyor_files, MODELS, WET_THRESHOLD_PCT, START_CONVEYOR, AVERAGE_LINES, LINES_PER_SECOND)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
