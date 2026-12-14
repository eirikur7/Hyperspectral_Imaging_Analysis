"""
Live moisture demo: a moisture series (or a test material) moves under the camera on a belt, wettest first, like the
product in a dryer. The camera reads one line at a time; each line's spectrum -> model input -> moisture and wet/dry.
The estimate shown is of the last few lines together (their reflectance averaged first): a single line is noisy.

Everything is chosen in the window: the belt (series or material), which models are shown (tick boxes), speed,
averaging, what colours the belt (dip strength per line, or a model's moisture). Keys: space, r, arrows.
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

CONVEYORS = ["D1", "L1", "D2", "L2", "B1",                       # data/demo/conveyor_<name>.npz
             "banana_flesh", "banana_peel", "glass_179_circle", "glass_180_clear", "glass_180_steamed",
             "glass_181_clear", "glass_181_glare", "glass_181_steamed"]
START_CONVEYOR = "D1"
AVERAGE_LINES = 20
LINES_PER_SECOND = 60

# The models that can be ticked in the window. Each has two files (relative to models/): one trained on the shoulder
# dip spectrum (no dry reference) and one on the dry-referenced dip spectrum; the "Dry reference" box picks which.
#   held-out steps: trained on all four samples, some steps of each held out (train_D1_L1_D2_L2)
#   never saw L1:   trained on D1, D2, L2 only (train_D1_D2_L2)
# Neural nets: a .keras file in a run folder of models/dnn (with the run's scalers.pkl).
DNN = "dnn/{}/models/{}.keras"
MODELS = [
    {"label": "PLS · held-out steps", "trained_on": "D1, L1, D2, L2", "colour": "#4ea8de", "show": True,
     "shoulder": "pls/pls_shoulder_train_D1_L1_D2_L2.json", "dry_reference": "pls/pls_train_D1_L1_D2_L2.json"},
    {"label": "SVR · held-out steps", "trained_on": "D1, L1, D2, L2", "colour": "#c77dff", "show": True,
     "shoulder": "svr/svr_shoulder_train_D1_L1_D2_L2.json", "dry_reference": "svr/svr_train_D1_L1_D2_L2.json"},
    {"label": "Neural net · held-out steps", "trained_on": "D1, L1, D2, L2", "colour": "#7cfc9a", "show": True,
     "shoulder": DNN.format("DNN_fitted_dip_depth_50trials_2026-12-10_141115", "trial_24"),
     "dry_reference": DNN.format("DNN_dip_depth_50trials_2026-12-09_170526", "trial_50")},
    {"label": "PLS · never saw L1", "trained_on": "D1, D2, L2", "colour": "#f4d35e",
     "shoulder": "pls/pls_shoulder_train_D1_D2_L2.json", "dry_reference": "pls/pls_train_D1_D2_L2.json"},
    {"label": "SVR · never saw L1", "trained_on": "D1, D2, L2", "colour": "#ee6c4d",
     "shoulder": "svr/svr_shoulder_train_D1_D2_L2.json", "dry_reference": "svr/svr_train_D1_D2_L2.json"},
    {"label": "Neural net · never saw L1", "trained_on": "D1, D2, L2", "colour": "#ff99c8",
     "shoulder": DNN.format("DNN_spectrum_shoulder_TestL1_50trials_2026-12-10_161556", "trial_39"),
     "dry_reference": DNN.format("DNN_spectrum_dip_depth_TestL1_50trials_2026-12-10_153510", "trial_47")},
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
