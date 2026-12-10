"""
The models of the live demo (main.py): load any of our models (dip line, PLS, SVR json files, or a neural net .keras
file) and estimate the moisture of many line spectra at once. The model inputs (shoulder spectrum, dry-referenced dip
spectrum, dips) are computed once per set of spectra and shared by all models (LineInputs).
"""
from pathlib import Path

import numpy as np

from models.dip_line.model import dip_depth
from models.pls import model as pls
from models.svr import model as svr

MODELS_FOLDER = Path(__file__).resolve().parent.parent / "models"
SAMPLES = ["D1", "L1", "D2", "L2"]          # the series the models are trained on
ALL_SAMPLES_TEST = "train_D1_L1_D2_L2"      # trained on all four (left-out steps held out)
DIP_CENTER_NM = 970


class LineInputs:
    """Model inputs of many line spectra (n, bands), each computed once when first asked for."""

    def __init__(self, reflectance, wavelengths, dry_reflectance):
        self.reflectance, self.wavelengths, self.dry = reflectance, wavelengths, dry_reflectance
        self.computed = {}

    def get(self, name):
        if name not in self.computed:
            self.computed[name] = self.calculate(name)
        return self.computed[name]

    def calculate(self, name):
        if name == "shoulder":          # 1 - R / shoulder curve at the 22 bands 933-997 nm
            return pls.shoulder_spectrum(self.reflectance, self.wavelengths)[0]
        if name == "dry_reference":     # -log10(R / R_dry) minus the straight line 930-1000 nm
            return pls.dip_spectrum(self.reflectance, self.dry, self.wavelengths)[0]
        if name == "shoulder_dip":
            return pls.shoulder_dip(self.reflectance, self.wavelengths)
        if name == "old_dip":           # 1 - R(970) / straight line 930-1000 nm (Demo 1)
            return dip_depth(self.reflectance, self.wavelengths)
        if name == "dry_dip":           # the dry-referenced dip spectrum at 970 nm
            x_wavelengths = pls.dip_spectrum(self.reflectance[:1], self.dry, self.wavelengths)[1]
            return self.get("dry_reference")[:, int(np.argmin(np.abs(x_wavelengths - DIP_CENTER_NM)))]
        raise ValueError(f"unknown input {name!r}")


def model_file(entry, conveyor_name, never_seen):
    """The file of a model entry. "{train}" in the file name becomes the training set: all four samples, or,
    with never_seen, the three samples without the one on the belt (if it is one of the four)."""
    test = ALL_SAMPLES_TEST
    if never_seen and conveyor_name in SAMPLES:
        test = "train_" + "_".join(sample for sample in SAMPLES if sample != conveyor_name)
    return MODELS_FOLDER / entry["file"].format(train=test)


def load(path, entry):
    """A loaded model: a dict with "input", "trained_on" and estimate(inputs: LineInputs) -> moisture (n,)."""
    if path.suffix == ".keras":
        return load_neural_net(path, entry)
    model = pls.load(path)
    input = model.get("input", "dry_reference")
    if model["model"] == "dip_line":
        feature = model["feature"]
        model["uses"] = "dry_reference" if feature == "dry_dip" else "none"
        model["estimate"] = lambda inputs: model["intercept"] + model["slope"] * inputs.get(feature)
    elif model["model"] == "pls":
        model["uses"] = input
        model["estimate"] = lambda inputs: (model["y_mean"] + (inputs.get(input) - np.array(model["x_mean"]))
                                            @ np.array(model["weights"]))
    elif model["model"] == "svr":
        model["uses"] = input
        model["estimate"] = lambda inputs: svr.estimate(model, inputs.get(input))
    else:
        raise ValueError(f"unknown model {model['model']!r} in {path}")
    return model


def load_neural_net(path, entry):
    """A neural net from a run folder in models/dnn: the .keras file and the run's scalers.pkl.
    Its input (shoulder or dry_reference) and training samples come from the entry in main.py."""
    import joblib
    import keras             # slow to import (TensorFlow): only when a neural net is first used

    scalers = joblib.load(path.parent.parent / "scalers.pkl")
    net = keras.models.load_model(path)
    input = entry["input"]

    def estimate(inputs):
        z = (inputs.get(input) - scalers["inputs"].mean_) / scalers["inputs"].scale_
        output = np.asarray(net(z.astype(np.float32), training=False))[:, 0]
        return output * scalers["outputs"].scale_[0] + scalers["outputs"].mean_[0]

    return {"model": "dnn", "input": input, "uses": input, "trained_on": entry["trained_on"], "estimate": estimate}
