"""
Makes the csv files for the neural network (trained in the other repo): one row per image.
Choose which columns go in each csv at the bottom of the file. Run parse_dry_reference_dips.ipynb and scripts/parse_shoulder_dips.py first.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # so "helpers" can be imported
from helpers import capture_log, hsi_loading

PARSED_FOLDER = hsi_loading.REPO_FOLDER / "data" / "images_parsed"
OUTPUT_FOLDER = Path(__file__).resolve().parent

# Split 1, held-out steps: all shots of a step get the same split (shots of one step are near copies)
TEST_STEPS = {"D1": [2, 6], "L1": [1, 4, 9], "D2": [3, 8, 13, 18], "L2": [2, 7, 12, 17]}
VALIDATION_STEPS = {"D1": [4, 9], "L1": [6, 11], "D2": [5, 15], "L2": [4, 14]}

# Split 2, run 1 -> run 2: train on run 1 (validation steps as above), test on all of run 2
RUN_1 = ["D1", "L1"]
RUN_2 = ["D2", "L2"]

# Split 3, never-seen sample (as models/experiments.py train_D1_D2_L2): train on three samples (validation steps as
# above), test on all of the fourth
TEST_SAMPLE = "L1"

# Always in every csv (the network config chooses which columns are inputs and output)
INFO_COLUMNS = ["image", "series", "step"]
OUTPUT_COLUMN = "moisture_wb_pct"


# Data: one table with every column that can be chosen, one row per image
log = capture_log.load_capture_log()
ratio_fit = pd.read_csv(PARSED_FOLDER / "dry_reference_dip_ratio_fit.csv", dtype={"image": str})
absorbance_spectrum = pd.read_csv(PARSED_FOLDER / "dry_reference_dip_absorbance_spectrum.csv", dtype={"image": str})

ratio_fit = ratio_fit.rename(columns={"dip": "dip_ratio_fit", "dip_position_nm": "dip_ratio_fit_position_nm"})
absorbance_spectrum = absorbance_spectrum.drop(columns="saturated")

table = log.merge(ratio_fit, on="image").merge(absorbance_spectrum, on="image")

# Only usable, unsaturated images
table = table[table["usable"] & ~table["saturated"]]
table["step"] = table["step"].astype(int)

# Shoulder dips (no dry reference, works live): own saturation check, the shoulders 850-950 nm must also be unsaturated
shoulder_dips = pd.read_csv(PARSED_FOLDER / "shoulder_spectrum_split_steps_all.csv", dtype={"image": str})
shoulder_dips = shoulder_dips[~shoulder_dips["saturated"]]
shoulder_dips = shoulder_dips[["image", "shoulder_dip"] + [column for column in shoulder_dips.columns if column.startswith("dip_")]]
old_dip_columns = [column for column in table.columns if column.startswith("dip_")]   # same names: the shoulder ones replace them
shoulder_table = table.drop(columns=["saturated"] + old_dip_columns).merge(shoulder_dips, on="image")

# Column groups to choose from
DIP_SPECTRUM = [column for column in absorbance_spectrum.columns if column.startswith("dip_")]
DIP_SPECTRUM = DIP_SPECTRUM[1:-1]    # leave out the two end bands: always 0 (the straight line goes through them)
SHOULDER_SPECTRUM = [column for column in shoulder_dips.columns if column.startswith("dip_")]


def split_by_steps(series, step):
    if step in TEST_STEPS.get(series, []):
        return "test"
    if step in VALIDATION_STEPS.get(series, []):
        return "validation"
    return "train"


def split_by_run(series, step):
    if series in RUN_2:
        return "test"
    if step in VALIDATION_STEPS.get(series, []):
        return "validation"
    return "train"


def split_by_test_sample(series, step):
    if series == TEST_SAMPLE:
        return "test"
    if step in VALIDATION_STEPS.get(series, []):
        return "validation"
    return "train"


def write_dataset(file_name, input_columns, split_function, source=None):
    source = table if source is None else source    # the table the rows come from
    dataset = source[INFO_COLUMNS + input_columns + [OUTPUT_COLUMN]].copy()
    dataset["split"] = [split_function(series, step) for series, step in zip(dataset["series"], dataset["step"])]

    dataset.to_csv(OUTPUT_FOLDER / file_name, index=False)
    counts = dataset["split"].value_counts()
    print(f"{file_name}: {len(dataset)} rows ({', '.join(f'{name} {count}' for name, count in counts.items())})")


# Choose the csv files here: file name, input columns, split
write_dataset("dip_spectrum_split_steps.csv", DIP_SPECTRUM, split_by_steps)
write_dataset("dip_spectrum_split_run.csv", DIP_SPECTRUM, split_by_run)
write_dataset("dip_ratio_fit_split_steps.csv", ["dip_ratio_fit"], split_by_steps)
write_dataset("dip_ratio_fit_split_run.csv", ["dip_ratio_fit"], split_by_run)
write_dataset("shoulder_dip_split_steps.csv", ["shoulder_dip"], split_by_steps, shoulder_table)
write_dataset("shoulder_dip_split_run.csv", ["shoulder_dip"], split_by_run, shoulder_table)
write_dataset("shoulder_spectrum_split_steps.csv", SHOULDER_SPECTRUM, split_by_steps, shoulder_table)
write_dataset("shoulder_spectrum_split_run.csv", SHOULDER_SPECTRUM, split_by_run, shoulder_table)
write_dataset("dip_spectrum_train_D1_D2_L2.csv", DIP_SPECTRUM, split_by_test_sample)
write_dataset("shoulder_spectrum_train_D1_D2_L2.csv", SHOULDER_SPECTRUM, split_by_test_sample, shoulder_table)
