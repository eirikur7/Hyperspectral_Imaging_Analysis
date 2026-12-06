"""
Read the capture log (data/images_meta/capture_log_clean.csv): one row per image with
its series, step, shot, integration time, weight and moisture.
"""
from pathlib import Path

import pandas as pd

from helpers.hsi_loading import image_name

REPO_FOLDER = Path(__file__).resolve().parent.parent
CAPTURE_LOG_FILE = REPO_FOLDER / "data" / "images_meta" / "capture_log_clean.csv"


def load_capture_log() -> pd.DataFrame:
    # Read "image" as text so "099" stays "099" (and does not become 99)
    return pd.read_csv(CAPTURE_LOG_FILE, dtype={"image": str, "series": str})


def image_info(image) -> pd.Series:
    """The capture log row of one image."""
    log = load_capture_log()
    row = log[log["image"] == image_name(image)]
    if row.empty:
        raise ValueError(f"image {image} is not in the capture log")
    return row.iloc[0]


def images_in_step(series: str, step: int) -> list[str]:
    """All images (shots) taken in one step of a series, e.g. images_in_step("D1", 3)."""
    log = load_capture_log()
    rows = log[(log["series"] == series) & (log["step"] == step)]
    return list(rows["image"])


def images_in_series(series: str) -> list[str]:
    log = load_capture_log()
    return list(log[log["series"] == series]["image"])
