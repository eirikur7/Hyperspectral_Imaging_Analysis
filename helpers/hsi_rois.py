"""
Read and save the ROIs (white reference box + material circle) in data/rois.json,
and turn them into masks that select those pixels from the image cube.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from helpers.hsi_loading import image_name

REPO_FOLDER = Path(__file__).resolve().parent.parent
ROIS_FILE = REPO_FOLDER / "data" / "rois.json"

# rois.json looks like this (pixel coordinates in the upright image, row = down, col = right):
# {"099": {"white_box": {"row0":, "row1":, "col0":, "col1":},
#          "material_circle": {"row":, "col":, "radius":}, ...}, "100": {...}}


def load_all_rois() -> dict:
    if not ROIS_FILE.exists():
        return {}
    return json.loads(ROIS_FILE.read_text())


def save_all_rois(all_rois: dict):
    sorted_rois = dict(sorted(all_rois.items()))
    ROIS_FILE.write_text(json.dumps(sorted_rois, indent=2))


def has_rois(image) -> bool:
    return image_name(image) in load_all_rois()


def load_rois(image):
    """The ROIs of one image as a dict, or None if it has none."""
    return load_all_rois().get(image_name(image))


def save_rois(image, white_box, material_circle, copied_from=None):
    """white_box = (row0, row1, col0, col1), material_circle = (row, col, radius)."""
    name = image_name(image)
    rois = {
        "image": name,
        "white_box": {"row0": int(white_box[0]), "row1": int(white_box[1]),
                      "col0": int(white_box[2]), "col1": int(white_box[3])},
        "material_circle": {"row": int(material_circle[0]), "col": int(material_circle[1]),
                            "radius": int(material_circle[2])},
        "coords": "pixels, displayed orientation (cube rotated 90 deg clockwise), row = down, col = right",
        "saved": datetime.now().isoformat(timespec="seconds"),
    }
    if copied_from:
        rois["copied_from"] = copied_from

    all_rois = load_all_rois()
    all_rois[name] = rois
    save_all_rois(all_rois)


def delete_rois(image) -> bool:
    """Remove the ROIs of one image. Returns True if it had any."""
    all_rois = load_all_rois()
    name = image_name(image)
    if name not in all_rois:
        return False
    del all_rois[name]
    save_all_rois(all_rois)
    return True


def white_box_and_circle(rois: dict):
    """The ROIs as two tuples: white_box = (row0, row1, col0, col1), circle = (row, col, radius)."""
    box = rois["white_box"]
    circle = rois["material_circle"]
    white_box = (box["row0"], box["row1"], box["col0"], box["col1"])
    material_circle = (circle["row"], circle["col"], circle["radius"])
    return white_box, material_circle


def white_box_mask(image_shape, white_box) -> np.ndarray:
    """True for pixels inside the white box. image_shape = (rows, columns)."""
    row0, row1, col0, col1 = white_box
    mask = np.zeros(image_shape, dtype=bool)
    mask[row0:row1, col0:col1] = True
    return mask


def material_circle_mask(image_shape, material_circle) -> np.ndarray:
    """True for pixels inside the material circle. image_shape = (rows, columns)."""
    center_row, center_col, radius = material_circle
    rows, cols = np.ogrid[:image_shape[0], :image_shape[1]]
    distance_squared = (rows - center_row) ** 2 + (cols - center_col) ** 2
    return distance_squared <= radius ** 2
