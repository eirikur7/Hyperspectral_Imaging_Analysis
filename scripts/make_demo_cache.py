"""
Make the conveyors of the live demo (main.py): one file per series or test material, data/demo/conveyor_<name>.npz.
Reads the raw images once; the demo itself never loads a raw image. A series runs wettest step first.

Per scan line (in conveyor order): the reflectance spectrum (mean of the line's material pixels), its true moisture and
the item (image or test area) it comes from. Plus, for the picture: a colour strip of the material and a dip-strength
strip (the shoulder dip of every pixel, lightly smoothed). Plus the dry reference spectrum (for dry_reference models).

Needs the raw images: data/images_raw/<image>/ or data/images_raw/zipped/<image>.zip (unzipped to a temp folder).
Run from the repo folder: python scripts/make_demo_cache.py            (all conveyors)
                          python scripts/make_demo_cache.py D1 banana_peel  (only these)
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" and "models" can be imported
from helpers import capture_log, hsi_loading, hsi_rois
from helpers.hsi_loading import SENSOR_MAX_VALUE
from models.pls import model as pls

SERIES = ["D1", "L1", "D2", "L2", "B1"]
SHOTS_PER_STEP = 2      # images per step on the belt (fewer where fewer are usable)
MIN_LINE_FILL = 0.5     # skip the circle edges: lines shorter than half the longest
DRY_STEP = 0
DIP_SMOOTHING_PIXELS = 2.0    # the per-pixel dip is noisy (~0.01): Gaussian smoothing with this width

# Test materials: (image, area in data/rois_test_areas.json or "circle", true moisture or None = from the log)
BANANA_FLESH_PCT, BANANA_PEEL_PCT = 75.0, 90.0     # literature values (see report.md, banana and glass)
# One belt per image: different shots of different things are not one belt.
# dry_series L1: no dry banana ("compared with dry fish meal"); the glass shots are L1 step 12.
MATERIALS = {
    "banana_flesh": {"items": [("086", "banana_flesh", BANANA_FLESH_PCT)], "dry_series": "L1"},
    "banana_peel": {"items": [("086", "banana_peel", BANANA_PEEL_PCT)], "dry_series": "L1"},
    "glass_179_circle": {"items": [("179", "circle", None)], "dry_series": "L1"},
    "glass_180_clear": {"items": [("180", "clear_glass", None)], "dry_series": "L1"},
    "glass_180_steamed": {"items": [("180", "steamed_glass", None)], "dry_series": "L1"},
    "glass_181_clear": {"items": [("181", "clear_glass", None)], "dry_series": "L1"},
    "glass_181_glare": {"items": [("181", "glass_with_glare", None)], "dry_series": "L1"},
    "glass_181_steamed": {"items": [("181", "steamed_glass", None)], "dry_series": "L1"},
}

REPO_FOLDER = hsi_loading.REPO_FOLDER
SPECTRA_FILE = REPO_FOLDER / "data" / "images_parsed" / "spectra_all.csv"
SHOULDER_FILE = REPO_FOLDER / "data" / "images_parsed" / "shoulder_spectrum_split_steps_all.csv"
DIP_FILE = REPO_FOLDER / "data" / "images_parsed" / "dip_spectrum_split_steps_all.csv"
TEST_AREAS_FILE = REPO_FOLDER / "data" / "rois_test_areas.json"
OUTPUT_FOLDER = REPO_FOLDER / "data" / "demo"


def series_items(series):
    """(image, "circle", moisture) for up to SHOTS_PER_STEP usable shots per step whose shoulders and dip
    bands are unsaturated (usable by every model), wettest (highest step) first."""
    table = pd.read_csv(SHOULDER_FILE, dtype={"image": str, "source_image": str})
    rows = table[(table["series"] == series) & (table["image"] == table["source_image"])
                 & (table["usable"] == True) & (table["saturated"] == False)]     # noqa: E712 (column of bools)
    chosen = rows.sort_values("image").groupby("step").head(SHOTS_PER_STEP)
    chosen = chosen.sort_values(["step", "image"], ascending=[False, True])
    return [(row.image, "circle", row.moisture_wb_pct) for row in chosen.itertuples()]


def dry_reference(series):
    """Mean circle spectrum of the series' usable, unsaturated dry shots (as make_dip_spectrum_all.py)."""
    spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
    reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
    table = pd.read_csv(DIP_FILE, dtype={"image": str, "source_image": str})
    dry = table[(table["series"] == series) & (table["step"] == DRY_STEP) & (table["image"] == table["source_image"])
                & (table["usable"] == True) & (table["saturated"] == False)]     # noqa: E712
    return reflectance.loc[dry["image"]].mean().values


def item_label(image, area, log):
    if area != "circle":
        return f"image {image}, {area.replace('_', ' ')}"
    row = log.loc[image]
    return f"image {image} (step {row['step']})"


def unpack(image, temp_folder):
    """Make the raw image loadable: point the loader at data/images_raw or at an unzipped copy."""
    if (REPO_FOLDER / "data" / "images_raw" / image / "capture").exists():
        hsi_loading.RAW_IMAGES_FOLDER = REPO_FOLDER / "data" / "images_raw"
        return
    with zipfile.ZipFile(REPO_FOLDER / "data" / "images_raw" / "zipped" / f"{image}.zip") as archive:
        archive.extractall(temp_folder, [name for name in archive.namelist() if name.startswith(f"{image}/capture/")])
    hsi_loading.RAW_IMAGES_FOLDER = Path(temp_folder)


def area_mask(image, area, image_shape):
    """True on the material: the image's circle, or a test area box."""
    if area == "circle":
        _, circle = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))
        return hsi_rois.material_circle_mask(image_shape, circle)
    box = json.loads(TEST_AREAS_FILE.read_text())[image][area]
    mask = np.zeros(image_shape, bool)
    mask[box["row0"]:box["row1"], box["col0"]:box["col1"]] = True
    return mask


def smooth_inside(values, inside, width):
    """Gaussian smoothing that only uses pixels inside the mask (NaN outside)."""
    filled = gaussian_filter(np.where(inside, values, 0.0), width)
    weight = gaussian_filter(inside.astype(float), width)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(inside, filled / weight, np.nan)


def read_item(image, area):
    """Everything the belt needs from one image area: line spectra, columns, picture, mask, dip map."""
    cube = hsi_loading.load_cube(image)
    dark = hsi_loading.load_dark(image)
    wavelengths = hsi_loading.load_wavelengths(image)
    white_box, _ = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))
    image_shape = cube.shape[:2]
    white_mask = hsi_rois.white_box_mask(image_shape, white_box)
    mask = area_mask(image, area, image_shape)

    # White reference: one value per band, the mean of the white box (dark removed)
    white_counts = (cube[white_mask].astype(np.float32) - dark[white_mask]).mean(axis=0)

    # Reflectance of every material pixel, inside the bounding box of the area (saturated pixels NaN)
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    raw = cube[top:bottom, left:right].astype(np.float32)
    reflectance = (raw - dark[top:bottom, left:right]) / white_counts
    reflectance[raw >= SENSOR_MAX_VALUE] = np.nan
    inside = mask[top:bottom, left:right]
    reflectance[~inside] = np.nan

    # Scan lines: columns, recorded right to left; the short edge lines of a circle are skipped
    pixel_count = inside.sum(axis=0)
    keep = [column for column in range(right - left - 1, -1, -1) if pixel_count[column] >= MIN_LINE_FILL * pixel_count.max()]
    with np.errstate(invalid="ignore"):
        line_reflectance = np.array([np.nanmean(reflectance[:, column][inside[:, column]], axis=0) for column in keep])

    # Dip strength of every pixel (shoulder dip), smoothed a little
    flat = reflectance.reshape(-1, reflectance.shape[2])
    dip = np.full(len(flat), np.nan)
    usable = inside.ravel() & np.isfinite(flat).all(axis=1)
    dip[usable] = pls.shoulder_dip(flat[usable], wavelengths)
    dip = smooth_inside(dip.reshape(inside.shape), inside & np.isfinite(dip.reshape(inside.shape)), DIP_SMOOTHING_PIXELS)

    dip_full = np.full(image_shape, np.nan)
    dip_full[top:bottom, left:right] = dip
    return {"wavelengths": wavelengths, "line_reflectance": line_reflectance, "columns": np.array(keep) + left,
            "picture": hsi_loading.make_rgb_picture(image, cube=cube), "mask": mask, "dip": dip_full,
            "center_row": (top + bottom) // 2, "height": bottom - top}


def take_rows(array, center_row, half, columns, fill):
    """Rows center_row-half..center_row+half of the chosen columns, padded with fill outside the picture."""
    rows = np.arange(center_row - half, center_row + half + 1)
    inside = (rows >= 0) & (rows < array.shape[0])
    part = np.full((len(rows), len(columns)) + array.shape[2:], fill, dtype=array.dtype)
    part[inside] = array[rows[inside]][:, columns]
    return part


def build(name):
    log = capture_log.load_capture_log().set_index("image")
    if name in SERIES:
        items, dry_series, kind = series_items(name), name, "series"
    else:
        items, dry_series, kind = MATERIALS[name]["items"], MATERIALS[name]["dry_series"], "material"
    items = [(image, area, log.loc[image, "moisture_wb_pct"] if truth is None else truth)
             for image, area, truth in items]

    results = []
    for image, area, truth in items:
        with tempfile.TemporaryDirectory() as temp_folder:
            unpack(image, temp_folder)
            result = read_item(image, area)
        results.append(result)
        print(f"  {name}: {image} {area:<16} {truth:5.1f} %  {len(result['columns'])} lines", flush=True)

    half = max(result["height"] for result in results) // 2 + 2      # strip height: the tallest area
    reflectance, strip, mask, dip, item_of_line, true_moisture = [], [], [], [], [], []
    for number, (result, (image, area, truth)) in enumerate(zip(results, items)):
        columns = result["columns"]
        picture = (255 * result["picture"]).astype(np.uint8)
        strip.append(take_rows(picture, result["center_row"], half, columns, 0))
        mask.append(take_rows(result["mask"], result["center_row"], half, columns, False))
        dip.append(take_rows(result["dip"], result["center_row"], half, columns, np.nan).astype(np.float16))
        reflectance.append(result["line_reflectance"].astype(np.float32))
        item_of_line.append(np.full(len(columns), number))
        true_moisture.append(np.full(len(columns), truth))

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    output_file = OUTPUT_FOLDER / f"conveyor_{name}.npz"
    np.savez_compressed(
        output_file,
        name=name,
        kind=kind,                                              # "series" or "material"
        dry_series=dry_series,                                  # whose dry shots make the dry reference
        labels=np.array([item_label(image, area, log) for image, area, _ in items]),
        reflectance=np.concatenate(reflectance),                # (lines, bands)
        wavelengths=results[0]["wavelengths"],
        dry_reflectance=dry_reference(dry_series),              # (bands,)
        strip=np.concatenate(strip, axis=1),                    # (rows, lines, 3) colour picture, uint8
        mask=np.concatenate(mask, axis=1),                      # (rows, lines) True on the material
        dip=np.concatenate(dip, axis=1),                        # (rows, lines) shoulder dip per pixel, NaN off material
        item_of_line=np.concatenate(item_of_line),
        true_moisture=np.concatenate(true_moisture),
    )
    print(f"saved {sum(len(r) for r in reflectance)} lines of {len(items)} items to {output_file}")


def main():
    names = sys.argv[1:] or SERIES + list(MATERIALS)
    for name in names:
        build(name)


if __name__ == "__main__":
    main()
