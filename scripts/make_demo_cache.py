"""
Make the conveyor of the live demo (main.py): one moisture series, up to SHOTS_PER_STEP images per step, wettest first,
cut into its scan lines. Reads the raw images once and saves everything main.py needs in one small file,
so the demo itself never loads a raw image (data/demo/conveyor_<series>.npz, a few MB, kept in git).

Per scan line (in conveyor order): the reflectance spectrum (mean of the line's circle pixels, as
helpers/hsi_lines.py), the true moisture and the image it comes from. Plus a colour strip of the circles
for the picture, and the series' dry reference spectrum (for models trained on the dry_reference input).

Needs the raw images: data/images_raw/<image>/ or data/images_raw/zipped/<image>.zip (unzipped to a temp folder).
Run from the repo folder: python scripts/make_demo_cache.py
"""
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" and "models" can be imported
from helpers import capture_log, hsi_lines, hsi_loading, hsi_rois

SERIES = "D1"           # the sample on the conveyor
SHOTS_PER_STEP = 2      # images per step (fewer where fewer are usable for both inputs)
MIN_LINE_FILL = 0.8     # skip the circle edges: lines shorter than 80 % of the longest (noisy, partly over the rim)
DRY_STEP = 0

REPO_FOLDER = hsi_loading.REPO_FOLDER
DATASETS = [REPO_FOLDER / "data" / "dnn_dataset" / "dip_spectrum_split_steps.csv",       # usable, unsaturated
            REPO_FOLDER / "data" / "dnn_dataset" / "shoulder_spectrum_split_steps.csv"]  # shoulders unsaturated
SPECTRA_FILE = REPO_FOLDER / "data" / "images_parsed" / "spectra.csv"
OUTPUT_FILE = REPO_FOLDER / "data" / "demo" / f"conveyor_{SERIES}.npz"


def conveyor_images():
    """Up to SHOTS_PER_STEP images per step that both inputs can use, wettest (highest step) first."""
    tables = [pd.read_csv(file, dtype={"image": str}) for file in DATASETS]
    rows = tables[0][(tables[0]["series"] == SERIES) & tables[0]["image"].isin(tables[1]["image"])]
    chosen = rows.sort_values("image").groupby("step").head(SHOTS_PER_STEP)
    return chosen.sort_values(["step", "image"], ascending=[False, True])


def dry_reference():
    """Mean whole-circle spectrum of the series' usable, unsaturated dry shots (as make_dip_spectrum_all.py)."""
    spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
    reflectance = spectra.pivot(index="image", columns="wavelength_nm", values="reflectance_mean")
    dry_images = pd.read_csv(DATASETS[0], dtype={"image": str}).query("series == @SERIES and step == @DRY_STEP")["image"]
    return reflectance.loc[dry_images].mean().values


def unpack(image, temp_folder):
    """Make the raw image loadable: point the loader at data/images_raw or at an unzipped copy."""
    if (REPO_FOLDER / "data" / "images_raw" / image / "capture").exists():
        hsi_loading.RAW_IMAGES_FOLDER = REPO_FOLDER / "data" / "images_raw"
        return
    with zipfile.ZipFile(REPO_FOLDER / "data" / "images_raw" / "zipped" / f"{image}.zip") as archive:
        archive.extractall(temp_folder, [name for name in archive.namelist() if name.startswith(f"{image}/capture/")])
    hsi_loading.RAW_IMAGES_FOLDER = Path(temp_folder)


def main():
    images = conveyor_images()
    radius = max(hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))[1][2] for image in images["image"])
    height = 2 * radius + 1          # strip height: the biggest circle

    reflectance, strip, mask, image_of_line, true_moisture = [], [], [], [], []
    for number, row in enumerate(images.itertuples()):
        with tempfile.TemporaryDirectory() as temp_folder:
            unpack(row.image, temp_folder)
            lines = hsi_lines.circle_lines(row.image, MIN_LINE_FILL)
            picture = hsi_loading.make_rgb_picture(row.image)
        _, material_circle = hsi_rois.white_box_and_circle(hsi_rois.load_rois(row.image))
        center_row = material_circle[0]
        circle = hsi_rois.material_circle_mask(picture.shape[:2], material_circle)

        # Rows of the strip: centred on the circle, padded with black outside the picture
        rows = np.arange(center_row - radius, center_row + radius + 1)
        inside = (rows >= 0) & (rows < picture.shape[0])
        part = np.zeros((height, len(lines["columns"]), 3), np.uint8)
        part_mask = np.zeros((height, len(lines["columns"])), bool)
        part[inside] = (255 * picture[rows[inside]][:, lines["columns"]]).astype(np.uint8)
        part_mask[inside] = circle[rows[inside]][:, lines["columns"]]

        reflectance.append(lines["reflectance"].astype(np.float32))
        strip.append(part)
        mask.append(part_mask)
        image_of_line.append(np.full(len(lines["columns"]), number))
        true_moisture.append(np.full(len(lines["columns"]), row.moisture_wb_pct))
        print(f"{row.image}  step {row.step:>2}  {row.moisture_wb_pct:5.1f} %  {len(lines['columns'])} lines", flush=True)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        series=SERIES,
        images=np.array(list(images["image"]), dtype="U8"),
        steps=np.array(images["step"], dtype=int),
        reflectance=np.concatenate(reflectance),              # (lines, bands)
        wavelengths=lines["wavelengths"],
        dry_reflectance=dry_reference(),                       # (bands,)
        strip=np.concatenate(strip, axis=1),                   # (rows, lines, 3) colour picture, uint8
        mask=np.concatenate(mask, axis=1),                     # (rows, lines) True on the material
        image_of_line=np.concatenate(image_of_line),
        true_moisture=np.concatenate(true_moisture),
    )
    print(f"saved {sum(len(r) for r in reflectance)} lines of {len(images)} images to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
