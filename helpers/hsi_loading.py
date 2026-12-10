"""
Load Specim IQ captures from data/images_raw/: the image cube, the dark reference,
wavelengths, integration time and a simple colour picture for viewing.
"""
from pathlib import Path

import numpy as np

REPO_FOLDER = Path(__file__).resolve().parent.parent
RAW_IMAGES_FOLDER = REPO_FOLDER / "data" / "images_raw"

SENSOR_MAX_VALUE = 4095    # 12-bit sensor: a pixel at 4095 is saturated (the real value was higher)

# ENVI header "data type" number -> numpy type
ENVI_DATA_TYPES = {1: "u1", 2: "<i2", 3: "<i4", 4: "<f4", 5: "<f8", 12: "<u2"}


def image_name(image) -> str:
    """Images are named with three digits: 99, "99" and "099" all become "099"."""
    return f"{int(image):03d}"


def capture_folder(image) -> Path:
    name = image_name(image)
    return RAW_IMAGES_FOLDER / name / "capture"


def list_raw_images() -> list[str]:
    """Names of all images in data/images_raw/ that have a cube."""
    names = []
    for folder in sorted(RAW_IMAGES_FOLDER.iterdir()):
        if (folder / "capture" / f"{folder.name}.hdr").exists():
            names.append(folder.name)
    return names


def read_header(header_file: Path) -> dict:
    """Read an ENVI .hdr file into a dict. Values in {curly braces} become lists of strings."""
    header = {}
    text = header_file.read_text()
    # Join lines inside { } so every "key = value" is on one line
    joined = ""
    inside_braces = False
    for char in text:
        if char == "{":
            inside_braces = True
        if char == "}":
            inside_braces = False
        joined += " " if (char == "\n" and inside_braces) else char

    for line in joined.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        if value.startswith("{"):
            value = [item.strip() for item in value.strip("{}").split(",") if item.strip()]
        header[key] = value
    return header


def read_envi_file(header_file: Path) -> np.ndarray:
    """Read the data file that belongs to an ENVI header.
    Specim IQ stores lines one after another, each line as (bands, samples) = "BIL" layout.
    Returns the array with shape (lines, samples, bands), not yet rotated."""
    header = read_header(header_file)
    lines = int(header["lines"])
    samples = int(header["samples"])
    bands = int(header["bands"])
    data_type = ENVI_DATA_TYPES[int(header["data type"])]

    # The data file has the same name, with .raw (camera data) or .dat (camera results)
    data_file = header_file.with_suffix(".raw")
    if not data_file.exists():
        data_file = header_file.with_suffix(".dat")

    data = np.fromfile(data_file, dtype=data_type)
    data = data.reshape(lines, bands, samples)
    data = data.transpose(0, 2, 1)   # -> (lines, samples, bands)
    return data


def rotate_to_upright(array: np.ndarray) -> np.ndarray:
    """The camera stores the image rotated. Turn it 90 degrees clockwise so up is up.
    All ROI coordinates in data/rois.json are in this upright orientation."""
    return np.rot90(array, k=-1, axes=(0, 1))


def load_wavelengths(image) -> np.ndarray:
    """Wavelength (nm) of each of the 204 bands."""
    header = read_header(capture_folder(image) / f"{image_name(image)}.hdr")
    return np.array([float(w) for w in header["wavelength"]])


def load_integration_time_ms(image) -> float:
    """Integration time (exposure time per line) in milliseconds, from the camera header."""
    header = read_header(capture_folder(image) / f"{image_name(image)}.hdr")
    return float(header["tint"])


def load_cube(image) -> np.ndarray:
    """The raw image cube: shape (rows, columns, bands), raw sensor counts 0..4095, upright."""
    cube = read_envi_file(capture_folder(image) / f"{image_name(image)}.hdr")
    return rotate_to_upright(cube)


def load_dark(image) -> np.ndarray:
    """The dark reference (sensor signal with the shutter closed), same shape as the cube.
    The camera records one dark line per image; it is repeated over all lines."""
    dark_line = read_envi_file(capture_folder(image) / f"DARKREF_{image_name(image)}.hdr")
    dark_line = dark_line.astype(np.float32).mean(axis=0)   # (samples, bands)

    # Repeat the dark line for every line of the image, then rotate like the cube
    number_of_lines = int(read_header(capture_folder(image) / f"{image_name(image)}.hdr")["lines"])
    dark = np.repeat(dark_line[np.newaxis, :, :], number_of_lines, axis=0)
    return rotate_to_upright(dark)


def make_rgb_picture(image, red_nm=640, green_nm=550, blue_nm=460, cube=None) -> np.ndarray:
    """A colour picture (rows, columns, 3) with values 0..1, made from three bands of the cube.
    Only for looking at the image, not for analysis. cube: the already loaded cube (saves loading it again)."""
    if cube is None:
        cube = load_cube(image)
    wavelengths = load_wavelengths(image)

    channels = []
    for wanted_nm in (red_nm, green_nm, blue_nm):
        band = np.argmin(np.abs(wavelengths - wanted_nm))
        channel = cube[:, :, band].astype(np.float32)
        # Stretch the brightness so the picture is not too dark
        low, high = np.percentile(channel, [1, 99.5])
        channel = np.clip((channel - low) / max(high - low, 1), 0, 1)
        channels.append(channel)

    picture = np.stack(channels, axis=-1)
    return picture ** 0.7   # brighten the dark parts a little
