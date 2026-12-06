"""
Split the material circle of one image into its scan lines, like a line camera above a conveyor.
The Specim IQ records one line at a time; in the upright image these lines are vertical (columns),
recorded from right to left.
"""
import numpy as np

from helpers import hsi_loading, hsi_rois
from helpers.hsi_loading import SENSOR_MAX_VALUE


def circle_lines(image, min_line_fill=0.5):
    """Mean reflectance of the circle pixels in each vertical line, in recording order (right to left).
    Lines with fewer circle pixels than min_line_fill x the longest line are skipped (the circle edges).

    Returns a dict with:
      columns       (n,) column number of each line in the upright image
      reflectance   (n, bands) mean reflectance of the line's circle pixels
      pixel_count   (n,) number of circle pixels in each line
      wavelengths   (bands,)
    """
    cube = hsi_loading.load_cube(image)
    dark = hsi_loading.load_dark(image)
    wavelengths = hsi_loading.load_wavelengths(image)
    white_box, material_circle = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))

    image_shape = cube.shape[:2]
    white_mask = hsi_rois.white_box_mask(image_shape, white_box)
    circle_mask = hsi_rois.material_circle_mask(image_shape, material_circle)

    # White reference: one value per band, the mean of the white box (dark removed)
    white_counts = (cube[white_mask].astype(np.float32) - dark[white_mask]).mean(axis=0)

    # Columns that cross the circle, from right to left (the order the camera recorded them)
    pixel_count = circle_mask.sum(axis=0)
    columns = [column for column in range(image_shape[1] - 1, -1, -1)
               if pixel_count[column] >= min_line_fill * pixel_count.max()]

    line_reflectance = []
    for column in columns:
        in_circle = circle_mask[:, column]
        pixels = cube[in_circle, column].astype(np.float32)              # (pixels, bands)
        reflectance = (pixels - dark[in_circle, column]) / white_counts
        reflectance[pixels >= SENSOR_MAX_VALUE] = np.nan                  # saturated: real value unknown
        line_reflectance.append(np.nanmean(reflectance, axis=0))

    return {
        "columns": np.array(columns),
        "reflectance": np.array(line_reflectance),
        "pixel_count": pixel_count[columns],
        "wavelengths": wavelengths,
    }
