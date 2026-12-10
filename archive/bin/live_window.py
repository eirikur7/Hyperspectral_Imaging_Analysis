"""
The window of the live pipeline (main.py): the camera picture with the line being read, the line's spectrum,
and the estimated moisture of every line so far. Type an image number in the box to run another image.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from matplotlib.widgets import TextBox

from helpers import hsi_loading, hsi_rois

MOISTURE_AXIS = (0, 90)          # % moisture, y axis and colour scale
SPECTRUM_RANGE_NM = (900, 1005)  # part of the spectrum that is shown
WET_COLOR, DRY_COLOR, SCAN_COLOR = "#4ea8de", "#e07a5f", "#7cfc9a"

plt.style.use("dark_background")


class LiveWindow:
    def __init__(self, wet_threshold_pct, model_name):
        self.threshold = wet_threshold_pct
        self.requested_image = None      # set when the user types an image number

        self.figure = plt.figure(figsize=(15, 8))
        self.figure.canvas.manager.set_window_title("Moisture pipeline")
        grid = self.figure.add_gridspec(2, 2, left=0.04, right=0.97, top=0.88, bottom=0.16,
                                        wspace=0.22, hspace=0.4, width_ratios=[1, 1.3])
        self.picture_axes = self.figure.add_subplot(grid[:, 0])
        self.spectrum_axes = self.figure.add_subplot(grid[0, 1])
        self.moisture_axes = self.figure.add_subplot(grid[1, 1])

        self.title = self.figure.text(0.04, 0.94, "", fontsize=15, weight="bold")
        self.readout = self.figure.text(0.97, 0.94, "", fontsize=20, weight="bold", ha="right")
        self.figure.text(0.04, 0.03, f"model: {model_name}   wet above {self.threshold} %", color="0.6")

        self.image_box = TextBox(self.figure.add_axes([0.46, 0.04, 0.06, 0.05]), "run image (type, Enter) ",
                                 color="0.2", hovercolor="0.3")
        self.image_box.on_submit(self.on_image_typed)

    def on_image_typed(self, text):
        if text.strip().isdigit():
            self.requested_image = hsi_loading.image_name(text)

    def message(self, text):
        """Show a message instead of an image (e.g. the image has no ROIs)."""
        self.title.set_text(text)
        self.readout.set_text("")
        plt.pause(0.01)

    def start_image(self, image, lines, true_moisture, series=None):
        """Draw the picture and empty plots for a new image. lines = output of hsi_lines.circle_lines."""
        self.columns = lines["columns"]
        self.wavelengths = lines["wavelengths"]
        self.moisture_so_far = []
        self.wet_so_far = []
        true_text = f"{true_moisture:.1f} %" if true_moisture is not None else "unknown"
        series_text = f"    {series}" if series else ""
        self.title.set_text(f"Image {image}{series_text}    true moisture: {true_text}")

        # Picture with the circle, an empty moisture map (filled in line by line) and the scan line
        axes = self.picture_axes
        axes.clear()
        picture = hsi_loading.make_rgb_picture(image)
        axes.imshow(picture)
        _, (row, col, radius) = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))
        axes.add_patch(Circle((col, row), radius, fill=False, color="white", linewidth=1))
        self.circle_mask = hsi_rois.material_circle_mask(picture.shape[:2], (row, col, radius))
        self.moisture_map = np.full(picture.shape[:2], np.nan)
        self.map_layer = axes.imshow(self.moisture_map, cmap="viridis", norm=Normalize(*MOISTURE_AXIS),
                                     alpha=0.75, interpolation="nearest")
        self.scan_line = axes.axvline(self.columns[0], color=SCAN_COLOR, linewidth=1.5)
        axes.set_xlim(col - 1.6 * radius, col + 1.6 * radius)
        axes.set_ylim(row + 1.6 * radius, row - 1.6 * radius)
        axes.set_title("Camera view: each line coloured by its estimated moisture", fontsize=11)
        axes.axis("off")
        if not hasattr(self, "colorbar"):
            self.colorbar = self.figure.colorbar(self.map_layer, ax=axes, fraction=0.04, pad=0.02)
            self.colorbar.set_label("estimated moisture (%)")

        # Spectrum of the current line
        axes = self.spectrum_axes
        axes.clear()
        self.shown_bands = (self.wavelengths >= SPECTRUM_RANGE_NM[0]) & (self.wavelengths <= SPECTRUM_RANGE_NM[1])
        self.spectrum_curve, = axes.plot([], [], color="white", marker=".", markersize=4, linewidth=1)
        shown = lines["reflectance"][:, self.shown_bands]
        axes.set_xlim(*SPECTRUM_RANGE_NM)
        axes.set_ylim(np.nanmin(shown) * 0.97, np.nanmax(shown) * 1.03)
        axes.axvline(970, color="0.4", linestyle=":", linewidth=1)
        axes.set_xlabel("wavelength (nm)")
        axes.set_ylabel("reflectance")
        axes.grid(alpha=0.15)

        # Moisture of every line so far, with the wet/dry threshold and the true moisture
        axes = self.moisture_axes
        axes.clear()
        axes.axhspan(self.threshold, MOISTURE_AXIS[1], color=WET_COLOR, alpha=0.08)
        axes.axhspan(MOISTURE_AXIS[0], self.threshold, color=DRY_COLOR, alpha=0.08)
        axes.axhline(self.threshold, color="0.6", linestyle=":", linewidth=1)
        if true_moisture is not None:
            axes.axhline(true_moisture, color="white", linestyle="--", linewidth=1.2, label="true moisture")
        self.moisture_points = axes.scatter([], [], s=14)
        self.running_mean, = axes.plot([], [], color="white", linewidth=2, label="mean so far")
        axes.set_xlim(-1, len(self.columns))
        axes.set_ylim(*MOISTURE_AXIS)
        axes.set_xlabel("line number (in recording order)")
        axes.set_ylabel("estimated moisture (%)")
        axes.legend(fontsize=8, loc="upper left")
        axes.grid(alpha=0.15)

    def show_line(self, number, reflectance, moisture, wet):
        """Show the result of one line."""
        column = self.columns[number]
        self.moisture_so_far.append(moisture)
        self.wet_so_far.append(wet)

        # Picture: colour this line of the circle and move the scan line
        self.moisture_map[self.circle_mask[:, column], column] = moisture
        self.map_layer.set_data(self.moisture_map)
        self.scan_line.set_xdata([column, column])

        # Spectrum of this line
        self.spectrum_curve.set_data(self.wavelengths[self.shown_bands], reflectance[self.shown_bands])
        self.spectrum_axes.set_title(f"Line {number + 1} of {len(self.columns)}: spectrum", fontsize=11)

        # Moisture of all lines so far (blue = wet, orange = dry) and their mean
        values = np.array(self.moisture_so_far)
        self.moisture_points.set_offsets(np.column_stack([np.arange(len(values)), values]))
        self.moisture_points.set_color([WET_COLOR if is_wet else DRY_COLOR for is_wet in self.wet_so_far])
        mean = np.cumsum(values) / np.arange(1, len(values) + 1)
        self.running_mean.set_data(np.arange(len(values)), mean)

        mean_wet = mean[-1] > self.threshold
        self.readout.set_text(f"line {moisture:.0f} %  ·  mean {mean[-1]:.0f} %  ·  {'WET' if mean_wet else 'DRY'}")
        self.readout.set_color(WET_COLOR if mean_wet else DRY_COLOR)
        plt.pause(0.001)

    def wait_for_image(self):
        """Wait until the user types a new image number. Returns it, or None if the window was closed."""
        while plt.fignum_exists(self.figure.number):
            if self.requested_image is not None:
                image, self.requested_image = self.requested_image, None
                return image
            plt.pause(0.1)
        return None
