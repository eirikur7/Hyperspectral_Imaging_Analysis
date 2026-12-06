"""
Look at one image at a time: the picture with its ROIs and the circle reflectance spectrum.
Arrow buttons/keys go to the previous/next image; jump by image number or by series + step.
Spectra come from data/images_parsed/spectra.csv (run parse_images.py first).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, Rectangle
from matplotlib.widgets import Button, TextBox

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" can be imported
from helpers import capture_log, hsi_loading, hsi_rois

START_IMAGE = "099"
WATER_BANDS_NM = [740, 970]    # marked with dashed lines on the spectrum
SPECTRA_FILE = hsi_loading.REPO_FOLDER / "data" / "images_parsed" / "spectra.csv"

# Free the left/right arrow keys (matplotlib uses them for its own zoom history)
plt.rcParams["keymap.back"] = []
plt.rcParams["keymap.forward"] = []


class ImageViewer:
    def __init__(self):
        # Images we can show: in the capture log and with ROIs, in log order
        self.log = capture_log.load_capture_log()
        self.images = [image for image in self.log["image"] if hsi_rois.has_rois(image)]
        self.position = self.images.index(START_IMAGE) if START_IMAGE in self.images else 0

        if SPECTRA_FILE.exists():
            self.spectra = pd.read_csv(SPECTRA_FILE, dtype={"image": str})
            if "saturated" not in self.spectra.columns:
                raise SystemExit("spectra.csv is from an older version: run scripts/parse_images.py again")
        else:
            print(f"{SPECTRA_FILE} not found: run scripts/parse_images.py to see spectra")
            self.spectra = None

        # Window: picture on the left, spectrum on the right, controls at the bottom
        self.figure, (self.picture_axes, self.spectrum_axes) = plt.subplots(1, 2, figsize=(14, 6.5))
        self.figure.subplots_adjust(bottom=0.2)
        self.make_controls()
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.show_image()

    def make_controls(self):
        self.previous_button = Button(self.figure.add_axes([0.05, 0.04, 0.08, 0.06]), "< Prev")
        self.next_button = Button(self.figure.add_axes([0.14, 0.04, 0.08, 0.06]), "Next >")
        self.image_box = TextBox(self.figure.add_axes([0.33, 0.04, 0.07, 0.06]), "image ")
        self.series_box = TextBox(self.figure.add_axes([0.52, 0.04, 0.06, 0.06]), "series ")
        self.step_box = TextBox(self.figure.add_axes([0.64, 0.04, 0.05, 0.06]), "step ")
        self.step_button = Button(self.figure.add_axes([0.71, 0.04, 0.10, 0.06]), "Go to step")

        self.previous_button.on_clicked(lambda event: self.move(-1))
        self.next_button.on_clicked(lambda event: self.move(+1))
        self.image_box.on_submit(self.go_to_image)        # type a number and press enter
        self.step_box.on_submit(lambda text: self.go_to_step())
        self.step_button.on_clicked(lambda event: self.go_to_step())

    def move(self, steps):
        self.position = (self.position + steps) % len(self.images)
        self.show_image()

    def on_key(self, event):
        # Ignore arrow keys while typing in a text box
        if any(box.capturekeystrokes for box in (self.image_box, self.series_box, self.step_box)):
            return
        if event.key == "right":
            self.move(+1)
        elif event.key == "left":
            self.move(-1)

    def go_to_image(self, text):
        if not text.strip().isdigit():
            return
        image = hsi_loading.image_name(text)
        if image in self.images:
            self.position = self.images.index(image)
            self.show_image()
        else:
            self.set_message(f"image {image} is not in the capture log or has no ROIs")

    def go_to_step(self):
        """Go to the first shot of the series + step typed in the boxes."""
        series = self.series_box.text.strip().upper()
        step = self.step_box.text.strip()
        if not series or not step.isdigit():
            self.set_message("type a series (e.g. D1) and a step number")
            return
        images = [image for image in capture_log.images_in_step(series, int(step)) if image in self.images]
        if not images:
            self.set_message(f"no images with ROIs in series {series}, step {step}")
            return
        self.position = self.images.index(images[0])
        self.show_image()

    def set_message(self, text):
        self.figure.suptitle(text, color="red")
        self.figure.canvas.draw_idle()

    def show_image(self):
        image = self.images[self.position]
        info = capture_log.image_info(image)
        self.figure.suptitle(
            f"Image {image}  |  series {info['series']}, step {info['step']}, shot {info['shot']}  |  "
            f"integration time {info['tint_ms']} ms  |  moisture {info['moisture_wb_pct']} %",
            color="black")
        self.draw_picture(image)
        self.draw_spectrum(image)
        self.figure.canvas.draw_idle()

    def draw_picture(self, image):
        axes = self.picture_axes
        axes.clear()
        axes.imshow(hsi_loading.make_rgb_picture(image))

        # Draw the white box and the material circle
        white_box, material_circle = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))
        row0, row1, col0, col1 = white_box
        axes.add_patch(Rectangle((col0, row0), col1 - col0, row1 - row0,
                                 fill=False, color="cyan", linewidth=2, label="white box"))
        center_row, center_col, radius = material_circle
        axes.add_patch(Circle((center_col, center_row), radius,
                              fill=False, color="red", linewidth=2, label="material circle"))
        axes.legend(loc="lower right", fontsize=8)
        axes.set_axis_off()

    def draw_spectrum(self, image):
        axes = self.spectrum_axes
        axes.clear()
        if self.spectra is None or image not in set(self.spectra["image"]):
            axes.text(0.5, 0.5, "not parsed yet:\nrun scripts/parse_images.py",
                      ha="center", va="center", transform=axes.transAxes)
            return

        spectrum = self.spectra[self.spectra["image"] == image]
        wavelengths = spectrum["wavelength_nm"]
        axes.plot(wavelengths, spectrum["reflectance_mean"], color="black", label="mean")
        axes.fill_between(wavelengths, spectrum["reflectance_p5"],
                          spectrum["reflectance_p95"],
                          color="gray", alpha=0.3, label="middle 90% of circle pixels")

        # Saturated bands: still shown, but marked red (don't use these values)
        saturated = spectrum[spectrum["saturated"]]
        if not saturated.empty:
            axes.scatter(saturated["wavelength_nm"], saturated["reflectance_mean"],
                         color="red", s=12, zorder=3, label="saturated (don't use)")

        for band_nm in WATER_BANDS_NM:
            axes.axvline(band_nm, color="blue", linestyle="--", linewidth=1)
        axes.set_xlabel("wavelength (nm)")
        axes.set_ylabel("reflectance")
        axes.set_title("material circle")
        axes.legend(loc="upper left", fontsize=8)
        axes.grid(alpha=0.3)


if __name__ == "__main__":
    viewer = ImageViewer()
    plt.show()
