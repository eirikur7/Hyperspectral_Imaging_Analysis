"""
The window of the live demo (main.py): the sample moving past the camera's scan line, the estimated moisture
over time and the model input of the current lines. Drawn with blitting (only the changing parts are redrawn),
so it stays light on a slow laptop.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize

MOISTURE_AXIS = (0, 80)              # % moisture: y axis and colour scale
VISIBLE_LINES = 560                  # width of the conveyor view, in scan lines
WET_COLOR, DRY_COLOR, SCAN_COLOR = "#4ea8de", "#e07a5f", "#7cfc9a"
COLOR_ALPHA = 0.65                   # how strongly a scanned line is coloured by its moisture

plt.style.use("dark_background")


class ConveyorWindow:
    def __init__(self, conveyor, wet_threshold_pct, model_text, input_wavelengths, input_limits, input_label):
        self.threshold = wet_threshold_pct
        self.true_moisture = conveyor["true_moisture"]
        self.n_lines = len(self.true_moisture)
        self.colormap = colormaps["viridis"]
        self.color_scale = Normalize(*MOISTURE_AXIS)

        # The strip with black margins, so the view can start and end with empty belt
        margin = VISIBLE_LINES // 2
        strip = conveyor["strip"]
        self.strip = np.zeros((strip.shape[0], self.n_lines + 2 * margin, 3), np.uint8)
        self.strip[:, margin:margin + self.n_lines] = strip
        self.coloured = self.strip.copy()            # scanned lines get coloured in here
        self.mask = np.zeros(self.strip.shape[:2], bool)
        self.mask[:, margin:margin + self.n_lines] = conveyor["mask"]
        self.margin = margin

        self.figure = plt.figure(figsize=(13, 7.2), dpi=80)
        self.figure.canvas.manager.set_window_title("Moisture pipeline")
        grid = self.figure.add_gridspec(3, 2, left=0.06, right=0.97, top=0.98, bottom=0.12, hspace=0.42,
                                        wspace=0.18, height_ratios=[0.45, 1.7, 1.4], width_ratios=[1.6, 1])
        self.text_axes = self.figure.add_subplot(grid[0, :])
        self.conveyor_axes = self.figure.add_subplot(grid[1, :])
        self.moisture_axes = self.figure.add_subplot(grid[2, 0])
        self.input_axes = self.figure.add_subplot(grid[2, 1])

        # Text row: what is on the belt (left), the estimate (right)
        axes = self.text_axes
        axes.axis("off")
        self.title = axes.text(0, 0.7, "", fontsize=15, weight="bold", va="center", animated=True)
        self.readout = axes.text(1, 0.7, "", fontsize=22, weight="bold", va="center", ha="right", animated=True)
        self.error_text = axes.text(1, 0.1, "", fontsize=13, va="center", ha="right", color="0.85", animated=True)
        self.figure.text(0.06, 0.015, f"{model_text}    wet above {self.threshold:.0f} %    "
                         "space: pause    r: restart", color="0.6", fontsize=10)

        # Conveyor: the belt moves left, the camera's scan line stays in the middle
        axes = self.conveyor_axes
        self.belt = axes.imshow(self.view(0), interpolation="nearest", aspect="equal", animated=True)
        axes.axvline(VISIBLE_LINES // 2, color=SCAN_COLOR, linewidth=2)
        axes.set_title("The belt moves left under the camera's scan line: scanned lines are coloured by moisture",
                       fontsize=11)
        axes.axis("off")
        colorbar = self.figure.colorbar(plt.cm.ScalarMappable(self.color_scale, self.colormap), ax=axes,
                                        fraction=0.025, pad=0.01)
        colorbar.set_label("moisture (%)")

        # Moisture over time
        axes = self.moisture_axes
        axes.axhspan(self.threshold, MOISTURE_AXIS[1], color=WET_COLOR, alpha=0.08)
        axes.axhspan(MOISTURE_AXIS[0], self.threshold, color=DRY_COLOR, alpha=0.08)
        axes.axhline(self.threshold, color="0.6", linestyle=":", linewidth=1)
        self.single_points, = axes.plot([], [], ".", color="0.75", markersize=2, alpha=0.5,
                                        label="single line", animated=True)
        self.true_curve, = axes.plot([], [], "--", color="white", linewidth=1.2, label="true", animated=True)
        self.mean_curve, = axes.plot([], [], color=SCAN_COLOR, linewidth=2.2, label="estimate (lines averaged)",
                                     animated=True)
        axes.set_xlim(0, self.n_lines)
        axes.set_ylim(*MOISTURE_AXIS)
        axes.set_xlabel("scan line")
        axes.set_ylabel("moisture (%)")
        axes.legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
        axes.grid(alpha=0.15)

        # Model input of the current (averaged) lines
        axes = self.input_axes
        self.input_curve, = axes.plot(input_wavelengths, np.zeros(len(input_wavelengths)), color="white",
                                      marker=".", linewidth=1.2, animated=True)
        axes.axvline(970, color="0.4", linestyle=":", linewidth=1)
        axes.axhline(0, color="0.4", linewidth=0.8)
        axes.set_ylim(*input_limits)
        axes.set_xlabel("wavelength (nm)")
        axes.set_ylabel(input_label)
        axes.set_title("What the model gets", fontsize=11)
        axes.grid(alpha=0.15)

        self.animated = [self.title, self.readout, self.error_text, self.belt, self.single_points, self.true_curve,
                         self.mean_curve, self.input_curve]

    def view(self, line):
        """The part of the belt around the scan line when `line` is under it."""
        start = line + self.margin - VISIBLE_LINES // 2
        return self.coloured[:, start:start + VISIBLE_LINES]

    def reset(self):
        self.coloured[:] = self.strip
        self.readout.set_text("")
        self.error_text.set_text("")

    def show(self, first, line, image_text, single, mean, x):
        """Draw the state after scan lines first..line (the lines of this frame). single, mean: estimates
        of all lines so far (arrays); x: the model input of the current averaged lines."""
        for scanned in range(first, line + 1):       # colour the new lines by the averaged estimate
            if np.isnan(mean[scanned]):
                continue                             # no estimate yet for this line
            column = scanned + self.margin
            rgba = np.array(self.colormap(self.color_scale(mean[scanned]))[:3])
            on_material = self.mask[:, column]
            self.coloured[on_material, column] = ((1 - COLOR_ALPHA) * self.strip[on_material, column]
                                                  + COLOR_ALPHA * 255 * rgba).astype(np.uint8)
        self.belt.set_data(self.view(line))

        so_far = np.arange(line + 1)
        self.single_points.set_data(so_far, np.clip(single[:line + 1], *MOISTURE_AXIS))
        self.mean_curve.set_data(so_far, mean[:line + 1])
        self.true_curve.set_data(so_far, self.true_moisture[:line + 1])
        self.input_curve.set_ydata(x)

        self.title.set_text(image_text)
        estimated = np.flatnonzero(np.isfinite(mean[:line + 1]))
        if len(estimated) == 0:
            return self.animated
        error = mean[estimated] - self.true_moisture[estimated]
        self.error_text.set_text(f"average error so far {np.abs(error).mean():.1f} percentage points    "
                                 f"reads on average {abs(error.mean()):.1f} too {'wet' if error.mean() > 0 else 'dry'}")
        latest = mean[estimated[-1]]
        wet = latest > self.threshold
        self.readout.set_text(f"{latest:.0f} %  {'WET' if wet else 'DRY'}")
        self.readout.set_color(WET_COLOR if wet else DRY_COLOR)
        return self.animated
