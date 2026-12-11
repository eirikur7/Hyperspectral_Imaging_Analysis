"""
The window of the live demo (main.py), built with pyqtgraph (fast plotting on Qt).
When a series is loaded, every ticked model estimates every scan line in one go; playing then only moves the belt and
draws, so it stays smooth, and jumping around (timeline, click in the moisture plot, arrow keys) is instant.
"""
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from helpers.demo_models import LineInputs, load, model_file
from models.pls import model as pls

VISIBLE_LINES = 600                  # width of the belt view, in scan lines
MOISTURE_AXIS = (0, 80)              # % moisture: colour scale of the belt
MOISTURE_PLOT_RANGE = (-5, 105)      # y range of the moisture plot (zoom with the mouse wheel)
DIP_COLOUR_SCALE = (-0.005, 0.040)   # shoulder dip: colour scale of the dip-strength belt (same for every series)
SPECTRUM_RANGE_NM = (850, 1005)
COLOUR_ALPHA = {"dip": 0.9, "moisture": 0.7}    # how strongly scanned material is coloured
FRAMES_PER_SECOND = 40
SCAN_COLOUR, TRUE_COLOUR = "#7cfc9a", "#ffffff"
WET_COLOUR, DRY_COLOUR = "#4ea8de", "#e07a5f"

pg.setConfigOptions(antialias=True, background="#14161a", foreground="#d0d0d0", imageAxisOrder="row-major")


def speed_from_slider(value):
    """Slider 0..100 -> 5..500 lines per second (exponential, so slow speeds can be set finely)."""
    return 5 * 100 ** (value / 100)


class DemoWindow(QtWidgets.QMainWindow):
    def __init__(self, conveyor_files, model_entries, wet_threshold_pct, start_conveyor, average_lines, lines_per_second):
        super().__init__()
        QtGui.QPixmapCache.setCacheLimit(256 * 1024)  # kB; room for every curve's cached picture (default 10 MB)
        self.conveyor_files = conveyor_files          # {name: npz file}
        self.entries = model_entries                  # from main.py: label, file, colour, show, (input, trained_on)
        self.threshold = wet_threshold_pct
        self.loaded_models = {}                       # model file -> loaded model (kept when the series changes)
        self.estimates = {}                           # entry number -> {"single", "averaged", "error_sum"} or None
        self.position = -1.0                          # last scanned line (-1 = nothing scanned yet)
        self.playing = False
        self.conveyor = None
        self.shown_texts = {}                         # label -> its text (labels are only changed when it changes)
        self.dry_input_shown = False

        self.setWindowTitle("Moisture pipeline: live demo")
        self.resize(1500, 900)
        self.build_controls(start_conveyor, average_lines, lines_per_second)
        self.build_plots()
        self.build_model_panel()
        self.build_layout()
        self.build_shortcuts()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / FRAMES_PER_SECOND))
        self.last_tick = time.perf_counter()
        QtCore.QTimer.singleShot(50, lambda: self.load_conveyor(start_conveyor))

    # ------------------------------------------------------------------ building the window

    def build_controls(self, start_conveyor, average_lines, lines_per_second):
        self.conveyor_box = QtWidgets.QComboBox()
        self.conveyor_box.addItems(list(self.conveyor_files))
        self.conveyor_box.setCurrentText(start_conveyor)
        self.conveyor_box.currentTextChanged.connect(self.load_conveyor)

        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        self.restart_button = QtWidgets.QPushButton("Restart")
        self.restart_button.clicked.connect(self.restart)

        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed_slider.setRange(0, 100)
        self.speed_slider.setValue(int(round(100 * np.log(lines_per_second / 5) / np.log(100))))
        self.speed_slider.setFixedWidth(160)
        self.speed_label = QtWidgets.QLabel()
        self.speed_slider.valueChanged.connect(self.show_speed)
        self.show_speed()

        self.average_box = QtWidgets.QSpinBox()
        self.average_box.setRange(1, 200)
        self.average_box.setValue(average_lines)
        self.average_box.setSuffix(" lines")
        self.average_box.valueChanged.connect(self.recompute_averaged)

        self.view_box = QtWidgets.QComboBox()
        self.view_box.addItems(["Dip strength (per line)", "Picture"] + [f"Moisture: {e['label']}" for e in self.entries])
        self.view_box.currentIndexChanged.connect(self.rebuild_belt_colours)

        self.dry_box = QtWidgets.QCheckBox("Dry reference")
        self.dry_box.setToolTip("Off: models on the shoulder dip spectrum (no dry reference, works live)\n"
                                "On: the same models trained on the dip spectrum against a dry reference")
        self.dry_box.toggled.connect(self.recompute_all)
        self.single_box = QtWidgets.QCheckBox("Single lines")
        self.single_box.setToolTip("Also draw the estimate of each line on its own (noisy)")
        self.single_box.toggled.connect(self.update_curves)

        self.timeline = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.timeline.valueChanged.connect(lambda value: self.seek(value))
        self.timeline_label = QtWidgets.QLabel()
        self.timeline_label.setFixedWidth(120)

        for widget in (self.play_button, self.restart_button, self.speed_slider, self.dry_box,
                       self.single_box, self.timeline, self.conveyor_box, self.view_box):
            widget.setFocusPolicy(QtCore.Qt.NoFocus)     # keys go to the shortcuts (space, r, arrows)

    def build_plots(self):
        self.graphics = pg.GraphicsLayoutWidget()

        # The belt: moves left under the camera's scan line (fixed in the middle)
        self.belt_box = self.graphics.addViewBox(row=0, col=0, colspan=2)
        self.belt_box.setAspectLocked(True)
        self.belt_box.invertY(True)
        self.belt_box.setMouseEnabled(False, False)
        self.belt_box.setMenuEnabled(False)
        self.belt_image = pg.ImageItem()
        self.belt_box.addItem(self.belt_image)
        self.scan_line = pg.InfiniteLine(VISIBLE_LINES // 2, angle=90, pen=pg.mkPen(SCAN_COLOUR, width=2))
        self.belt_box.addItem(self.scan_line)
        self.colour_bar = pg.ColorBarItem(values=DIP_COLOUR_SCALE, colorMap="viridis", interactive=False, width=14)
        self.graphics.addItem(self.colour_bar, row=0, col=2)

        # Moisture of every line so far
        self.moisture_plot = self.graphics.addPlot(row=1, col=0, rowspan=2)
        plot = self.moisture_plot
        plot.setLabel("left", "moisture (%)")
        plot.setLabel("bottom", "scan line")
        for level in range(0, 101, 20):      # a few guide lines instead of a grid (a grid is slow to repaint)
            plot.addItem(pg.InfiniteLine(level, angle=0, pen=pg.mkPen("#2a2e35")))
        plot.addLegend(offset=(10, 5), labelTextSize="9pt", colCount=3)
        threshold = pg.InfiniteLine(self.threshold, angle=0, pen=pg.mkPen("#888", style=QtCore.Qt.DotLine))
        pg.InfLineLabel(threshold, f"wet above {self.threshold:.0f} %", position=0.02, anchors=[(0, 1), (0, 1)],
                        color="#aaa")
        plot.addItem(threshold)
        threshold.setZValue(20)
        # The true moisture: thick white, drawn over the model curves (under the cover)
        self.true_edge = self.fast_curve(plot, pg.mkPen("#000000", width=7))     # dark edge around the white line
        self.true_edge.setZValue(5)
        self.true_curve = self.fast_curve(plot, pg.mkPen(TRUE_COLOUR, width=3.5), "true")
        self.true_curve.setZValue(6)
        # The curves are drawn whole, once; this cover hides the part not scanned yet (moving it is all a frame does)
        self.future_cover = QtWidgets.QGraphicsRectItem()
        self.future_cover.setBrush(pg.mkBrush("#14161a"))
        self.future_cover.setPen(pg.mkPen(None))
        self.future_cover.setZValue(10)
        plot.addItem(self.future_cover, ignoreBounds=True)
        self.now_line = pg.InfiniteLine(0, angle=90, movable=True, pen=pg.mkPen(SCAN_COLOUR, width=1),
                                        hoverPen=pg.mkPen(SCAN_COLOUR, width=3))
        self.now_line.setZValue(20)
        self.now_line.sigDragged.connect(lambda line: self.seek(line.value()))
        plot.addItem(self.now_line)
        self.boundary_lines = []
        self.graphics.scene().sigMouseClicked.connect(self.on_click)

        # Spectrum of the current (averaged) lines with the shoulder curve
        self.spectrum_plot = self.graphics.addPlot(row=1, col=1)
        plot = self.spectrum_plot
        plot.setLabel("left", "reflectance")
        plot.setLabel("bottom", "wavelength (nm)")
        plot.addItem(pg.LinearRegionItem(pls.SHOULDER_DIP_RANGE_NM, movable=False, brush=(78, 168, 222, 40),
                                         pen=pg.mkPen(None)))
        self.spectrum_curve = plot.plot(pen=pg.mkPen("w", width=1.5), symbol="o", symbolSize=3, symbolBrush="w",
                                        symbolPen=None)
        self.shoulder_curve = plot.plot(pen=pg.mkPen("#f4d35e", width=1.5, style=QtCore.Qt.DashLine))
        plot.setXRange(*SPECTRUM_RANGE_NM, padding=0.01)

        # What the models get: the dip spectra
        self.input_plot = self.graphics.addPlot(row=2, col=1)
        plot = self.input_plot
        plot.setTitle("What the models get: the dip spectrum", size="10pt")
        plot.setLabel("bottom", "wavelength (nm)")
        plot.addLegend(offset=(5, 5), labelTextSize="8pt")
        plot.addLine(y=0, pen=pg.mkPen("#666"))
        plot.addLine(x=970, pen=pg.mkPen("#666", style=QtCore.Qt.DotLine))
        self.shoulder_input_curve = plot.plot(pen=pg.mkPen("w", width=1.5), symbol="o", symbolSize=4, symbolBrush="w",
                                              symbolPen=None, name="1 - R / shoulder curve (no dry reference)")
        self.dry_input_curve = plot.plot(pen=pg.mkPen("#ee964b", width=1.5), symbol="o", symbolSize=4,
                                         symbolBrush="#ee964b", symbolPen=None, name="absorbance gained since dry")

        self.graphics.ci.layout.setRowStretchFactor(0, 5)
        self.graphics.ci.layout.setRowStretchFactor(1, 4)
        self.graphics.ci.layout.setRowStretchFactor(2, 4)
        self.graphics.ci.layout.setColumnStretchFactor(0, 5)
        self.graphics.ci.layout.setColumnStretchFactor(1, 3)

        # One averaged and one single-line curve per model
        self.average_curves, self.single_curves = [], []
        for entry in self.entries:
            colour = QtGui.QColor(entry["colour"])
            # no legend entry: the model panel shows each model's colour
            self.average_curves.append(self.fast_curve(self.moisture_plot, pg.mkPen(colour, width=2.5)))
            faint = QtGui.QColor(colour)
            faint.setAlpha(70)
            self.single_curves.append(self.fast_curve(self.moisture_plot, pg.mkPen(faint, width=1)))

        # Dip value in the spectrum plot (a text item: changing a plot title every frame re-lays out the window)
        self.dip_text = pg.TextItem("", color="#d0d0d0", anchor=(0, 0))
        self.spectrum_plot.addItem(self.dip_text, ignoreBounds=True)
        self.spectrum_plot.setTitle("Spectrum of the averaged lines, with the shoulder curve", size="10pt")

    @staticmethod
    def fast_curve(plot, pen, name=None):
        """A long curve that draws fast: no antialiasing, thinned to the screen's resolution, and kept as a picture
        (redrawn only when its data or the zoom changes, not when the cover moves over it)."""
        curve = plot.plot(pen=pen, name=name, antialias=False)
        curve.setDownsampling(auto=True, method="peak")
        curve.curve.setCacheMode(QtWidgets.QGraphicsItem.DeviceCoordinateCache)
        return curve

    def build_model_panel(self):
        self.model_panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.model_panel)
        layout.addWidget(QtWidgets.QLabel("<b>Models</b> (tick to show)"))
        self.model_checks, self.model_readouts, self.model_notes = [], [], []
        for number, entry in enumerate(self.entries):
            check = QtWidgets.QCheckBox(entry["label"])
            check.setChecked(entry.get("show", False))
            check.setStyleSheet(f"QCheckBox {{ color: {entry['colour']}; font-weight: bold; }}")
            check.setFocusPolicy(QtCore.Qt.NoFocus)
            check.toggled.connect(lambda shown, number=number: self.on_model_ticked(number, shown))
            readout = QtWidgets.QLabel("")
            readout.setStyleSheet("font-size: 15px; margin-left: 22px;")
            note = QtWidgets.QLabel("")
            note.setStyleSheet("font-size: 11px; color: #999; margin-left: 22px; margin-bottom: 6px;")
            for widget in (check, readout, note):
                layout.addWidget(widget)
            self.model_checks.append(check)
            self.model_readouts.append(readout)
            self.model_notes.append(note)
        layout.addStretch()
        keys = QtWidgets.QLabel("space: play / pause\nr: restart\n← →: one line, shift: 100 lines\n"
                                "click or drag in the moisture plot: jump")
        keys.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(keys)
        self.model_panel.setFixedWidth(330)

    def build_layout(self):
        controls = QtWidgets.QHBoxLayout()
        for label, widget in [("Belt:", self.conveyor_box), (None, self.play_button), (None, self.restart_button),
                              ("Speed:", self.speed_slider), (None, self.speed_label),
                              ("Average:", self.average_box), ("Colour the belt by:", self.view_box),
                              (None, self.dry_box), (None, self.single_box)]:
            if label:
                controls.addWidget(QtWidgets.QLabel(label))
            controls.addWidget(widget)
            controls.addSpacing(6)
        controls.addStretch()

        self.title = QtWidgets.QLabel("")
        self.title.setStyleSheet("font-size: 20px; font-weight: bold;")
        self.true_label = QtWidgets.QLabel("")
        self.true_label.setStyleSheet("font-size: 20px; font-weight: bold;")
        header = QtWidgets.QHBoxLayout()
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.true_label)

        timeline = QtWidgets.QHBoxLayout()
        timeline.addWidget(self.timeline)
        timeline.addWidget(self.timeline_label)

        left = QtWidgets.QVBoxLayout()
        left.addLayout(controls)
        left.addLayout(header)
        left.addWidget(self.graphics, stretch=1)
        left.addLayout(timeline)

        main = QtWidgets.QHBoxLayout()
        main.addLayout(left, stretch=1)
        main.addWidget(self.model_panel)
        central = QtWidgets.QWidget()
        central.setLayout(main)
        self.setCentralWidget(central)
        self.status = self.statusBar()

    def build_shortcuts(self):
        for key, action in [("Space", self.toggle_play), ("R", self.restart),
                            ("Right", lambda: self.step(1)), ("Left", lambda: self.step(-1)),
                            ("Shift+Right", lambda: self.step(100)), ("Shift+Left", lambda: self.step(-100))]:
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setContext(QtCore.Qt.ApplicationShortcut)
            shortcut.activated.connect(action)

    # ------------------------------------------------------------------ data and estimates

    def load_conveyor(self, name):
        self.status.showMessage(f"loading {name} ...")
        QtWidgets.QApplication.processEvents()
        conveyor = dict(np.load(self.conveyor_files[name]))
        conveyor["name"], conveyor["kind"] = str(conveyor["name"]), str(conveyor["kind"])
        self.conveyor = conveyor
        self.position = -1.0
        self.n = len(conveyor["true_moisture"])
        self.lines = np.arange(self.n)
        self.wavelengths = conveyor["wavelengths"]
        self.reflectance = np.nan_to_num(conveyor["reflectance"].astype(np.float64))
        self.cumulative = np.vstack([np.zeros(self.reflectance.shape[1]), np.cumsum(self.reflectance, axis=0)])
        self.single_inputs = LineInputs(self.reflectance, self.wavelengths, conveyor["dry_reflectance"])

        # The belt picture with black margins, so the view can start and end with empty belt
        margin = VISIBLE_LINES // 2
        rows = conveyor["strip"].shape[0]
        self.raw_strip = np.zeros((rows, self.n + 2 * margin, 3), np.uint8)
        self.raw_strip[:, margin:margin + self.n] = conveyor["strip"]
        self.strip_mask = np.zeros((rows, self.n + 2 * margin), bool)
        self.strip_mask[:, margin:margin + self.n] = conveyor["mask"]
        self.margin = margin
        self.belt_box.setRange(xRange=(0, VISIBLE_LINES), yRange=(0, rows), padding=0)

        # Moisture plot: true curve, image boundaries
        self.true_curve.setData(self.lines, conveyor["true_moisture"])
        self.true_edge.setData(self.lines, conveyor["true_moisture"])
        for line in self.boundary_lines:
            self.moisture_plot.removeItem(line)
        starts = np.flatnonzero(np.diff(conveyor["item_of_line"])) + 1
        self.boundary_lines = [pg.InfiniteLine(start, angle=90, pen=pg.mkPen("#333")) for start in starts]
        for line in self.boundary_lines:
            self.moisture_plot.addItem(line)
        self.moisture_plot.setXRange(0, self.n, padding=0.01)
        self.moisture_plot.setYRange(*MOISTURE_PLOT_RANGE, padding=0)
        self.now_line.setBounds((0, self.n - 1))

        # Spectrum plot range: all lines, fixed while playing
        shown = (self.wavelengths >= SPECTRUM_RANGE_NM[0]) & (self.wavelengths <= SPECTRUM_RANGE_NM[1])
        low, high = np.percentile(self.reflectance[:, shown], [0.5, 99.5])
        self.spectrum_plot.setYRange(low * 0.95, high * 1.05, padding=0)
        self.dip_text.setPos(SPECTRUM_RANGE_NM[0] + 3, high * 1.04)
        self.spectrum_bands = shown

        self.timeline.blockSignals(True)
        self.timeline.setRange(0, self.n - 1)
        self.timeline.blockSignals(False)
        self.recompute_all()
        self.status.showMessage(f"{name}: {self.n} scan lines, {len(conveyor['labels'])} "
                                f"{'images' if conveyor['kind'] == 'series' else 'areas'}; dry reference from "
                                f"{conveyor['dry_series']}", 8000)
        self.restart(play=False)      # a new belt starts paused: space or Play to start

    def averaged_reflectance(self):
        """Each line averaged with the lines before it (across image changes, like a belt), from the cumulative sum."""
        count = self.average_box.value()
        first = np.maximum(0, self.lines - count + 1)
        return (self.cumulative[self.lines + 1] - self.cumulative[first]) / (self.lines + 1 - first)[:, None]

    def recompute_all(self):
        """Estimates of every ticked model (after a new series or swapping the model versions)."""
        if self.conveyor is None:
            return
        self.estimates = {}
        self.averaged_inputs = LineInputs(self.averaged_reflectance(), self.wavelengths,
                                          self.conveyor["dry_reflectance"])
        for number, check in enumerate(self.model_checks):
            if check.isChecked() or self.belt_model() == number:
                self.compute_estimates(number)
        self.update_input_range()
        self.update_model_notes()
        self.rebuild_belt_colours()

    def recompute_averaged(self):
        if self.conveyor is None:
            return
        self.averaged_inputs = LineInputs(self.averaged_reflectance(), self.wavelengths,
                                          self.conveyor["dry_reflectance"])
        for number, result in self.estimates.items():
            if result is not None:
                self.compute_estimates(number, single_too=False)
        self.update_input_range()
        self.rebuild_belt_colours()

    def model_input(self):
        return "dry_reference" if self.dry_box.isChecked() else "shoulder"

    def model(self, number):
        """The loaded model of an entry for the chosen input (loaded once), or None if its file is missing."""
        entry = self.entries[number]
        input = self.model_input()
        path = model_file(entry, input)
        if path not in self.loaded_models:
            if not path.exists():
                self.loaded_models[path] = None
            else:
                if path.suffix == ".keras":
                    self.status.showMessage("loading the neural net (TensorFlow, takes a few seconds) ...")
                    QtWidgets.QApplication.processEvents()
                self.loaded_models[path] = load(path, entry, input)
                self.loaded_models[path]["file"] = path
        return self.loaded_models[path]

    def compute_estimates(self, number, single_too=True):
        model = self.model(number)
        if model is None:
            self.estimates[number] = None
            return
        result = self.estimates.get(number) or {}
        if single_too or "single" not in result:
            result["single"] = model["estimate"](self.single_inputs)
        result["averaged"] = model["estimate"](self.averaged_inputs)
        result["error_sum"] = np.cumsum(np.abs(result["averaged"] - self.conveyor["true_moisture"]))
        self.estimates[number] = result

    def update_input_range(self):
        values = [self.averaged_inputs.get("shoulder")]
        self.dry_input_shown = self.uses_dry_reference()
        if self.dry_input_shown:
            values.append(self.averaged_inputs.get("dry_reference"))
        low, high = np.percentile(np.concatenate([v.ravel() for v in values]), [0.5, 99.5])
        spread = high - low
        self.input_plot.setYRange(min(low, 0) - 0.1 * spread, high + 0.15 * spread, padding=0)

    def uses_dry_reference(self):
        return any(self.estimates.get(number) is not None and self.model(number)["uses"] == "dry_reference"
                   for number, check in enumerate(self.model_checks) if check.isChecked())

    def update_model_notes(self):
        name = self.conveyor["name"]
        for number, note in enumerate(self.model_notes):
            model = self.model(number)
            if model is None:
                note.setText("no model file for this choice")
                continue
            trained_on = [sample.strip() for sample in model["trained_on"].split(",")]
            dry = "  ·  needs a dry reference" if model["uses"] == "dry_reference" else ""
            if name in trained_on:
                seen = "<span style='color:#e0a050'>saw this series in training</span>"
            else:
                seen = "<span style='color:#7cc47c'>never saw this series</span>"
            file = model["file"]
            file_name = f"{file.parent.parent.name} / {file.stem}" if file.suffix == ".keras" else file.stem
            note.setText(f"{file_name}<br>trained on {model['trained_on']}  ·  {seen}{dry}")

    def on_model_ticked(self, number, shown):
        if self.conveyor is None:
            return
        if shown and number not in self.estimates:
            self.compute_estimates(number)
        self.update_input_range()          # also shows or hides the dry-reference input
        self.update_curves()

    def update_curves(self):
        """Give every curve its whole data (only when estimates or ticks change, not every frame)."""
        if self.conveyor is None:
            return
        for number, check in enumerate(self.model_checks):
            result = self.estimates.get(number) if check.isChecked() else None
            if result is None:
                self.average_curves[number].setData([], [])
                self.single_curves[number].setData([], [])
                continue
            self.average_curves[number].setData(self.lines, result["averaged"])
            if self.single_box.isChecked():
                self.single_curves[number].setData(self.lines, result["single"])
            else:
                self.single_curves[number].setData([], [])
        self.shown_texts = {}       # force the readouts to be rewritten
        self.draw()

    def set_text(self, label, text):
        """Change a label only when its text changes (a change can re-lay out the window)."""
        if self.shown_texts.get(id(label)) != text:
            label.setText(text)
            self.shown_texts[id(label)] = text

    # ------------------------------------------------------------------ the belt picture

    def belt_model(self):
        """Entry number whose moisture colours the belt, or None (dip strength or picture)."""
        index = self.view_box.currentIndex()
        return index - 2 if index >= 2 else None

    def rebuild_belt_colours(self):
        """The whole belt coloured as chosen (scanned lines show it; the rest shows the plain picture)."""
        if self.conveyor is None:
            return
        coloured = self.raw_strip.copy()
        index = self.view_box.currentIndex()
        if index == 0:              # dip strength, one colour per line (averaged like the readout)
            dip = self.averaged_inputs.get("shoulder_dip")
            self.colour_lines(coloured, dip, DIP_COLOUR_SCALE, COLOUR_ALPHA["dip"])
            self.colour_bar.setColorMap(pg.colormap.get("viridis"))
            self.colour_bar.setLevels(DIP_COLOUR_SCALE)
            self.colour_bar.axis.setLabel("dip strength (1 - R / shoulder curve, 960-980 nm)")
            self.colour_bar.show()
        elif index >= 2:            # moisture of a model, one colour per line
            number = index - 2
            if self.estimates.get(number) is None:
                self.compute_estimates(number)
            result = self.estimates.get(number)
            if result is not None:
                self.colour_lines(coloured, result["averaged"], MOISTURE_AXIS, COLOUR_ALPHA["moisture"])
            self.colour_bar.setColorMap(pg.colormap.get("viridis"))
            self.colour_bar.setLevels(MOISTURE_AXIS)
            self.colour_bar.axis.setLabel("estimated moisture (%)")
            self.colour_bar.show()
        else:                       # plain picture
            self.colour_bar.hide()
        self.coloured_strip = coloured
        self.update_curves()

    def colour_lines(self, coloured, values, scale, alpha):
        """Colour the material of every line by its value (viridis: purple low/dry, yellow high/wet)."""
        colours = pg.colormap.get("viridis").getLookupTable(0, 1, 256, alpha=False)
        low, high = scale
        level = np.clip((np.nan_to_num(values, nan=low) - low) / (high - low) * 255, 0, 255).astype(int)
        per_line = np.zeros((self.raw_strip.shape[1], 3))
        per_line[self.margin:self.margin + self.n] = colours[level]
        rows, columns = np.nonzero(self.strip_mask)
        coloured[rows, columns] = ((1 - alpha) * self.raw_strip[rows, columns]
                                   + alpha * per_line[columns]).astype(np.uint8)

    # ------------------------------------------------------------------ playing

    def show_speed(self):
        self.speed_label.setText(f"{speed_from_slider(self.speed_slider.value()):.0f} lines/s")

    def toggle_play(self):
        if not self.playing and self.position >= self.n - 1:
            self.position = -1.0
        self.playing = not self.playing
        self.play_button.setText("Pause" if self.playing else "Play")

    def restart(self, play=True):
        self.position = -1.0
        self.playing = play
        self.play_button.setText("Pause" if play else "Play")
        self.draw()

    def seek(self, line):
        if self.conveyor is None:
            return
        self.position = float(np.clip(int(round(line)), -1, self.n - 1))
        self.draw()

    def step(self, lines):
        self.playing = False
        self.play_button.setText("Play")
        self.seek(self.position + lines)

    def on_click(self, event):
        view = self.moisture_plot.vb
        if view.sceneBoundingRect().contains(event.scenePos()):
            self.seek(view.mapSceneToView(event.scenePos()).x())

    def tick(self):
        now = time.perf_counter()
        elapsed, self.last_tick = now - self.last_tick, now
        if not self.playing or self.conveyor is None:
            return
        before = int(self.position)
        self.position = min(self.position + elapsed * speed_from_slider(self.speed_slider.value()), self.n - 1)
        if self.position >= self.n - 1:
            self.playing = False
            self.play_button.setText("Play")
        if int(self.position) != before:
            self.draw()

    # ------------------------------------------------------------------ drawing

    def draw(self):
        if self.conveyor is None or not hasattr(self, "coloured_strip"):
            return
        line = int(self.position)            # last scanned line, -1 = none yet
        shown = slice(0, line + 1)

        # Belt: the part around the scan line; scanned lines (left of it) coloured
        start = line + 1 + self.margin - VISIBLE_LINES // 2      # the scan line sits at view column VISIBLE_LINES // 2
        columns = np.arange(start, start + VISIBLE_LINES)
        scanned = (columns <= line + self.margin)[None, :, None]
        view = np.where(scanned, self.coloured_strip[:, start:start + VISIBLE_LINES],
                        self.raw_strip[:, start:start + VISIBLE_LINES])
        self.belt_image.setImage(view, autoLevels=False, levels=(0, 255))

        # Moisture curves: only the cover over the unscanned part moves
        self.future_cover.setRect(line + 0.5, -1e4, self.n + 1e4, 2e4)
        for number, check in enumerate(self.model_checks):
            result = self.estimates.get(number) if check.isChecked() else None
            if not check.isChecked():
                text = ""
            elif result is None:
                text = "–"
            else:
                text = self.readout_text(result, line)
            self.set_text(self.model_readouts[number], text)
        self.now_line.setValue(max(line, 0))

        # Header and timeline
        true_moisture = self.conveyor["true_moisture"][max(line, 0)]
        item = self.conveyor["labels"][self.conveyor["item_of_line"][max(line, 0)]]
        self.set_text(self.title, f"{self.conveyor['name']}  ·  {item}")
        self.set_text(self.true_label, f"true moisture {true_moisture:.1f} %")
        self.timeline.blockSignals(True)
        self.timeline.setValue(max(line, 0))
        self.timeline.blockSignals(False)
        self.set_text(self.timeline_label, f"line {line + 1} / {self.n}")

        # Spectrum and model inputs of the current averaged lines
        if line < 0:
            for curve in (self.spectrum_curve, self.shoulder_curve, self.shoulder_input_curve, self.dry_input_curve):
                curve.setData([], [])
            self.dip_text.setText("")
            return
        spectrum = self.averaged_inputs.reflectance[line]
        curve = pls.shoulder_curve(spectrum[None, :], self.wavelengths)[0]
        bands = self.spectrum_bands
        self.spectrum_curve.setData(self.wavelengths[bands], spectrum[bands])
        self.shoulder_curve.setData(self.wavelengths[bands], curve[bands])
        dip = self.averaged_inputs.get("shoulder_dip")[line]
        self.dip_text.setText(f"last {self.average_box.value()} lines   dip strength {dip:.4f}")
        shoulder_x, input_wavelengths = pls.shoulder_spectrum(spectrum, self.wavelengths)
        self.shoulder_input_curve.setData(input_wavelengths, shoulder_x)
        if self.dry_input_shown:
            self.dry_input_curve.setData(input_wavelengths, self.averaged_inputs.get("dry_reference")[line])
        else:
            self.dry_input_curve.setData([], [])

    def readout_text(self, result, line):
        if line < 0:
            return "–"
        value = result["averaged"][line]
        wet = value > self.threshold
        colour = WET_COLOUR if wet else DRY_COLOUR
        error = result["error_sum"][line] / (line + 1)
        return (f"<span style='font-size:20px; font-weight:bold'>{value:5.1f} %</span> "
                f"<span style='color:{colour}; font-weight:bold'>{'WET' if wet else 'DRY'}</span>"
                f"<span style='color:#aaa'>   avg error {error:.1f}</span>")
