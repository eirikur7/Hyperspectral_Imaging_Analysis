"""
2) Look at one image at a time, using its white box and material circle.

Run the file (draw the ROIs first with 1_draw_rois.py). For each image:

  left   the image with the white box (blue) and material circle (green)
  raw            mean digital counts of the box, the circle and the dark
                 reference; dashed red line = saturation (4095)
  reflectance    (circle - dark) / (white box - dark), mean +- std over the
                 circle's pixels
  absorbance     log10(1 / reflectance), mean +- std
  saturation     % of pixels at 4095 in the box and the circle, per band

Red shading = bands where the white box is clipped (> SAT_LIMIT_PCT of its
pixels), so the reflectance there is not trustworthy. Dotted blue lines = water
(O-H overtone) bands at 740 and 970 nm.

  [Next >] / right arrow, [< Prev] / left arrow
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.widgets import Button

import hsi_common as hc

for _k in ("keymap.back", "keymap.forward"):   # free left/right for our own keys
    plt.rcParams[_k] = []

# =========================================================================== #
IMAGES = None        # None = every image that has ROIs, or a list of ids
START_AT = None      # None = first, or an id like "120"
# =========================================================================== #


class Viewer:
    def __init__(self, ids):
        self.ids = ids
        self.k = ids.index(START_AT) if START_AT in ids else 0
        self.log = hc.read_log()
        self.cache = {}

        self.fig = plt.figure(figsize=(16, 8.5))
        gs = self.fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1], left=0.03, right=0.98,
                                   top=0.9, bottom=0.12, wspace=0.25, hspace=0.35)
        self.ax_img = self.fig.add_subplot(gs[:, 0])
        self.ax_raw = self.fig.add_subplot(gs[0, 1])
        self.ax_ref = self.fig.add_subplot(gs[0, 2])
        self.ax_abs = self.fig.add_subplot(gs[1, 1], sharex=self.ax_raw)
        self.ax_sat = self.fig.add_subplot(gs[1, 2], sharex=self.ax_raw)

        self.b_prev = Button(self.fig.add_axes([0.35, 0.02, 0.1, 0.045]), "< Prev")
        self.b_next = Button(self.fig.add_axes([0.55, 0.02, 0.1, 0.045]), "Next >")
        self.b_prev.on_clicked(lambda e: self.go(-1))
        self.b_next.on_clicked(lambda e: self.go(+1))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.show()

    def go(self, step):
        n = self.k + step
        if 0 <= n < len(self.ids):
            self.k = n
            self.show()

    def on_key(self, e):
        if e.key == "right":
            self.go(+1)
        elif e.key == "left":
            self.go(-1)

    def stats(self, cid):
        if cid not in self.cache:
            if len(self.cache) > 6:
                self.cache.pop(next(iter(self.cache)))
            self.cache[cid] = (hc.image_stats(cid), hc.quicklook_rgb(cid))
        return self.cache[cid]

    def describe(self, cid, s):
        r = self.log.get(cid, {})
        parts = [f"image {cid}", f"tint {s['tint']:g} ms"]
        if r.get("series"):
            parts.append(f"series {r['series']} step {r.get('step', '?')} shot {r.get('shot', '?')}")
        m = hc.fnum(r.get("moisture_wb_pct"))
        if m is not None:
            parts.append(f"moisture {m:.1f} % (wet basis)")
        w = hc.fnum(r.get("weight_g"))
        if w is not None:
            parts.append(f"weight {w:.3f} g ({r.get('weight_source', '')})")
        if r.get("usable") == "False":
            parts.append("MARKED NOT USABLE")
        line2 = (f"white box: peak {s['white_peak_pct']:.0f} % of full scale, "
                 f"clipped in {int(s['white_bad_band'].sum())}/{len(s['wl'])} bands   |   "
                 f"circle: max {s['circle_sat_pct'].max():.1f} % px clipped   |   "
                 f"{s['n_white']} / {s['n_circle']} px")
        notes = r.get("notes")
        return "   ".join(parts) + "\n" + line2 + (f"\nnote: {notes}" if notes else "")

    def show(self):
        cid = self.ids[self.k]
        self.fig.suptitle(f"loading {cid} ...", fontsize=10)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        s, rgb = self.stats(cid)
        wl = s["wl"]

        for ax in (self.ax_img, self.ax_raw, self.ax_ref, self.ax_abs, self.ax_sat):
            ax.clear()

        # image
        ax = self.ax_img
        ax.imshow(rgb)
        r0, r1, c0, c1 = s["box"]
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, ec="deepskyblue", lw=1.5))
        ax.add_patch(Circle((s["circle"][1], s["circle"][0]), s["circle"][2], fill=False, ec="lime", lw=1.5))
        ax.set_title(f"{cid}  ({self.k + 1}/{len(self.ids)})", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])

        def band(ax, m, sd, color, label):
            ax.plot(wl, m, color=color, lw=1.3, label=label)
            ax.fill_between(wl, m - sd, m + sd, color=color, alpha=0.2, lw=0)

        # raw
        ax = self.ax_raw
        band(ax, s["white_mean"], s["white_std"], "tab:blue", "white box")
        band(ax, s["circle_mean"], s["circle_std"], "tab:green", "material circle")
        ax.plot(wl, s["dark_mean"], color="0.4", lw=1, label="dark ref")
        ax.axhline(hc.FULL_SCALE, color="red", ls="--", lw=1, label="saturation 4095")
        ax.set_ylim(0, hc.FULL_SCALE * 1.08)
        ax.set_title("raw mean (DN)  ± std", fontsize=10)
        ax.legend(fontsize=7, loc="lower left")

        # reflectance
        ax = self.ax_ref
        band(ax, s["refl_mean"], s["refl_std"], "tab:green", "material")
        ax.set_title("reflectance (vs white box)  ± std", fontsize=10)
        ax.set_xlim(self.ax_raw.get_xlim())

        # absorbance
        ax = self.ax_abs
        band(ax, s["abs_mean"], s["abs_std"], "tab:brown", "material")
        ax.set_title("absorbance  log10(1/R)  ± std", fontsize=10)

        # saturation
        ax = self.ax_sat
        ax.plot(wl, s["white_sat_pct"], color="tab:blue", label="white box")
        ax.plot(wl, s["circle_sat_pct"], color="tab:green", label="material circle")
        ax.axhline(hc.SAT_LIMIT_PCT, color="red", ls="--", lw=0.8, label=f"{hc.SAT_LIMIT_PCT} % limit")
        ax.set_ylim(-2, 102)
        ax.set_title("saturated pixels (%)", fontsize=10)
        ax.legend(fontsize=7, loc="upper left")

        for ax in (self.ax_raw, self.ax_ref, self.ax_abs, self.ax_sat):
            hc.shade_bands(ax, wl, s["white_bad_band"])
            hc.mark_water_bands(ax)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=8)
        for ax in (self.ax_abs, self.ax_sat):
            ax.set_xlabel("wavelength (nm)", fontsize=9)
        self.ax_ref.set_xlim(wl[0] - 2, wl[-1] + 2)
        self.ax_raw.set_xlim(wl[0] - 2, wl[-1] + 2)

        self.fig.suptitle(self.describe(cid, s), fontsize=9)
        self.fig.canvas.draw_idle()


def main():
    ids = IMAGES or [i for i in hc.list_images() if hc.roi_path(i).exists()]
    if not ids:
        raise SystemExit("no images with ROIs yet: run 1_draw_rois.py first")
    Viewer(ids)
    plt.show()


if __name__ == "__main__":
    main()
