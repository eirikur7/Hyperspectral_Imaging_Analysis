"""
1) Draw the white-reference box and the material circle on each image.

Run the file. Each capture in raw_data/ is shown as a false-colour image.

  Box mode     drag a rectangle over the WHITE reference panel
  Circle mode  click the CENTRE of the material, drag out to the radius
               (after drawing the box it switches to circle mode by itself)

  [Next >] / right arrow   save and go to the next image
  [< Prev] / left arrow    save and go back
  b / c                    box / circle mode
  (zoom/pan with the toolbar works; turn it off again before drawing)

Saved to results_data/images/<id>/rois.json (it saves only when both the box
and the circle exist). An image with no ROIs yet starts with the previous
image's box and circle, because the camera usually did not move: adjust them
or just press Next.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.widgets import Button

import hsi_common as hc

for _k in ("keymap.back", "keymap.forward"):   # free left/right/c for our own keys
    plt.rcParams[_k] = []

# =========================================================================== #
IMAGES = None        # None = every capture in raw_data/, or e.g. [f"{i:03d}" for i in range(99, 140)]
START_AT = None      # None = first image without ROIs, or an id like "120"
# =========================================================================== #


class RoiDrawer:
    def __init__(self, ids):
        self.ids = ids
        done = [i for i in ids if hc.roi_path(i).exists()]
        if START_AT in ids:
            self.k = ids.index(START_AT)
        else:
            self.k = next((n for n, i in enumerate(ids) if i not in done), 0)
        self.mode = "box"
        self.box = self.circle = None
        self.copied_from = None
        self.drag = None

        self.fig, self.ax = plt.subplots(figsize=(9, 9.6))
        self.fig.subplots_adjust(bottom=0.1, top=0.93)
        self.img = None
        self.box_patch = Rectangle((0, 0), 0, 0, fill=False, ec="deepskyblue", lw=2, visible=False)
        self.circ_patch = Circle((0, 0), 0, fill=False, ec="lime", lw=2, visible=False)
        self.ax.add_patch(self.box_patch)
        self.ax.add_patch(self.circ_patch)

        def button(x, label, cb):
            b = Button(self.fig.add_axes([x, 0.02, 0.14, 0.05]), label)
            b.on_clicked(cb)
            return b
        self.buttons = [
            button(0.05, "< Prev", lambda e: self.go(-1)),
            button(0.25, "Box (b)", lambda e: self.set_mode("box")),
            button(0.42, "Circle (c)", lambda e: self.set_mode("circle")),
            button(0.59, "Clear", lambda e: self.clear()),
            button(0.81, "Next >", lambda e: self.go(+1)),
        ]
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_press)
        c.mpl_connect("motion_notify_event", self.on_move)
        c.mpl_connect("button_release_event", self.on_release)
        c.mpl_connect("key_press_event", self.on_key)
        self.show()

    # ------------------------------------------------------------------ state
    def cid(self):
        return self.ids[self.k]

    def show(self):
        cid = self.cid()
        rgb = hc.quicklook_rgb(cid)
        if self.img is None:
            self.img = self.ax.imshow(rgb)
        else:
            self.img.set_data(rgb)
        saved = hc.load_rois(cid)
        if saved:
            self.box, self.circle = hc.roi_tuples(saved)
            self.copied_from = None
        elif self.box is not None and self.circle is not None:
            self.copied_from = self.ids[self.k - 1] if self.k else None   # keep previous image's shapes
        self.redraw()

    def set_mode(self, m):
        self.mode = m
        self.redraw()

    def clear(self):
        self.box = self.circle = None
        self.copied_from = None
        self.mode = "box"
        self.redraw()

    def save(self):
        if self.box is None or self.circle is None:
            return False
        hc.save_rois(self.cid(), self.box, self.circle, self.copied_from)
        print(f"{self.cid()}: saved {hc.roi_path(self.cid())}")
        return True

    def go(self, step):
        if not self.save():
            self.status = "draw BOTH the box and the circle before moving on"
            self.redraw(warn=True)
            return
        n = self.k + step
        if not 0 <= n < len(self.ids):
            self.redraw(msg="last image - all done" if step > 0 else "first image")
            return
        self.k = n
        self.show()

    # ------------------------------------------------------------------ drawing
    def redraw(self, warn=False, msg=None):
        if self.box is not None:
            r0, r1, c0, c1 = self.box
            self.box_patch.set_bounds(c0 - 0.5, r0 - 0.5, c1 - c0, r1 - r0)
        self.box_patch.set_visible(self.box is not None)
        if self.circle is not None:
            self.circ_patch.set_center((self.circle[1], self.circle[0]))
            self.circ_patch.set_radius(self.circle[2])
        self.circ_patch.set_visible(self.circle is not None)

        n_done = sum(hc.roi_path(i).exists() for i in self.ids)
        state = "saved" if hc.roi_path(self.cid()).exists() else (
            f"copied from {self.copied_from} (not saved yet)" if self.copied_from else "not saved")
        title = (f"{self.cid()}   ({self.k + 1}/{len(self.ids)}, {n_done} done)   "
                 f"mode: {self.mode.upper()}   [{state}]")
        if warn:
            title += f"\n{self.status}"
        elif msg:
            title += f"\n{msg}"
        self.ax.set_title(title, color="red" if warn else "black", fontsize=10)
        self.fig.canvas.draw_idle()

    def _drawing_allowed(self, e):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return e.inaxes is self.ax and e.button == 1 and not (tb and tb.mode)

    def on_press(self, e):
        if self._drawing_allowed(e):
            self.drag = (e.ydata, e.xdata)
            self.copied_from = None

    def on_move(self, e):
        if self.drag is None or e.inaxes is not self.ax:
            return
        self._update(e.ydata, e.xdata)
        self.redraw()

    def on_release(self, e):
        if self.drag is None:
            return
        if e.inaxes is self.ax:
            self._update(e.ydata, e.xdata)
        self.drag = None
        if self.mode == "box" and self.box is not None and self.circle is None:
            self.mode = "circle"
        self.redraw()

    def _update(self, y, x):
        y0, x0 = self.drag
        if self.mode == "box":
            r0, r1 = sorted((int(round(y0)), int(round(y))))
            c0, c1 = sorted((int(round(x0)), int(round(x))))
            if r1 - r0 >= 2 and c1 - c0 >= 2:
                self.box = (r0, r1, c0, c1)
        else:
            rad = int(round(((y - y0) ** 2 + (x - x0) ** 2) ** 0.5))
            if rad >= 2:
                self.circle = (int(round(y0)), int(round(x0)), rad)

    def on_key(self, e):
        if e.key == "right":
            self.go(+1)
        elif e.key == "left":
            self.go(-1)
        elif e.key == "b":
            self.set_mode("box")
        elif e.key == "c":
            self.set_mode("circle")


def main():
    ids = IMAGES or hc.list_images()
    if not ids:
        raise SystemExit(f"no captures found in {hc.RAW_DIR}")
    RoiDrawer(ids)
    plt.show()


if __name__ == "__main__":
    main()
