"""
1) Draw the white-reference box and the material circle on the images you want.

Run the file. Each capture in data/images_raw/ is shown as a false-colour image. You
can flip through freely: an image only gets ROIs if you draw them or press
Save, so images that are not part of the set are simply skipped.

  Edit         drag INSIDE a box/circle to move it, drag its EDGE/RIM to
               resize it (box edges or corners; the cursor shows which)
  Draw new     drag in empty space:
                 box mode     a rectangle over the WHITE reference panel
                 circle mode  from the CENTRE of the material out to the radius
               (after drawing a new box it switches to circle mode by itself)

  [Next >] / right arrow   go to the next image
  [< Prev] / left arrow    go back
                           (if you drew/moved/resized on this image, it is saved first)
  [Save] / enter           save what is shown (e.g. accept a suggestion)
  [Clear] / delete         remove the shapes, and the saved ROIs of this image
  b / c                    box / circle mode (for drawing a new shape)
  (zoom/pan with the toolbar works; turn it off again before drawing)

Saved to data/rois.json (only when both the box and the
circle exist). An image without ROIs shows the last used box and circle as a
DASHED suggestion: it is NOT saved unless you press Save or adjust a shape.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.widgets import Button

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "helpers" can be imported
from helpers import hsi_loading, hsi_rois

for _k in ("keymap.back", "keymap.forward"):   # free left/right/c for our own keys
    plt.rcParams[_k] = []

# =========================================================================== #
IMAGES = None        # None = every capture in data/images_raw/, or e.g. [f"{i:03d}" for i in range(99, 140)]
START_AT = "185"     # id to start at, or None = the image after the last one with ROIs
# =========================================================================== #


class RoiDrawer:
    def __init__(self, ids):
        self.ids = ids
        if START_AT in ids:
            self.k = ids.index(START_AT)
        else:
            done = [n for n, i in enumerate(ids) if hsi_rois.has_rois(i)]
            self.k = min(done[-1] + 1, len(ids) - 1) if done else 0
        self.mode = "box"
        self.box = self.circle = None   # shapes shown on the current image
        self.source = None              # image the shown shapes came from (None = this image)
        self.dirty = False              # drawn/changed on this image, not saved yet
        self.last_saved = None          # (box, circle, id) of the last image with ROIs -> suggestion
        self.drag = None

        self.fig, self.ax = plt.subplots(figsize=(9, 9.6))
        self.fig.subplots_adjust(bottom=0.1, top=0.93)
        self.img = None
        self.box_patch = Rectangle((0, 0), 0, 0, fill=False, ec="deepskyblue", lw=2, visible=False)
        self.circ_patch = Circle((0, 0), 0, fill=False, ec="lime", lw=2, visible=False)
        self.ax.add_patch(self.box_patch)
        self.ax.add_patch(self.circ_patch)

        def button(x, label, cb):
            b = Button(self.fig.add_axes([x, 0.02, 0.13, 0.05]), label)
            b.on_clicked(cb)
            return b
        self.buttons = [
            button(0.03, "< Prev", lambda e: self.go(-1)),
            button(0.19, "Box (b)", lambda e: self.set_mode("box")),
            button(0.34, "Circle (c)", lambda e: self.set_mode("circle")),
            button(0.49, "Save (enter)", lambda e: self.save_shown()),
            button(0.64, "Clear (del)", lambda e: self.clear()),
            button(0.84, "Next >", lambda e: self.go(+1)),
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

    def show(self, msg=None):
        cid = self.cid()
        rgb = hsi_loading.make_rgb_picture(cid)
        if self.img is None:
            self.img = self.ax.imshow(rgb)
        else:
            self.img.set_data(rgb)
        saved = hsi_rois.load_rois(cid)
        if saved:
            self.box, self.circle = hsi_rois.white_box_and_circle(saved)
            self.source = None
            self.last_saved = (self.box, self.circle, cid)
        elif self.last_saved:
            self.box, self.circle, self.source = self.last_saved      # dashed suggestion
        else:
            self.box = self.circle = self.source = None
        self.dirty = False
        self.mode = "box" if self.box is None else "circle" if self.circle is None else self.mode
        self.redraw(msg=msg)

    def set_mode(self, m):
        self.mode = m
        self.redraw()

    def clear(self):
        if hsi_rois.delete_rois(self.cid()):
            print(f"{self.cid()}: ROIs removed")
        if self.last_saved and self.last_saved[2] == self.cid():   # fall back to an earlier image's ROIs
            prev = next((i for i in reversed(self.ids[:self.k]) if hsi_rois.has_rois(i)), None)
            self.last_saved = (*hsi_rois.white_box_and_circle(hsi_rois.load_rois(prev)), prev) if prev else None
        self.box = self.circle = None
        self.source = None
        self.dirty = False
        self.mode = "box"
        self.redraw(msg="cleared - this image has no ROIs")

    def save_shown(self):
        if self.box is None or self.circle is None:
            self.redraw(warn="draw both the box and the circle first")
            return
        hsi_rois.save_rois(self.cid(), self.box, self.circle, self.source)
        print(f"{self.cid()}: saved to {hsi_rois.ROIS_FILE}")
        self.source = None
        self.last_saved = (self.box, self.circle, self.cid())
        self.dirty = False
        self.redraw(msg="saved")

    def go(self, step):
        msg = None
        if self.dirty:
            if self.box is not None and self.circle is not None:
                self.save_shown()
                msg = f"{self.cid()} saved"
            else:
                msg = f"{self.cid()} NOT saved (it needs both a box and a circle)"
        n = self.k + step
        if not 0 <= n < len(self.ids):
            self.redraw(msg="last image" if step > 0 else "first image")
            return
        self.k = n
        self.show(msg=msg)

    # ------------------------------------------------------------------ drawing
    def redraw(self, warn=None, msg=None):
        suggestion = self.source is not None and not self.dirty
        for patch in (self.box_patch, self.circ_patch):
            patch.set_linestyle("--" if suggestion else "-")
            patch.set_linewidth(1.5 if suggestion else 2)
        if self.box is not None:
            r0, r1, c0, c1 = self.box
            self.box_patch.set_bounds(c0 - 0.5, r0 - 0.5, c1 - c0, r1 - r0)
        self.box_patch.set_visible(self.box is not None)
        if self.circle is not None:
            self.circ_patch.set_center((self.circle[1], self.circle[0]))
            self.circ_patch.set_radius(self.circle[2])
        self.circ_patch.set_visible(self.circle is not None)

        n_done = sum(hsi_rois.has_rois(i) for i in self.ids)
        if self.dirty:
            state = "changed, saved when you move on (or press Save)"
        elif hsi_rois.has_rois(self.cid()):
            src = (hsi_rois.load_rois(self.cid()) or {}).get("copied_from")
            state = f"SAVED (unchanged copy of {src})" if src else "SAVED"
        elif suggestion:
            state = f"no ROIs - dashed = suggestion from {self.source}, Save to use"
        else:
            state = "no ROIs"
        title = (f"{self.cid()}   ({self.k + 1}/{len(self.ids)}, {n_done} with ROIs)   "
                 f"mode: {self.mode.upper()}\n[{state}]")
        if warn or msg:
            title += f"   {warn or msg}"
        self.ax.set_title(title, color="red" if warn else "black", fontsize=10)
        self.fig.canvas.draw_idle()

    def _drawing_allowed(self, e):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return e.inaxes is self.ax and e.button == 1 and not (tb and tb.mode)

    # ---- mouse: grab the rim/edge of a shape = resize, inside = move, empty space = draw new
    def _hit(self, y, x):
        """What the mouse is on: (action, extra) or None for empty space."""
        x0, x1 = self.ax.get_xlim()
        tol = 0.015 * abs(x1 - x0)                      # grab distance, scales with zoom
        if self.circle is not None:
            cr, cc, rad = self.circle
            d = ((y - cr) ** 2 + (x - cc) ** 2) ** 0.5
            if abs(d - rad) <= tol:
                return "resize_circle", None
        if self.box is not None:
            r0, r1, c0, c1 = self.box
            inside_r, inside_c = r0 - tol <= y <= r1 + tol, c0 - tol <= x <= c1 + tol
            edges = set()
            if inside_c and abs(y - r0) <= tol: edges.add("top")
            if inside_c and abs(y - r1) <= tol: edges.add("bottom")
            if inside_r and abs(x - c0) <= tol: edges.add("left")
            if inside_r and abs(x - c1) <= tol: edges.add("right")
            if edges:
                return "resize_box", edges
        if self.circle is not None and d < rad:
            return "move_circle", None
        if self.box is not None and r0 < y < r1 and c0 < x < c1:
            return "move_box", None
        return None

    def on_press(self, e):
        if not self._drawing_allowed(e):
            return
        hit = self._hit(e.ydata, e.xdata) or ("new_" + self.mode, None)
        self.drag = (e.ydata, e.xdata, hit[0], hit[1], self.box, self.circle)

    def on_move(self, e):
        if e.inaxes is not self.ax:
            return
        if self.drag is None:
            self._set_cursor(e)
            return
        self._update(e.ydata, e.xdata)
        self.redraw()

    def _set_cursor(self, e):
        try:
            from matplotlib.backend_tools import Cursors
            tb = getattr(self.fig.canvas, "toolbar", None)
            if tb and tb.mode:
                return
            hit = self._hit(e.ydata, e.xdata)
            cur = {None: Cursors.POINTER, "move_box": Cursors.MOVE, "move_circle": Cursors.MOVE}.get(
                hit and hit[0], Cursors.SELECT_REGION)
            if hit and hit[0] == "resize_box":
                cur = (Cursors.RESIZE_VERTICAL if hit[1] <= {"top", "bottom"} else
                       Cursors.RESIZE_HORIZONTAL if hit[1] <= {"left", "right"} else Cursors.SELECT_REGION)
            self.fig.canvas.set_cursor(cur)
        except Exception:
            pass

    def on_release(self, e):
        if self.drag is None:
            return
        if e.inaxes is self.ax:
            self._update(e.ydata, e.xdata)
        new_box = self.drag[2] == "new_box"
        self.drag = None
        if new_box and self.box is not None and self.circle is None:
            self.mode = "circle"
        self.redraw()

    def _update(self, y, x):
        y0, x0, action, edges, box0, circ0 = self.drag
        dy, dx = y - y0, x - x0
        if action == "new_box":
            r0, r1 = sorted((int(round(y0)), int(round(y))))
            c0, c1 = sorted((int(round(x0)), int(round(x))))
            if r1 - r0 < 2 or c1 - c0 < 2:
                return
            self.box = (r0, r1, c0, c1)
        elif action == "new_circle":
            rad = int(round((dy ** 2 + dx ** 2) ** 0.5))
            if rad < 2:
                return
            self.circle = (int(round(y0)), int(round(x0)), rad)
        elif action == "move_box":
            r0, r1, c0, c1 = box0
            dr, dc = int(round(dy)), int(round(dx))
            self.box = (r0 + dr, r1 + dr, c0 + dc, c1 + dc)
        elif action == "resize_box":
            r0, r1, c0, c1 = box0
            if "top" in edges: r0 = int(round(y))
            if "bottom" in edges: r1 = int(round(y))
            if "left" in edges: c0 = int(round(x))
            if "right" in edges: c1 = int(round(x))
            r0, r1 = sorted((r0, r1))
            c0, c1 = sorted((c0, c1))
            if r1 - r0 < 2 or c1 - c0 < 2:
                return
            self.box = (r0, r1, c0, c1)
        elif action == "move_circle":
            cr, cc, rad = circ0
            self.circle = (cr + int(round(dy)), cc + int(round(dx)), rad)
        elif action == "resize_circle":
            cr, cc, _ = circ0
            rad = int(round(((y - cr) ** 2 + (x - cc) ** 2) ** 0.5))
            if rad < 2:
                return
            self.circle = (cr, cc, rad)
        self.dirty = True

    def on_key(self, e):
        if e.key == "right":
            self.go(+1)
        elif e.key == "left":
            self.go(-1)
        elif e.key == "enter":
            self.save_shown()
        elif e.key == "delete":
            self.clear()
        elif e.key == "b":
            self.set_mode("box")
        elif e.key == "c":
            self.set_mode("circle")


def main():
    ids = IMAGES or hsi_loading.list_raw_images()
    if not ids:
        raise SystemExit(f"no captures found in {hsi_loading.RAW_IMAGES_FOLDER}")
    RoiDrawer(ids)
    plt.show()


if __name__ == "__main__":
    main()
