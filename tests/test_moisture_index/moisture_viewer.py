"""
Quick, interactive moisture check for Specim IQ captures.

    python tests/test_moisture_index/moisture_viewer.py            # list captures in raw_data/
    python tests/test_moisture_index/moisture_viewer.py 082        # open the viewer for capture 082
    python tests/test_moisture_index/moisture_viewer.py 082 --save # only save the overview figure

Idea
----
Liquid water absorbs light around 970 nm. At 900 nm water hardly absorbs, so
that band tells us how bright the material is anyway (colour, shadow, distance).
Their ratio cancels brightness and keeps the water effect:

    WBI        = R900 / R970        (Water Band Index; higher = wetter)
    band depth = 1 - R970 / R900    (depth of the water dip; 0 = no dip)

940 nm is shown for comparison: it sits on the shoulder of the water dip
(and near a fat band at ~930 nm), so it reacts less than 970 nm.
These are RELATIVE values, not % moisture.

Mouse / keys in the viewer
--------------------------
  click            select a point (3x3 px average)
  drag             select a rectangle
  w                use the LAST selection as white reference (put it on the
                   white panel / white paper) -> reflectance relative to it
  r                go back to the original reflectance
  c                clear selections
  s                save figure + CSV of selections to this test's results/
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parent.parent
RAW_DIR = REPO_ROOT / "raw_data"
RESULTS_DIR = TEST_DIR / "results"          # tests never write to the main results_data/

BANDS_NM = {"R900": 900.0, "R940": 940.0, "R970": 970.0}
HALF_WIDTH_NM = 10.0                         # average bands within +-10 nm (noise reduction)

ENVI_DTYPES = {1: "u1", 2: "<i2", 3: "<i4", 4: "<f4", 5: "<f8", 12: "<u2"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def read_envi_header(hdr: Path) -> dict:
    out = {}
    for key, val in re.findall(r"^\s*([^=\n]+?)\s*=\s*(\{[^}]*\}|[^\n]*)", hdr.read_text(), flags=re.M):
        val = val.strip()
        if val.startswith("{"):
            val = [v.strip() for v in val.strip("{}").split(",") if v.strip()]
        out[key.strip().lower()] = val
    return out


def load_envi(hdr: Path):
    h = read_envi_header(hdr)
    data = next(p for p in (hdr.with_suffix(e) for e in (".raw", ".dat", ".img")) if p.exists())
    rows, cols, bands = int(h["lines"]), int(h["samples"]), int(h["bands"])
    arr = np.fromfile(data, dtype=ENVI_DTYPES[int(h["data type"])])
    inter = h.get("interleave", "bil").lower()
    if inter == "bil":
        cube = arr.reshape(rows, bands, cols).transpose(0, 2, 1)
    elif inter == "bip":
        cube = arr.reshape(rows, cols, bands)
    else:
        cube = arr.reshape(bands, rows, cols).transpose(1, 2, 0)
    return cube, np.array([float(w) for w in h["wavelength"]]), h


def orient(img):
    """Specim IQ stores the cube rotated; make up = up (matches camera previews)."""
    return np.rot90(img, k=-1, axes=(0, 1))


def load_capture(cid: str):
    """Return (reflectance cube [rows, cols, bands] float32, wavelengths, info dict)."""
    root = RAW_DIR / cid
    cap = root / "capture"
    raw, wl, h = load_envi(cap / f"{cid}.hdr")
    dark = load_envi(cap / f"DARKREF_{cid}.hdr")[0][0].astype(np.float32)   # (cols, bands)
    radiance = raw.astype(np.float32) - dark[None]

    info = {"id": cid, "tint": float(h["tint"]), "date": h.get("acquisition date", "?")}
    refl_file = root / "results" / f"REFLECTANCE_{cid}.hdr"
    if refl_file.exists():
        refl = load_envi(refl_file)[0].astype(np.float32)
        info["source"] = "camera REFLECTANCE file"
    else:
        white, _, hw = load_envi(cap / f"WHITEREF_{cid}.hdr")
        wdark = load_envi(cap / f"WHITEDARKREF_{cid}.hdr")[0][0].astype(np.float32)
        den = (white[0].astype(np.float32) - wdark) / float(hw["tint"])
        refl = (radiance / info["tint"]) / np.clip(den[None], 1e-3, None)
        info["source"] = "computed from raw + WHITEREF"
    whdr = read_envi_header(cap / f"WHITEREF_{cid}.hdr")
    info["white_date"] = whdr.get("acquisition date", "?")
    info["factory_white"] = info["white_date"] != info["date"]
    return orient(refl), orient(radiance), wl, info


# --------------------------------------------------------------------------- #
# Maths
# --------------------------------------------------------------------------- #
def band_mask(wl, nm, half=HALF_WIDTH_NM):
    m = np.abs(wl - nm) <= half
    if not m.any():
        m[np.argmin(np.abs(wl - nm))] = True
    return m


def band_images(refl, wl):
    imgs = {k: refl[..., band_mask(wl, nm)].mean(-1) for k, nm in BANDS_NM.items()}
    eps = 1e-6
    imgs["WBI"] = imgs["R900"] / (imgs["R970"] + eps)
    imgs["depth"] = 1.0 - imgs["R970"] / (imgs["R900"] + eps)
    return imgs


def rgb_preview(radiance, wl):
    idx = [int(np.argmin(np.abs(wl - x))) for x in (640, 550, 460)]
    img = radiance[..., idx]
    lo, hi = np.percentile(img, [1, 99.5], axis=(0, 1))
    return np.clip((img - lo) / (hi - lo + 1e-9), 0, 1)


def roi_stats(imgs, refl, sel):
    r0, r1, c0, c1 = sel
    out = {}
    for k in ("R900", "R940", "R970", "WBI", "depth"):
        a = imgs[k][r0:r1, c0:c1]
        out[k] = (float(np.nanmean(a)), float(np.nanstd(a)))
    out["spectrum"] = refl[r0:r1, c0:c1].reshape(-1, refl.shape[-1]).mean(0)
    out["npx"] = (r1 - r0) * (c1 - c0)
    return out


def robust_limits(a, lo=2, hi=98):
    v = np.nanpercentile(a[np.isfinite(a)], [lo, hi])
    return float(v[0]), float(v[1])


# --------------------------------------------------------------------------- #
# Viewer
# --------------------------------------------------------------------------- #
class MoistureViewer:
    def __init__(self, refl, radiance, wl, info):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RectangleSelector

        self.plt = plt
        self.refl_orig = refl
        self.refl = refl
        self.radiance = radiance
        self.wl = wl
        self.info = info
        self.sel = []           # list of (r0, r1, c0, c1)
        self.white_note = "camera white reference" + (" (FACTORY, not from this session!)" if info["factory_white"] else "")

        self.fig = plt.figure(figsize=(18, 10), layout="constrained")
        gs = self.fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.3])
        self.ax_img = {
            "RGB": self.fig.add_subplot(gs[0, 0]),
            "R900": self.fig.add_subplot(gs[0, 1]),
            "R940": self.fig.add_subplot(gs[0, 2]),
            "R970": self.fig.add_subplot(gs[0, 3]),
            "WBI": self.fig.add_subplot(gs[1, 0]),
            "depth": self.fig.add_subplot(gs[1, 1]),
        }
        self.ax_spec = self.fig.add_subplot(gs[0, 4])
        self.ax_zoom = self.fig.add_subplot(gs[1, 4])
        self.ax_txt = self.fig.add_subplot(gs[1, 2:4])
        self.ax_txt.axis("off")
        self.cbars = {}
        self.ims = {}
        self.selectors = [
            RectangleSelector(ax, self._on_select, useblit=True, button=[1], minspanx=0, minspany=0,
                              spancoords="pixels", interactive=False,
                              props=dict(edgecolor="yellow", fill=False, lw=1.5))
            for ax in self.ax_img.values()
        ]
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw_images()
        self._redraw_selections()

    # ---------------- drawing ----------------
    def _draw_images(self):
        self.imgs = band_images(self.refl, self.wl)
        rgb = rgb_preview(self.radiance, self.wl)
        titles = {
            "RGB": "True colour (preview)",
            "R900": "R900: reference (water absorbs little)",
            "R940": "R940: shoulder of water dip",
            "R970": "R970: water absorption band",
            "WBI": "WBI = R900/R970  (higher = wetter)",
            "depth": "Band depth = 1 - R970/R900",
        }
        cmaps = {"R900": "gray", "R940": "gray", "R970": "gray", "WBI": "viridis", "depth": "viridis"}
        for k, ax in self.ax_img.items():
            ax.clear()
            if k == "RGB":
                ax.imshow(rgb)
            else:
                vmin, vmax = robust_limits(self.imgs[k])
                im = ax.imshow(self.imgs[k], cmap=cmaps[k], vmin=vmin, vmax=vmax)
                if k in self.cbars:
                    self.cbars[k].update_normal(im)
                else:
                    self.cbars[k] = self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_title(titles[k], fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        self.fig.suptitle(
            f"Capture {self.info['id']}  |  reflectance: {self.white_note}  |  "
            f"bands averaged +-{HALF_WIDTH_NM:g} nm\n"
            "click = point, drag = rectangle  |  w = last selection as white ref, r = reset, c = clear, s = save",
            fontsize=10)

    def _redraw_selections(self):
        for ax in self.ax_img.values():
            for p in list(ax.patches):
                p.remove()
            for t in list(ax.texts):
                t.remove()
        self.ax_spec.clear(); self.ax_zoom.clear()
        lines = []
        hdr = f"{'#':>2} {'pixels':>6} {'R900':>8} {'R940':>8} {'R970':>8} {'WBI (mean±std)':>16} {'depth (mean±std)':>17}"
        lines.append(hdr)
        self.last_stats = []
        for i, s in enumerate(self.sel):
            col = f"C{i % 10}"
            r0, r1, c0, c1 = s
            for ax in self.ax_img.values():
                ax.add_patch(matplotlib.patches.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                                                          fill=False, ec=col, lw=2))
                ax.text(c1 + 2, r0, str(i + 1), color=col, fontsize=9, weight="bold",
                        bbox=dict(fc="white", alpha=0.7, lw=0, pad=1))
            st = roi_stats(self.imgs, self.refl, s)
            self.last_stats.append((s, st))
            self.ax_spec.plot(self.wl, st["spectrum"], color=col, label=f"#{i + 1}")
            m = (self.wl >= 850) & (self.wl <= 1000)
            r900 = st["R900"][0]
            self.ax_zoom.plot(self.wl[m], st["spectrum"][m] / (r900 + 1e-9), color=col, label=f"#{i + 1}")
            f = lambda k: f"{st[k][0]:.3f} ± {st[k][1]:.3f}"
            lines.append(f"{i + 1:>2} {st['npx']:>6} {st['R900'][0]:>8.4f} {st['R940'][0]:>8.4f} "
                         f"{st['R970'][0]:>8.4f} {f('WBI'):>16} {f('depth'):>17}")
        if not self.sel:
            lines.append("(no selection yet: click or drag on any image)")
        self.ax_txt.clear(); self.ax_txt.axis("off")
        self.ax_txt.text(0, 1, "\n".join(lines[:22]), family="monospace", fontsize=9, va="top")
        self.ax_txt.set_title("Values per selection (R = mean reflectance; ± = spread over the pixels)", fontsize=9, loc="left")

        for ax in (self.ax_spec, self.ax_zoom):
            for nm, c in zip(BANDS_NM.values(), ("0.5", "orange", "tab:blue")):
                ax.axvspan(nm - HALF_WIDTH_NM, nm + HALF_WIDTH_NM, color=c, alpha=0.15)
            ax.grid(alpha=0.3)
            if self.sel:
                ax.legend(fontsize=7, ncol=2)
        self.ax_spec.set_title("Reflectance spectrum of selections", fontsize=9)
        self.ax_spec.set_xlabel("Wavelength [nm]", fontsize=8)
        self.ax_zoom.set_title("850-1000 nm, divided by R900\n(dip at 970 = water; value at 970 = 1/WBI)", fontsize=9)
        self.ax_zoom.set_xlabel("Wavelength [nm]", fontsize=8)
        self.ax_zoom.axhline(1, color="k", lw=0.6)
        self.fig.canvas.draw_idle()

    # ---------------- events ----------------
    def _on_select(self, e1, e2):
        H, W = self.refl.shape[:2]
        x0, x1 = sorted([e1.xdata, e2.xdata]); y0, y1 = sorted([e1.ydata, e2.ydata])
        c0, c1 = int(round(x0)), int(round(x1)) + 1
        r0, r1 = int(round(y0)), int(round(y1)) + 1
        if (c1 - c0) <= 2 and (r1 - r0) <= 2:          # a click -> 3x3 point
            r, c = int(round(e2.ydata)), int(round(e2.xdata))
            r0, r1, c0, c1 = r - 1, r + 2, c - 1, c + 2
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, H), min(c1, W)
        if r1 <= r0 or c1 <= c0:
            return
        self.sel.append((r0, r1, c0, c1))
        self._redraw_selections()
        s, st = self.last_stats[-1]
        print(f"#{len(self.sel)} rows {r0}-{r1} cols {c0}-{c1} ({st['npx']} px): "
              + "  ".join(f"{k}={st[k][0]:.4f}+-{st[k][1]:.4f}" for k in ("R900", "R940", "R970", "WBI", "depth")))

    def _on_key(self, ev):
        if ev.key == "c":
            self.sel = []
            self._redraw_selections()
        elif ev.key == "w" and self.sel:
            r0, r1, c0, c1 = self.sel[-1]
            ref = self.radiance[r0:r1, c0:c1].reshape(-1, len(self.wl)).mean(0)
            self.refl = self.radiance / np.clip(ref, 1e-3, None)[None, None]
            self.white_note = f"in-scene white = selection #{len(self.sel)} (assumed 100%)"
            print(f"White reference set from selection #{len(self.sel)}")
            self._draw_images(); self._redraw_selections()
        elif ev.key == "r":
            self.refl = self.refl_orig
            self.white_note = "camera white reference" + (" (FACTORY)" if self.info["factory_white"] else "")
            self._draw_images(); self._redraw_selections()
        elif ev.key == "s":
            self.save()

    def save(self):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stem = RESULTS_DIR / f"{self.info['id']}_moisture"
        self.fig.savefig(f"{stem}.png", dpi=110)
        with open(f"{stem}_selections.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sel", "row0", "row1", "col0", "col1", "n_px", "white_ref",
                        *[f"{k}_{s}" for k in ("R900", "R940", "R970", "WBI", "depth") for s in ("mean", "std")]])
            for i, (s, st) in enumerate(self.last_stats):
                w.writerow([i + 1, *s, st["npx"], self.white_note,
                            *[v for k in ("R900", "R940", "R970", "WBI", "depth") for v in st[k]]])
        print(f"Saved {stem}.png and {stem}_selections.csv")


# --------------------------------------------------------------------------- #
def list_captures():
    caps = sorted(p.name for p in RAW_DIR.iterdir() if (p / "capture").is_dir())
    print("Captures in raw_data/:", ", ".join(caps) if caps else "(none)")
    return caps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", nargs="?", help="capture id in raw_data/, e.g. 082")
    ap.add_argument("--save", action="store_true", help="save overview figure without opening a window")
    args = ap.parse_args()

    if not args.capture:
        list_captures()
        sys.exit(0)
    if args.save:
        matplotlib.use("Agg")

    refl, radiance, wl, info = load_capture(args.capture)
    print(f"Capture {info['id']}: {refl.shape}, {wl[0]:.0f}-{wl[-1]:.0f} nm, tint {info['tint']:g} ms, "
          f"reflectance from {info['source']}")
    if info["factory_white"]:
        print(f"  NOTE: white reference is from {info['white_date']} (factory), not this session. "
              "Drag over a white object in the scene and press 'w' to use it instead.")

    v = MoistureViewer(refl, radiance, wl, info)
    if args.save:
        v.save()
    else:
        v.plt.show()


if __name__ == "__main__":
    main()
