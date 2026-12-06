"""
Shared helpers for the scripts in this folder: loading Specim IQ captures,
reading/writing the ROIs (white box + material circle) and per-image statistics.

All coordinates are in the DISPLAYED orientation (cube rotated so up = up),
i.e. row = y (down), col = x (right), exactly as shown by 1_draw_rois.py.
"""
from __future__ import annotations

import csv
import json
import re
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "images_raw"
ROIS_JSON = REPO_ROOT / "data" / "rois.json"   # all ROIs in one file: {image id: rois}
LOG_CSV = REPO_ROOT / "data" / "images_meta" / "capture_log_clean.csv"

FULL_SCALE = 4095                              # 12-bit sensor: 4095 = saturated
PLOT_RANGE_NM = (700, 1010)                    # wavelengths loaded and plotted
WATER_BANDS_NM = {740: "740", 970: "970"}      # O-H overtone bands, marked on the plots
SAT_LIMIT_PCT = 0.1                            # white box clipping above this % in a band -> band marked bad

ENVI_DTYPES = {1: "u1", 2: "<i2", 3: "<i4", 4: "<f4", 5: "<f8", 12: "<u2"}


# --------------------------------------------------------------------------- #
# Finding images / log
# --------------------------------------------------------------------------- #
def list_images() -> list[str]:
    """All capture ids in data/images_raw/ that have a cube."""
    return sorted(p.name for p in RAW_DIR.iterdir()
                  if p.is_dir() and (p / "capture" / f"{p.name}.hdr").exists())


def read_log() -> dict[str, dict]:
    """lab/capture_log_clean.csv as {image id: row dict} (empty if the file is missing)."""
    if not LOG_CSV.exists():
        return {}
    with open(LOG_CSV, newline="", encoding="utf-8") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def fnum(s):
    """CSV string -> float, or None if empty."""
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# ENVI loading
# --------------------------------------------------------------------------- #
def read_envi_header(hdr: Path) -> dict:
    out = {}
    for key, val in re.findall(r"^\s*([^=\n]+?)\s*=\s*(\{[^}]*\}|[^\n]*)", hdr.read_text(), flags=re.M):
        val = val.strip()
        if val.startswith("{"):
            val = [v.strip() for v in val.strip("{}").split(",") if v.strip()]
        out[key.strip().lower()] = val
    return out


def _memmap(hdr: Path):
    """Memory-mapped cube in file layout + header. BIL -> shape (lines, bands, samples)."""
    h = read_envi_header(hdr)
    data = next(p for p in (hdr.with_suffix(e) for e in (".raw", ".dat", ".img")) if p.exists())
    rows, cols, bands = int(h["lines"]), int(h["samples"]), int(h["bands"])
    if h.get("interleave", "bil").lower() != "bil":
        raise ValueError(f"{hdr.name}: only BIL interleave supported (Specim IQ default)")
    mm = np.memmap(data, dtype=ENVI_DTYPES[int(h["data type"])], mode="r",
                   offset=int(h.get("header offset", 0)), shape=(rows, bands, cols))
    return mm, h


def orient(img):
    """Specim IQ stores the cube rotated; make up = up (matches camera previews)."""
    return np.rot90(img, k=-1, axes=(0, 1))


def wavelengths(cid: str) -> np.ndarray:
    h = read_envi_header(RAW_DIR / cid / "capture" / f"{cid}.hdr")
    return np.array([float(w) for w in h["wavelength"]])


def load_cube(cid: str, wl_range=PLOT_RANGE_NM):
    """Raw cube (uint16, oriented, [rows, cols, bands]), matching dark (float32, same shape),
    wavelengths and header, only for bands inside wl_range."""
    cap = RAW_DIR / cid / "capture"
    mm, h = _memmap(cap / f"{cid}.hdr")
    wl = np.array([float(w) for w in h["wavelength"]])
    keep = np.ones(wl.size, bool) if wl_range is None else (wl >= wl_range[0]) & (wl <= wl_range[1])
    raw = np.ascontiguousarray(mm[:, keep, :].transpose(0, 2, 1))          # (lines, samples, bands)
    dmm, _ = _memmap(cap / f"DARKREF_{cid}.hdr")
    dark = np.asarray(dmm[:, keep, :], np.float32).mean(0).T                 # (samples, bands)
    # dark is per sensor sample -> broadcast over lines BEFORE rotating so it lines up after orient()
    dark = np.broadcast_to(dark[None], raw.shape)
    return orient(raw), orient(dark), wl[keep], h


def quicklook_rgb(cid: str, rgb_nm=(640, 550, 460)) -> np.ndarray:
    """Oriented false-colour RGB (float 0..1) from three bands, for drawing on."""
    mm, h = _memmap(RAW_DIR / cid / "capture" / f"{cid}.hdr")
    wl = np.array([float(w) for w in h["wavelength"]])
    chans = []
    for nm in rgb_nm:
        b = np.asarray(mm[:, int(np.argmin(np.abs(wl - nm))), :], np.float32)
        lo, hi = np.percentile(b, [1, 99.5])
        chans.append(np.clip((b - lo) / max(hi - lo, 1), 0, 1))
    return orient(np.stack(chans, -1)) ** 0.7


def capture_info(cid: str) -> dict:
    h = read_envi_header(RAW_DIR / cid / "capture" / f"{cid}.hdr")
    return {"tint": fnum(h.get("tint"))}


# --------------------------------------------------------------------------- #
# ROIs
# --------------------------------------------------------------------------- #
def _read_all_rois() -> dict:
    return json.loads(ROIS_JSON.read_text()) if ROIS_JSON.exists() else {}


def _write_all_rois(all_rois: dict):
    ROIS_JSON.write_text(json.dumps(dict(sorted(all_rois.items())), indent=2))


def has_rois(cid: str) -> bool:
    return cid in _read_all_rois()


def load_rois(cid: str) -> dict | None:
    return _read_all_rois().get(cid)


def delete_rois(cid: str) -> bool:
    """Remove the ROIs of one image. Returns True if there were any."""
    all_rois = _read_all_rois()
    if cid not in all_rois:
        return False
    del all_rois[cid]
    _write_all_rois(all_rois)
    return True


def save_rois(cid: str, box, circle, copied_from=None):
    """box = (row0, row1, col0, col1); circle = (row, col, radius). Pixel coords, displayed orientation."""
    d = {
        "image": cid,
        "white_box": {"row0": int(box[0]), "row1": int(box[1]), "col0": int(box[2]), "col1": int(box[3])},
        "material_circle": {"row": int(circle[0]), "col": int(circle[1]), "radius": int(circle[2])},
        "coords": "pixels, displayed orientation (cube rotated 90 deg clockwise), row = down, col = right",
        "saved": datetime.now().isoformat(timespec="seconds"),
    }
    if copied_from:
        d["copied_from"] = copied_from
    all_rois = _read_all_rois()
    all_rois[cid] = d
    _write_all_rois(all_rois)


def roi_tuples(rois: dict):
    b, c = rois["white_box"], rois["material_circle"]
    return (b["row0"], b["row1"], b["col0"], b["col1"]), (c["row"], c["col"], c["radius"])


def masks(shape, box, circle):
    """Boolean masks (rows, cols) for the white box and the material circle."""
    rr, cc = np.ogrid[:shape[0], :shape[1]]
    bm = np.zeros(shape, bool)
    bm[box[0]:box[1], box[2]:box[3]] = True
    cm = (rr - circle[0]) ** 2 + (cc - circle[1]) ** 2 <= circle[2] ** 2
    return bm, cm


# --------------------------------------------------------------------------- #
# Statistics for one image
# --------------------------------------------------------------------------- #
def image_stats(cid: str, rois: dict | None = None, wl_range=PLOT_RANGE_NM) -> dict:
    """Per-band statistics of the white box and the material circle.

    Reflectance per circle pixel = (pixel - dark) / mean(white box - dark).
    Saturated circle pixels (4095) are left out of reflectance in that band.
    """
    rois = rois or load_rois(cid)
    if rois is None:
        raise FileNotFoundError(f"no ROIs for {cid}: run 1_draw_rois.py first")
    box, circle = roi_tuples(rois)
    raw, dark, wl, h = load_cube(cid, wl_range)
    bm, cm = masks(raw.shape[:2], box, circle)

    w_raw, w_dark = raw[bm].astype(np.float32), dark[bm]
    c_raw, c_dark = raw[cm].astype(np.float32), dark[cm]
    w_sat, c_sat = w_raw >= FULL_SCALE, c_raw >= FULL_SCALE

    white_ref = (w_raw - w_dark).mean(0)
    refl = (c_raw - c_dark) / np.where(white_ref > 0, white_ref, np.nan)
    refl[c_sat] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        absorb = np.log10(1.0 / np.where(refl > 0, refl, np.nan))

    def mstd(a):                                   # all-NaN bands (fully clipped) -> NaN, no warning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(a, 0), np.nanstd(a, 0)

    r_m, r_s = mstd(refl)
    a_m, a_s = mstd(absorb)
    w_sat_pct = 100 * w_sat.mean(0)
    return {
        "id": cid, "wl": wl, "tint": fnum(h.get("tint")),
        "white_mean": w_raw.mean(0), "white_std": w_raw.std(0),
        "circle_mean": c_raw.mean(0), "circle_std": c_raw.std(0),
        "dark_mean": c_dark.mean(0),
        "white_sat_pct": w_sat_pct, "circle_sat_pct": 100 * c_sat.mean(0),
        "white_bad_band": w_sat_pct > SAT_LIMIT_PCT,
        "refl_mean": r_m, "refl_std": r_s, "abs_mean": a_m, "abs_std": a_s,
        "white_peak_pct": 100 * float(w_raw.mean(0).max()) / FULL_SCALE,
        "n_white": int(bm.sum()), "n_circle": int(cm.sum()),
        "box": box, "circle": circle,
    }


def at_nm(wl, values, nm):
    """Value at the band closest to nm."""
    return float(values[int(np.argmin(np.abs(wl - nm)))])


def mark_water_bands(ax, label=True):
    for nm, txt in WATER_BANDS_NM.items():
        ax.axvline(nm, color="tab:blue", lw=0.8, ls=":", alpha=0.7)
        if label:
            ax.text(nm, 1.0, f" {txt}", transform=ax.get_xaxis_transform(),
                    va="bottom", ha="center", fontsize=7, color="tab:blue")


def shade_bands(ax, wl, bad, color="red", alpha=0.12):
    """Shade wavelength ranges where `bad` is True."""
    if not np.any(bad):
        return
    step = np.median(np.diff(wl)) / 2
    i = 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j + 1 < len(bad) and bad[j + 1]:
                j += 1
            ax.axvspan(wl[i] - step, wl[j] + step, color=color, alpha=alpha, lw=0)
            i = j + 1
        else:
            i += 1
