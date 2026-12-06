"""
Which integration time (tint) gives the best image?

Compares several Specim IQ captures of the SAME scene taken with different
integration times (petri dish on a dark background, two halogen lamps, white
reference panel in the frame). Set CAPTURES below and run the file.

How "best" is decided
---------------------
Set BAND_RANGE_NM to only judge the wavelengths you use (e.g. (900, 1010) for
the water bands): clipping at other wavelengths is then ignored, which allows
a much longer tint.

1. Nothing important may clip. The sensor is 12-bit, so a raw value of 4095
   means the pixel was saturated in that band. Saturated pixels on the white
   panel break the reflectance calibration; saturated pixels on the sample
   give a wrong spectrum. A capture is only VALID if less than SAT_LIMIT_PCT
   of the white-panel and sample pixels clip in any band, AND the white panel
   stays below MAX_WHITE_PEAK_FRAC of full scale: just below clipping the
   sensor is already non-linear (the hydration series showed the water index
   drifting ~2 % when the white panel was above ~95 %).
   (Glare on the dish rim or the lamps themselves may clip; that is reported
   for the whole frame but does not disqualify the capture.)
2. Among the valid captures, the one with the highest signal-to-noise ratio
   (SNR) on the sample wins. Longer tint = more light = higher SNR, so in
   practice this is "the longest tint that does not clip".

SNR = mean signal / noise. Noise is measured from the difference between
neighbouring wavelengths of the same pixel (the spectrum is smooth over ~3 nm,
sensor noise is not), so the grainy texture of the sample does not count as
noise. Bands where the sample clips get no SNR.

The script also suggests a tint for next time: the signal grows linearly with
tint, so it scales each valid capture until the white panel would reach
TARGET_WHITE_FRAC of full scale (headroom for lamp flicker and hot spots).

Regions (ROIs)
--------------
On the first run a window opens on the first capture. Drag a rectangle, then:
  w   that rectangle is the WHITE panel        (required)
  m   that rectangle is the sample MATERIAL     (required; stay inside the dish)
  b   that rectangle is dark BACKGROUND         (optional; shows stray light)
  enter / close window   done
The ROIs are saved to results/rois.json and reused (the camera should not have
moved between captures; check the boxes on the thumbnails). Set REPICK_ROIS =
True to draw them again.

Output: results/exposure_<ids>.png and .csv
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

# =========================================================================== #
CAPTURES = [f"{i:03d}" for i in range(148, 149)]   # 091 ... 097 (capture folders in raw_data/)
SAME_ROIS_FOR_ALL = True      # False = draw ROIs on every capture (if the scene moved)
REPICK_ROIS = False           # True = ignore saved ROIs and draw new ones
SAT_LIMIT_PCT = 0.1           # max % clipped pixels allowed in white / sample ROI
TARGET_WHITE_FRAC = 0.85      # suggested tint puts the white panel at this fraction of full scale
MAX_WHITE_PEAK_FRAC = 0.90    # above this the sensor is non-linear -> capture not valid
BAND_RANGE_NM = (900, 1010)   # ONLY these wavelengths count (clipping, SNR, suggested tint); None = all
SNR_RANGE_NM = (450, 1000)    # SNR used for ranking = median over this range (within BAND_RANGE_NM)
WATER_RANGE_NM = (900, 1000)  # also reported: the moisture bands (see test_moisture_index)
# =========================================================================== #

TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parent.parent
RAW_DIR = REPO_ROOT / "raw_data"
RESULTS_DIR = TEST_DIR / "results"          # tests never write to the main results_data/
ROI_FILE = RESULTS_DIR / "rois.json"

FULL_SCALE = 4095                           # 12-bit sensor
ENVI_DTYPES = {1: "u1", 2: "<i2", 3: "<i4", 4: "<f4", 5: "<f8", 12: "<u2"}
ROI_KEYS = {"w": "white", "m": "sample", "b": "background"}
ROI_COLORS = {"white": "deepskyblue", "sample": "lime", "background": "orange"}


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


def load_raw(cid: str):
    """Return (raw DN cube uint16 [rows, cols, bands], dark line float32 [cols, bands] oriented, wl, info)."""
    cap = RAW_DIR / cid / "capture"
    raw, wl, h = load_envi(cap / f"{cid}.hdr")
    dark = load_envi(cap / f"DARKREF_{cid}.hdr")[0].astype(np.float32).mean(0)   # (cols, bands)
    info = {"id": cid, "tint": float(h["tint"]), "date": h.get("acquisition date", "?")}
    if BAND_RANGE_NM:                              # drop bands we do not care about: clipping there is fine
        keep = (wl >= BAND_RANGE_NM[0]) & (wl <= BAND_RANGE_NM[1])
        raw, dark, wl = raw[..., keep], dark[..., keep], wl[keep]
    # dark is per sensor column -> broadcast over lines BEFORE rotating, so it lines up after orient()
    return orient(raw), orient(np.broadcast_to(dark[None], raw.shape)), wl, info


# --------------------------------------------------------------------------- #
# Maths
# --------------------------------------------------------------------------- #
def crop(a, roi):
    r0, r1, c0, c1 = roi
    return a[r0:r1, c0:c1]


def noise_per_band(sig):
    """Robust noise estimate per band from neighbouring WAVELENGTHS of the same pixel.

    Texture (grains, shadows) scales a pixel's whole spectrum, so it is almost the
    same in three adjacent bands (~3 nm apart); sensor noise is independent per band.
    The second difference x[b-1] - 2 x[b] + x[b+1] cancels the smooth spectrum and
    keeps the noise, with std = s * sqrt(6). Its spread over the ROI pixels gives s.
    (Neighbouring PIXELS do not work on fish meal: its grain is pixel-sized.)
    The 1 % most extreme values on each side are clipped before taking the std.
    """
    x = sig.reshape(-1, sig.shape[-1])
    d2 = x[:, :-2] - 2 * x[:, 1:-1] + x[:, 2:]
    lo, hi = np.percentile(d2, [1, 99], axis=0)
    n = np.clip(d2, lo, hi).std(0) / np.sqrt(6)
    return np.concatenate([n[:1], n, n[-1:]])          # edge bands: copy the neighbour


def thumb_band(wl):
    """Band shown in the thumbnails: 700 nm, or the middle of BAND_RANGE_NM."""
    return int(np.argmin(np.abs(wl - (700 if wl[0] <= 700 <= wl[-1] else wl[len(wl) // 2]))))


def range_mask(wl, lo_hi):
    return (wl >= lo_hi[0]) & (wl <= lo_hi[1])


def analyse(cid, rois, loaded=None):
    """loaded = the (raw, dark, wl, info) tuple from load_raw, if the caller already has it."""
    raw, dark, wl, info = loaded if loaded is not None else load_raw(cid)
    sat = raw >= FULL_SCALE                                  # (rows, cols, bands) bool
    sig = raw.astype(np.float32) - dark                      # dark-corrected signal [DN]

    res = {"info": info, "wl": wl}
    res["sat_frame_px_pct"] = 100 * float(sat.any(-1).mean())
    res["sat_map"] = sat.any(-1)
    ithumb = thumb_band(wl)
    res["thumb"] = sig[..., ithumb]

    for name, roi in rois.items():
        s_raw, s_sig, s_sat = crop(raw, roi), crop(sig, roi), crop(sat, roi)
        npx = s_sat.shape[0] * s_sat.shape[1]
        st = {
            "npx": npx,
            "sat_px_pct": 100 * float(s_sat.any(-1).mean()),            # pixels clipped in ANY band
            "sat_band_pct": 100 * s_sat.reshape(npx, -1).mean(0),       # per band
            "mean_sig": s_sig.reshape(npx, -1).mean(0),                 # per band [DN]
            "p99_raw": np.percentile(s_raw.reshape(npx, -1), 99, axis=0),
            "noise": noise_per_band(s_sig),
        }
        st["snr"] = st["mean_sig"] / np.clip(st["noise"], 1e-3, None)
        st["snr"][st["sat_band_pct"] >= SAT_LIMIT_PCT] = np.nan       # clipped band: SNR meaningless
        st["peak_frac"] = float(st["p99_raw"].max() / FULL_SCALE)       # how close to full scale
        res[name] = st

    white, sample = res["white"], res["sample"]
    res["refl"] = sample["mean_sig"] / np.clip(white["mean_sig"], 1e-3, None)
    m = range_mask(wl, SNR_RANGE_NM)
    res["snr_med"] = float(np.nanmedian(sample["snr"][m])) if np.isfinite(sample["snr"][m]).any() else np.nan
    wm = range_mask(wl, WATER_RANGE_NM)
    res["snr_water"] = float(np.nanmedian(sample["snr"][wm])) if np.isfinite(sample["snr"][wm]).any() else np.nan
    res["snr_min"] = float(np.nanmin(sample["snr"][m])) if np.isfinite(sample["snr"][m]).any() else np.nan
    res["clipped"] = white["sat_px_pct"] >= SAT_LIMIT_PCT or sample["sat_px_pct"] >= SAT_LIMIT_PCT
    res["valid"] = not res["clipped"] and white["peak_frac"] <= MAX_WHITE_PEAK_FRAC

    # suggested tint: signal ~ tint, so scale until the white panel's brightest band hits the target
    dark_white = float(crop(dark, rois["white"]).mean())
    peak_sig = float(white["p99_raw"].max()) - dark_white
    target_sig = TARGET_WHITE_FRAC * FULL_SCALE - dark_white
    res["tint_suggest"] = info["tint"] * target_sig / peak_sig if (res["valid"] and peak_sig > 0) else np.nan
    if "background" in res:
        res["bg_ratio"] = float(np.median(res["background"]["mean_sig"][m] / np.clip(sample["mean_sig"][m], 1e-3, None)))
    del raw, sig, sat
    return res


# --------------------------------------------------------------------------- #
# ROI picking
# --------------------------------------------------------------------------- #
def stretch(img):
    """Log + percentile stretch so a dark background and bright panel are both visible."""
    v = np.log1p(np.clip(img, 0, None))
    lo, hi = np.percentile(v, [1, 99.8])
    return np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)


def pick_rois(cid):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    raw, dark, wl, info = load_raw(cid)
    ithumb = thumb_band(wl)
    img = raw[..., ithumb].astype(np.float32) - dark[..., ithumb]
    sat = (raw >= FULL_SCALE).any(-1)
    del raw
    H, W = img.shape
    rois, last = {}, {"roi": None}

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(stretch(img), cmap="gray")
    ov = np.zeros((H, W, 4)); ov[sat] = (1, 0, 0, 0.6)
    ax.imshow(ov)
    ax.set_xticks([]); ax.set_yticks([])

    def title():
        have = ", ".join(rois) or "none"
        ax.set_title(f"Capture {cid} (tint {info['tint']:g} ms)  |  red = clipped\n"
                     f"drag a box, then  w = white panel,  m = sample (inside dish),  b = background (optional)\n"
                     f"set: {have}   |   enter / close = done", fontsize=10)
        fig.canvas.draw_idle()

    def on_select(e1, e2):
        c0, c1 = sorted([int(round(e1.xdata)), int(round(e2.xdata))])
        r0, r1 = sorted([int(round(e1.ydata)), int(round(e2.ydata))])
        last["roi"] = (max(r0, 0), min(r1 + 1, H), max(c0, 0), min(c1 + 1, W))

    def on_key(ev):
        if ev.key in ROI_KEYS and last["roi"] and (last["roi"][1] - last["roi"][0]) > 2 and (last["roi"][3] - last["roi"][2]) > 2:
            name = ROI_KEYS[ev.key]
            for p in [p for p in ax.patches if p.get_gid() == name]:
                p.remove()
            r0, r1, c0, c1 = last["roi"]
            ax.add_patch(matplotlib.patches.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False,
                                                      ec=ROI_COLORS[name], lw=2, gid=name))
            rois[name] = last["roi"]
            print(f"  {name}: rows {r0}-{r1}, cols {c0}-{c1}")
            title()
        elif ev.key == "enter":
            plt.close(fig)

    sel = RectangleSelector(ax, on_select, useblit=True, button=[1], interactive=True,
                            props=dict(edgecolor="yellow", fill=False, lw=1.5))
    fig.canvas.mpl_connect("key_press_event", on_key)
    title()
    plt.show()
    del sel
    if not {"white", "sample"} <= rois.keys():
        print("Need at least a white (w) and a sample (m) ROI. Run again.")
        sys.exit(1)
    return rois


def get_rois(captures):
    saved = json.loads(ROI_FILE.read_text()) if ROI_FILE.exists() and not REPICK_ROIS else {}
    out = {}
    for i, cid in enumerate(captures):
        if cid in saved:
            out[cid] = {k: tuple(v) for k, v in saved[cid].items()}
        elif SAME_ROIS_FOR_ALL and i > 0:
            out[cid] = out[captures[0]]
        else:
            print(f"Draw ROIs on capture {cid}")
            out[cid] = pick_rois(cid)
        saved[cid] = out[cid]
    if SAME_ROIS_FOR_ALL:                          # keep all captures on the first capture's boxes
        for cid in captures[1:]:
            out[cid] = saved[cid] = out[captures[0]]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ROI_FILE.write_text(json.dumps({k: {n: list(r) for n, r in v.items()} for k, v in saved.items()}, indent=1))
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def rank(results):
    valid = [r for r in results if r["valid"]]
    return max(valid, key=lambda r: r["snr_med"]) if valid else None


def summary_lines(results, best):
    hdr = (f"{'capture':>7} {'tint':>6} {'clip white':>10} {'clip sample':>11} {'clip frame':>10} "
           f"{'white peak':>10} {'SNR':>6} {'SNR water':>9} {'SNR min':>7} {'next tint':>9}  verdict")
    lines = [hdr, "-" * len(hdr)]
    for r in results:
        w, s = r["white"], r["sample"]
        verdict = "BEST" if r is best else ("ok" if r["valid"] else ("CLIPPED" if r["clipped"] else "TOO BRIGHT"))
        if r["valid"] and w["peak_frac"] < 0.4:
            verdict += " (under-exposed)"
        nxt = f"{r['tint_suggest']:.0f}ms" if np.isfinite(r["tint_suggest"]) else "-"
        lines.append(f"{r['info']['id']:>7} {r['info']['tint']:>4g}ms {w['sat_px_pct']:>9.2f}% {s['sat_px_pct']:>10.2f}% "
                     f"{r['sat_frame_px_pct']:>9.2f}% {100 * w['peak_frac']:>9.0f}% {r['snr_med']:>6.0f} "
                     f"{r['snr_water']:>9.0f} {r['snr_min']:>7.0f} "
                     f"{nxt:>9}  {verdict}")
    lines.append("")
    wl = results[0]["wl"]
    lines.append(f"Only {wl[0]:.0f}-{wl[-1]:.0f} nm counted (BAND_RANGE_NM)")
    lines.append("clip = % of pixels saturated in any band   white peak = brightest white band / full scale")
    lines.append(f"SNR = median sample SNR {SNR_RANGE_NM[0]}-{SNR_RANGE_NM[1]} nm, water = {WATER_RANGE_NM[0]}-"
                 f"{WATER_RANGE_NM[1]} nm, min = worst band   next tint = white at {100 * TARGET_WHITE_FRAC:.0f}%")
    if best:
        lines.append(f"\n=> Best capture: {best['info']['id']} (tint {best['info']['tint']:g} ms, SNR {best['snr_med']:.0f})."
                     f"   Suggested tint for this setup: ~{best['tint_suggest']:.0f} ms "
                     f"(white panel at {100 * TARGET_WHITE_FRAC:.0f}% instead of {100 * best['white']['peak_frac']:.0f}%)")
        sugg = np.array([r["tint_suggest"] for r in results if np.isfinite(r["tint_suggest"])])
        if len(sugg) > 1 and sugg.max() > 1.5 * sugg.min():
            lines.append("   NOTE: the captures disagree on the suggested tint -> the light changed between "
                         "captures (lamps moved / warming up / room light?)")
    else:
        lines.append(f"\n=> No valid capture: every one clips the white panel or the sample. Use a shorter tint.")
    if any("bg_ratio" in r for r in results):
        lines.append("Background / sample signal: " + ", ".join(
            f"{r['info']['id']}: {100 * r['bg_ratio']:.1f}%" for r in results if "bg_ratio" in r)
            + "   (high = stray light / reflections from the lamps)")
    return lines


def plot(results, rois, best, lines):
    import matplotlib.pyplot as plt

    n = len(results)
    fig = plt.figure(figsize=(max(16, 3.2 * n), 15), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.15, 0.55])
    g_top = gs[0].subgridspec(1, n)
    g_mid = gs[1].subgridspec(1, 4)
    wl = results[0]["wl"]

    # thumbnails with clipped pixels in red and the ROIs
    for i, r in enumerate(results):
        ax = fig.add_subplot(g_top[0, i])
        ax.imshow(stretch(r["thumb"]), cmap="gray")
        ov = np.zeros(r["sat_map"].shape + (4,)); ov[r["sat_map"]] = (1, 0, 0, 0.7)
        ax.imshow(ov)
        for name, (r0, r1, c0, c1) in rois[r["info"]["id"]].items():
            ax.add_patch(matplotlib.patches.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False,
                                                      ec=ROI_COLORS[name], lw=1.5))
        tag = "  BEST" if r is best else ("" if r["valid"] else "  CLIPPED")
        ax.set_title(f"{r['info']['id']}: tint {r['info']['tint']:g} ms{tag}", fontsize=10,
                     color="green" if r is best else ("k" if r["valid"] else "red"),
                     weight="bold" if r is best else "normal")
        ax.set_xticks([]); ax.set_yticks([])

    a_w, a_sat, a_snr, a_ref = (fig.add_subplot(g_mid[0, j]) for j in range(4))
    for i, r in enumerate(results):
        c = f"C{i % 10}"
        lab = f"{r['info']['id']} ({r['info']['tint']:g} ms)"
        lw = 2.5 if r is best else 1.2
        a_w.plot(wl, r["white"]["p99_raw"], color=c, lw=lw, label=lab)
        a_sat.plot(wl, r["white"]["sat_band_pct"], color=c, lw=lw, label=f"{lab} white")
        a_sat.plot(wl, r["sample"]["sat_band_pct"], color=c, lw=lw, ls="--", label=f"{lab} sample")
        a_snr.plot(wl, r["sample"]["snr"], color=c, lw=lw, label=lab)
        a_ref.plot(wl, r["refl"], color=c, lw=lw, ls="-" if r["valid"] else ":", label=lab)

    a_w.axhline(FULL_SCALE, color="r", lw=1); a_w.text(wl[0], FULL_SCALE, " saturation", color="r", va="bottom", fontsize=8)
    a_w.axhline(TARGET_WHITE_FRAC * FULL_SCALE, color="g", lw=0.8, ls="--")
    a_w.set_title("White panel, raw DN (99th percentile)\nmust stay below the red line", fontsize=9)
    a_sat.set_title("% clipped pixels per band\n(solid = white panel, dashed = sample)", fontsize=9)
    a_snr.set_title("Sample SNR per band (higher = cleaner)", fontsize=9)
    a_snr.set_yscale("log")
    a_ref.set_title("Sample reflectance (relative to white panel)\nshould agree between valid captures; dotted = clipped",
                    fontsize=9)
    for ax in (a_w, a_sat, a_snr, a_ref):
        ax.set_xlabel("Wavelength [nm]", fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    for ax in (a_snr, a_ref):
        for rng, col in ((SNR_RANGE_NM, "0.5"), (WATER_RANGE_NM, "tab:blue")):
            ax.axvspan(*rng, color=col, alpha=0.07)
        ax.set_xlim(wl[0] - 3, wl[-1] + 3)

    a_txt = fig.add_subplot(gs[2]); a_txt.axis("off")
    a_txt.text(0, 1, "\n".join(lines), family="monospace", fontsize=9, va="top")
    fig.suptitle("Exposure comparison: which integration time is best?   "
                 "(red = clipped pixels; boxes: blue = white, green = sample, orange = background)", fontsize=11)
    return fig


def save_csv(results, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["capture", "tint_ms", "valid", "best", "clip_white_pct", "clip_sample_pct", "clip_frame_pct",
                    "white_peak_frac", "snr_median", "snr_water", "snr_min", "tint_suggest_ms", "bg_ratio"])
        best = rank(results)
        for r in results:
            w.writerow([r["info"]["id"], r["info"]["tint"], r["valid"], r is best,
                        f"{r['white']['sat_px_pct']:.3f}", f"{r['sample']['sat_px_pct']:.3f}",
                        f"{r['sat_frame_px_pct']:.3f}", f"{r['white']['peak_frac']:.3f}",
                        f"{r['snr_med']:.1f}", f"{r['snr_water']:.1f}", f"{r['snr_min']:.1f}",
                        f"{r['tint_suggest']:.1f}", f"{r.get('bg_ratio', float('nan')):.4f}"])
        w.writerow([])
        w.writerow(["wavelength_nm", *[f"snr_{r['info']['id']}" for r in results],
                    *[f"refl_{r['info']['id']}" for r in results]])
        for j, nm in enumerate(results[0]["wl"]):
            w.writerow([f"{nm:.2f}", *[f"{r['sample']['snr'][j]:.2f}" for r in results],
                        *[f"{r['refl'][j]:.4f}" for r in results]])


# --------------------------------------------------------------------------- #
def main():
    missing = [c for c in CAPTURES if not (RAW_DIR / c / "capture").is_dir()]
    if missing:
        caps = sorted(p.name for p in RAW_DIR.iterdir() if (p / "capture").is_dir())
        print(f"Not found in {RAW_DIR}: {', '.join(missing)}\nCaptures there: {', '.join(caps) or '(none)'}")
        sys.exit(1)

    rois = get_rois(CAPTURES)
    results = []
    for cid in CAPTURES:
        print(f"Analysing {cid} ...")
        results.append(analyse(cid, rois[cid]))
    results.sort(key=lambda r: r["info"]["tint"])

    best = rank(results)
    lines = summary_lines(results, best)
    print("\n" + "\n".join(lines))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / f"exposure_{'-'.join(r['info']['id'] for r in results)}"
    fig = plot(results, rois, best, lines)
    fig.savefig(f"{stem}.png", dpi=100)
    save_csv(results, f"{stem}.csv")
    print(f"\nSaved {stem}.png and {stem}.csv")
    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    main()
