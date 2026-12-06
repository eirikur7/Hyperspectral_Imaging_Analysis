"""
Best exposure per moisture step, for the whole hydration series.

Reads lab/capture_log_clean.csv (make it with lab/clean_capture_log.py). Each
moisture step was shot at ~3 integration times; for every step this picks the
best image with the same rule as exposure_compare.py:
no clipping on the white panel or the sample within BAND_RANGE_NM (900+ nm),
then the highest SNR.

The dish was taken out for weighing before every shot, so its position changes
slightly. The white panel and the sample are found automatically in every
image (bright blobs); results/series_rois.png shows the boxes on every image
so you can check them.

It also computes the water band index WBI = R900 / R970 (see
test_moisture_index) for every unclipped image, to see whether it follows the
weighed moisture.

Output in results/:
  series_exposure.csv      one row per image
  series_best_per_step.csv one row per moisture step (the chosen image)
  series_exposure.png      overview
  series_rois.png          detected boxes on every image
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

import exposure_compare as ec

# =========================================================================== #
SERIES = ["D1", "L1"]          # which series from the clean log to analyse
ROI_FRACTION = 0.6             # sample box = this fraction of the dish diameter (stay clear of the rim)
WHITE_MARGIN_PX = 12           # shrink the detected white panel by this much on every side
# =========================================================================== #

CLEAN_LOG = ec.REPO_ROOT / "lab" / "capture_log_clean.csv"
RESULTS_DIR = ec.RESULTS_DIR


def read_clean_log():
    with open(CLEAN_LOG, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["series"] in SERIES]
    skipped = [r["image"] for r in rows if r.get("usable", "True") != "True"]
    if skipped:
        print(f"Skipping unusable images (see notes in the clean log): {', '.join(skipped)}")
    rows = [r for r in rows if r.get("usable", "True") == "True"]
    for r in rows:
        r["step"] = int(r["step"])
        r["moisture"] = float(r["moisture_wb_pct"]) if r["moisture_wb_pct"] else np.nan
    return rows


# --------------------------------------------------------------------------- #
def detect_rois(raw, dark):
    """White panel = biggest very bright blob; sample = biggest medium-bright blob below it."""
    img = (raw.astype(np.float32) - dark).mean(-1)
    img = ndimage.uniform_filter(img / np.percentile(img, 99.5), 5)
    H, W = img.shape

    lab, n = ndimage.label(img > 0.6)
    if n == 0:
        raise RuntimeError("no white panel found")
    big = 1 + int(np.argmax(ndimage.sum(np.ones_like(img), lab, range(1, n + 1))))
    ys, xs = np.nonzero(lab == big)
    m = WHITE_MARGIN_PX
    white = (ys.min() + m, ys.max() - m, xs.min() + m, xs.max() - m)

    mask = (img > 0.15) & (img < 0.6)
    mask[: ys.max() + 15] = False                      # below the white panel
    mask = ndimage.binary_opening(mask, iterations=3)
    lab, n = ndimage.label(mask)
    if n == 0:
        raise RuntimeError("no dish found")
    big = 1 + int(np.argmax(ndimage.sum(np.ones_like(img), lab, range(1, n + 1))))
    filled = ndimage.binary_fill_holes(lab == big)
    ys, xs = np.nonzero(filled)
    cy, cx = ys.mean(), xs.mean()
    diam = 2 * np.sqrt(filled.sum() / np.pi)
    h = ROI_FRACTION * diam / 2                        # half side of the square sample box
    sample = (int(cy - h), int(cy + h), int(cx - h), int(cx + h))
    clip = lambda r: (max(r[0], 0), min(r[1], H), max(r[2], 0), min(r[3], W))
    return {"white": clip(white), "sample": clip(sample)}, diam


def band(wl, refl, nm, half=10):
    m = np.abs(wl - nm) <= half
    return float(refl[m].mean())


# --------------------------------------------------------------------------- #
def main():
    import matplotlib.pyplot as plt

    if ec.BAND_RANGE_NM is None or ec.BAND_RANGE_NM[0] < 850:
        print(f"NOTE: exposure_compare.BAND_RANGE_NM = {ec.BAND_RANGE_NM}; this script is meant for 900+ nm")
    log = read_clean_log()
    print(f"{len(log)} images in {', '.join(SERIES)}")

    res = []
    for r in log:
        loaded = ec.load_raw(r["image"])
        rois, diam = detect_rois(loaded[0], loaded[1])
        a = ec.analyse(r["image"], rois, loaded=loaded)
        wl, refl = a["wl"], a["refl"]
        out = {**r, "rois": rois, "dish_diam": diam, "a": a,
               "R900": band(wl, refl, 905), "R970": band(wl, refl, 970)}
        out["WBI"] = out["R900"] / out["R970"]
        res.append(out)
        state = "ok     " if a["valid"] else ("CLIPPED" if a["clipped"] else "BRIGHT ")
        print(f"  {r['image']} {r['series']} step {r['step']:>2} {a['info']['tint']:>3g} ms  {state} SNR {a['snr_water']:>5.0f}  WBI {out['WBI']:.3f}  "
              f"dish {diam:.0f} px")

    # best per step
    best = {}
    for x in res:
        key = (x["series"], x["step"])
        if x["a"]["valid"] and (key not in best or x["a"]["snr_water"] > best[key]["a"]["snr_water"]):
            best[key] = x
    for x in res:
        x["best"] = best.get((x["series"], x["step"])) is x
    no_valid = sorted({(x["series"], x["step"]) for x in res} - best.keys())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["image", "series", "step", "shot", "moisture_wb_pct", "weight_source", "tint_ms", "valid", "best",
            "clip_white_pct", "clip_sample_pct", "white_peak_frac", "snr_water", "R900", "R970", "WBI",
            "white_roi", "sample_roi", "dish_diam_px"]

    def row(x):
        a = x["a"]
        return [x["image"], x["series"], x["step"], x["shot"], x["moisture_wb_pct"], x["weight_source"],
                f"{a['info']['tint']:g}", a["valid"], x["best"], f"{a['white']['sat_px_pct']:.3f}",
                f"{a['sample']['sat_px_pct']:.3f}", f"{a['white']['peak_frac']:.3f}", f"{a['snr_water']:.1f}",
                f"{x['R900']:.4f}", f"{x['R970']:.4f}", f"{x['WBI']:.4f}",
                " ".join(map(str, x["rois"]["white"])), " ".join(map(str, x["rois"]["sample"])),
                f"{x['dish_diam']:.0f}"]

    with open(RESULTS_DIR / "series_exposure.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols); [w.writerow(row(x)) for x in res]
    with open(RESULTS_DIR / "series_best_per_step.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for k in sorted(best):
            w.writerow(row(best[k]))

    # ---- summary
    print(f"\nBest image per step ({ec.BAND_RANGE_NM[0]}-{ec.BAND_RANGE_NM[1]} nm, no clipping, highest SNR):")
    for s in SERIES:
        ks = sorted(k for k in best if k[0] == s)
        print(f"  {s}: " + ", ".join(f"{k[1]}:{best[k]['image']}({best[k]['a']['info']['tint']:g}ms)" for k in ks))
    if no_valid:
        print("  Steps with no unclipped image: " + ", ".join(f"{s} step {t}" for s, t in no_valid))
    clipped = [x for x in res if x["a"]["clipped"]]
    bright = [x for x in res if not x["a"]["valid"] and not x["a"]["clipped"]]
    if bright:
        print(f"  Too bright (white > {100 * ec.MAX_WHITE_PEAK_FRAC:.0f}% of full scale, not clipped): "
              + ", ".join(f"{x['image']}({x['a']['info']['tint']:g}ms)" for x in bright))
    if clipped:
        print(f"  Clipped images: {', '.join(x['image'] + f'({x['a']['info']['tint']:g}ms)' for x in clipped)}")
    v = [x for x in res if x["a"]["valid"]]
    print(f"  Longest unclipped tint: {max(x['a']['info']['tint'] for x in v):g} ms; "
          f"shortest clipped: {min((x['a']['info']['tint'] for x in clipped), default=float('nan')):g} ms")

    # ---- overview figure
    fig, ax = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")
    mk = {"D1": "o", "L1": "s"}
    a0, a1, a2, a3 = ax.ravel()
    for x in res:
        t, m = x["a"]["info"]["tint"], x["moisture"]
        col = "tab:green" if x["a"]["valid"] else "tab:red"
        a0.scatter(m, t, marker=mk.get(x["series"], "o"), c=col, s=90 if x["best"] else 30,
                   edgecolors="k" if x["best"] else "none", zorder=3)
        if x["a"]["valid"]:
            a1.scatter(t, x["a"]["snr_water"], marker=mk.get(x["series"], "o"), c=[[m / 75, 0.3, 1 - m / 75]], s=25)
    a0.set_xlabel("Moisture (wet basis, %)"); a0.set_ylabel("Integration time [ms]")
    a0.set_title("Every image: green = usable, red = clipped (900+ nm); big = chosen per step\n"
                 "circle = D1, square = L1", fontsize=10)
    a1.set_xlabel("Integration time [ms]"); a1.set_ylabel("Sample SNR 900-1000 nm")
    a1.set_title("SNR of usable images (colour: blue = dry -> red = wet)", fontsize=10)
    for s in SERIES:
        xs = [x for x in res if x["series"] == s and x["a"]["valid"]]
        a2.scatter([x["moisture"] for x in xs], [x["WBI"] for x in xs], marker=mk.get(s, "o"), s=18, alpha=0.4,
                   label=f"{s} all usable")
        bs = sorted((best[k] for k in best if k[0] == s), key=lambda x: x["moisture"])
        a2.plot([x["moisture"] for x in bs], [x["WBI"] for x in bs], marker=mk.get(s, "o"), lw=1.5,
                label=f"{s} best per step")
    a2.set_xlabel("Moisture (wet basis, %)"); a2.set_ylabel("WBI = R905 / R970")
    a2.set_title("Water band index vs weighed moisture", fontsize=10); a2.legend(fontsize=8); a2.grid(alpha=0.3)
    cmap = plt.get_cmap("coolwarm")
    for k in sorted(best):
        x = best[k]
        a3.plot(x["a"]["wl"], x["a"]["refl"] / x["R900"], color=cmap(x["moisture"] / 75),
                ls="-" if k[0] == SERIES[0] else "--", lw=1)
    a3.set_xlabel("Wavelength [nm]"); a3.set_ylabel("Reflectance / R905")
    a3.set_title(f"Best image per step, normalised at 905 nm (blue = dry, red = wet; "
                 f"solid = {SERIES[0]}, dashed = others)", fontsize=10)
    a3.grid(alpha=0.3)
    for a_ in (a0, a1):
        a_.grid(alpha=0.3)
    fig.suptitle("Hydration series: exposure per step and water signal", fontsize=12)
    fig.savefig(RESULTS_DIR / "series_exposure.png", dpi=100)

    # ---- ROI check sheet
    n = len(res); nc = 10; nr = int(np.ceil(n / nc))
    fig2, axs = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.3 * nr), layout="constrained")
    for axx, x in zip(axs.ravel(), res):
        axx.imshow(ec.stretch(x["a"]["thumb"]), cmap="gray")
        ov = np.zeros(x["a"]["sat_map"].shape + (4,)); ov[x["a"]["sat_map"]] = (1, 0, 0, 0.7)
        axx.imshow(ov)
        for name, (r0, r1, c0, c1) in x["rois"].items():
            axx.add_patch(matplotlib.patches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False,
                                                       ec=ec.ROI_COLORS[name], lw=1))
        axx.set_title(f"{x['image']} {x['series']}/{x['step']} {x['a']['info']['tint']:g}ms"
                      + (" *" if x["best"] else ""), fontsize=7,
                      color="k" if x["a"]["valid"] else "red")
        axx.set_xticks([]); axx.set_yticks([])
    for axx in axs.ravel()[n:]:
        axx.axis("off")
    fig2.suptitle("Detected boxes (blue = white, green = sample); red title / pixels = clipped; * = chosen",
                  fontsize=10)
    fig2.savefig(RESULTS_DIR / "series_rois.png", dpi=80)
    print(f"\nSaved series_exposure.csv/.png, series_best_per_step.csv, series_rois.png in {RESULTS_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
