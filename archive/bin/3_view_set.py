"""
3) Graphs and data for a set of images.

Pick the set in the settings below (series, integration times, or a list of
ids); only images with ROIs (1_draw_rois.py) are used. Moisture, series and
step come from lab/capture_log_clean.csv.

  top left      reflectance of every image, coloured by moisture (grey = unknown)
  top right     absorbance log10(1/R), same colours
  bottom left   band ratio R(INDEX_NM[0]) / R(INDEX_NM[1]) vs moisture,
                marker colour = integration time
  bottom right  exposure check per image: white-box peak (% of full scale)
                and the % of circle pixels clipped in the worst band

Click a point (bottom left or bottom right) to highlight that image's curves.
Dotted blue lines = water bands at 740 and 970 nm.

The table is printed and saved to results_data/sets/<SET_NAME>.csv.
"""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

import hsi_common as hc

# =========================================================================== #
SERIES = "D1"          # "D1", "L1" or None (= any)
TINTS = None           # None = all, or e.g. [25, 30, 37]  (ms, from the capture header)
IMAGES = None          # a list of ids overrides SERIES / TINTS
ONLY_USABLE = True     # leave out images marked usable=False in the clean log
INDEX_NM = (900, 970)  # band ratio R(a) / R(b) for the bottom-left plot
SET_NAME = None        # name of the saved CSV; None = built from the settings
# =========================================================================== #


def select_ids(log):
    if IMAGES:
        ids = list(IMAGES)
    else:
        ids = []
        for cid in hc.list_images():
            r = log.get(cid, {})
            if SERIES and r.get("series") != SERIES:
                continue
            if TINTS:
                t = hc.fnum(r.get("tint_ms")) or hc.capture_info(cid)["tint"]
                if t not in [float(x) for x in TINTS]:
                    continue
            ids.append(cid)
    if ONLY_USABLE:
        ids = [i for i in ids if log.get(i, {}).get("usable") != "False"]
    missing = [i for i in ids if not hc.roi_path(i).exists()]
    if missing:
        print(f"skipped (no ROIs yet): {', '.join(missing)}")
    return [i for i in ids if i not in missing]


def set_name():
    if SET_NAME:
        return SET_NAME
    if IMAGES:
        return f"images_{IMAGES[0]}-{IMAGES[-1]}"
    name = SERIES or "all"
    if TINTS:
        name += "_tint" + "-".join(f"{t:g}" for t in TINTS)
    return name


def main():
    log = hc.read_log()
    ids = select_ids(log)
    if not ids:
        raise SystemExit("no images in this set (check the settings and that ROIs exist)")

    stats, rows = [], []
    for n, cid in enumerate(ids, 1):
        print(f"\rloading {cid} ({n}/{len(ids)})", end="", flush=True)
        s = hc.image_stats(cid)
        r = log.get(cid, {})
        ra, rb = (hc.at_nm(s["wl"], s["refl_mean"], nm) for nm in INDEX_NM)
        stats.append(s)
        rows.append({
            "image": cid, "series": r.get("series", ""), "step": r.get("step", ""),
            "tint_ms": s["tint"], "moisture_wb_pct": hc.fnum(r.get("moisture_wb_pct")),
            f"R{INDEX_NM[0]}": ra, f"R{INDEX_NM[1]}": rb,
            f"R{INDEX_NM[0]}/R{INDEX_NM[1]}": ra / rb if rb else np.nan,
            "R740": hc.at_nm(s["wl"], s["refl_mean"], 740),
            "white_peak_pct": s["white_peak_pct"],
            "white_clipped_bands": int(s["white_bad_band"].sum()),
            "circle_max_clipped_pct": float(s["circle_sat_pct"].max()),
        })
    print()

    # ---------------------------------------------------------------- table
    out = hc.RESULTS_DIR / "sets" / f"{set_name()}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v))
                        for k, v in r.items()})
    idx_key = f"R{INDEX_NM[0]}/R{INDEX_NM[1]}"
    print(f"{'image':>5} {'ser':>3} {'step':>4} {'tint':>5} {'moist%':>7} {idx_key:>10} "
          f"{'white%':>7} {'w.clip':>6} {'c.clip%':>7}")
    for r in rows:
        m = r["moisture_wb_pct"]
        print(f"{r['image']:>5} {r['series']:>3} {r['step']:>4} {r['tint_ms']:>5g} "
              f"{'' if m is None else f'{m:.1f}':>7} {r[idx_key]:>10.4f} {r['white_peak_pct']:>7.0f} "
              f"{r['white_clipped_bands']:>6} {r['circle_max_clipped_pct']:>7.1f}")
    print(f"saved {out}")

    # ---------------------------------------------------------------- figure
    moist = np.array([np.nan if r["moisture_wb_pct"] is None else r["moisture_wb_pct"] for r in rows])
    tints = np.array([r["tint_ms"] for r in rows])
    idx = np.array([r[idx_key] for r in rows])
    has_m = ~np.isnan(moist)
    norm = plt.Normalize(np.nanmin(moist), np.nanmax(moist)) if has_m.any() else plt.Normalize(0, 1)
    cmap = plt.cm.viridis

    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    (ax_r, ax_a), (ax_i, ax_e) = axs
    fig.subplots_adjust(left=0.06, right=0.95, top=0.9, bottom=0.08, hspace=0.3, wspace=0.2)
    curves = {}
    for s, m in zip(stats, moist):
        col = cmap(norm(m)) if not np.isnan(m) else "0.6"
        lr, = ax_r.plot(s["wl"], s["refl_mean"], color=col, lw=0.9, alpha=0.8)
        la, = ax_a.plot(s["wl"], s["abs_mean"], color=col, lw=0.9, alpha=0.8)
        curves[s["id"]] = (lr, la)
    for ax, t in ((ax_r, "reflectance (mean over circle)"), (ax_a, "absorbance log10(1/R)")):
        hc.mark_water_bands(ax)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("wavelength (nm)")
        ax.grid(alpha=0.3)
    if has_m.any():
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax_r, ax_a],
                     label="moisture (% wet basis)", fraction=0.02, pad=0.01)

    # index vs moisture
    sc = ax_i.scatter(moist[has_m], idx[has_m], c=tints[has_m], cmap="plasma", s=30,
                      edgecolor="k", lw=0.4, picker=5)
    fig.colorbar(sc, ax=ax_i, label="tint (ms)", fraction=0.04, pad=0.01)
    sc_ids = [r["image"] for r, ok in zip(rows, has_m) if ok]
    ax_i.set_xlabel("moisture (% wet basis)")
    ax_i.set_ylabel(idx_key)
    ax_i.set_title(f"band ratio {idx_key} vs moisture", fontsize=10)
    ax_i.grid(alpha=0.3)
    if not has_m.any():
        ax_i.text(0.5, 0.5, "no moisture values for this set", ha="center", transform=ax_i.transAxes)

    # exposure check
    x = np.arange(len(rows))
    ax_e.plot(x, [r["white_peak_pct"] for r in rows], "o-", ms=4, color="tab:blue",
              label="white box peak (% full scale)", picker=5)
    ax_e.plot(x, [r["circle_max_clipped_pct"] for r in rows], "s-", ms=4, color="tab:green",
              label="circle: % px clipped (worst band)", picker=5)
    ax_e.axhline(100, color="red", ls="--", lw=0.8)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([f"{r['image']}\n{r['tint_ms']:g}" for r in rows], fontsize=6)
    ax_e.set_xlabel("image / tint (ms)")
    ax_e.set_ylim(-3, 108)
    ax_e.set_title("exposure check", fontsize=10)
    ax_e.legend(fontsize=7, loc="center left")
    ax_e.grid(alpha=0.3)

    title = f"set: {set_name()}   ({len(rows)} images)"
    fig.suptitle(title, fontsize=11)

    def highlight(cid):
        for k, (lr, la) in curves.items():
            on = k == cid
            for ln in (lr, la):
                ln.set_linewidth(2.5 if on else 0.9)
                ln.set_alpha(1 if on else 0.25)
                ln.set_zorder(5 if on else 1)
        r = next(r for r in rows if r["image"] == cid)
        m = r["moisture_wb_pct"]
        fig.suptitle(f"{title}\nselected {cid}: tint {r['tint_ms']:g} ms, "
                     f"moisture {'?' if m is None else f'{m:.1f} %'}, {idx_key} = {r[idx_key]:.4f}",
                     fontsize=11)
        fig.canvas.draw_idle()

    def on_pick(e):
        i = int(e.ind[0])
        highlight(sc_ids[i] if e.artist is sc else rows[i]["image"])

    fig.canvas.mpl_connect("pick_event", on_pick)
    plt.show()


if __name__ == "__main__":
    main()
