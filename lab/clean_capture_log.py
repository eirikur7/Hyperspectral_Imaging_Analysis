"""
Turn lab/capture_log.xlsx into a clean CSV: one row per capture in raw_data/.

    python lab/clean_capture_log.py      ->  lab/capture_log_clean.csv

Only the typed inputs of the Log sheet are used (series, start weight, water
added, final weight, integration time, image number). The sheet's computed
columns are ignored, because the Series sheet mixes mg and g and the moisture
formulas came out wrong. Everything is recomputed here.

What gets cleaned
-----------------
* Units: Series values above 100 are taken as mg and divided by 1000.
* Series sheet row 3 has no name -> it is L1 (FIXES_SERIES_ROW).
* Log rows that have weights but no image number are matched to captures by
  integration time and order (FIXES_IMAGE_FOR_ROW).
* Integration time comes from the capture header (the logged value had typos).
* Capture time comes from the camera metadata.
* Captures that are in raw_data/ but not in the log (retakes, extra shots) are
  added. Their weight is interpolated in time between the weighings around them
  (weight_source = "interpolated").
* The first images were not re-weighed for every shot: a weight equal to the
  previous shot's is marked weight_source = "not re-weighed".
* Images that are not proper shots (hand in frame, ...) get usable = False
  (UNUSABLE).
* m0 (dry meal in the dish) = first logged weight - dish tare. (For L1 the
  Series sheet says 4.995 g but dish + meal was 8.724 g -> 4.980 g in the dish.)

Moisture
--------
The "dry" meal still holds some water (INITIAL_MOISTURE, ~6 %), so its solids
are m0 * (1 - INITIAL_MOISTURE). At each capture:

    net mass         = weight - tare
    water            = net mass - solids
    moisture_wb_pct  = 100 * water / net mass      (wet basis, the usual definition)

moisture_added_pct is the same but with 0 % initial moisture, i.e. only the
water you added. It goes slightly negative at the start because the lamps dry
out the meal's own water.
"""
from __future__ import annotations

import csv
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import openpyxl

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
RAW_DIR = REPO_ROOT / "raw_data"
XLSX = LAB_DIR / "capture_log.xlsx"
OUT_CSV = LAB_DIR / "capture_log_clean.csv"

INITIAL_MOISTURE = 0.06            # moisture of the "dry" meal (wet basis); change if measured

FIXES_SERIES_ROW = {3: "L1"}        # Series sheet row -> series name (name cell was empty)
FIXES_IMAGE_FOR_ROW = {             # Log sheet row -> image number (cell was empty)
    81: 179,                        # 19.462 g, 57 ms  -> 179 is 57 ms, right after 178
    82: 182,                        # water step, 7 ms -> 182 is 7 ms
    84: 184,                        # 20.396 g, 49 ms  -> 184 is 49 ms
}
UNUSABLE = {                        # image -> reason (seen on the images; excluded from analysis)
    180: "hand in frame, dish being lifted",
    172: "dish moved / scene different (retake, not in log)",
}
PRE_SERIES_NOTE = "exposure test before the series, not in log"


# --------------------------------------------------------------------------- #
def capture_meta(cid: str) -> dict:
    """Integration time (header) and capture time (metadata) of raw_data/<cid>."""
    root = RAW_DIR / cid
    hdr = (root / "capture" / f"{cid}.hdr").read_text()
    tint = float(re.search(r"^tint\s*=\s*([\d.]+)", hdr, re.M).group(1))
    t = None
    meta = root / "metadata" / f"{cid}.xml"
    if meta.exists():
        m = re.search(r'field="datetime"[^>]*>([^<]+)<', meta.read_text())
        if m:
            t = datetime.strptime(m.group(1).strip(), "%d %b %Y %H:%M:%S %z")
    return {"tint": tint, "time": t}


def num(v):
    return float(v) if isinstance(v, (int, float)) else None


def to_g(v):
    v = num(v)
    return None if v is None else (v / 1000 if v > 100 else v)


def open_workbook():
    try:
        return openpyxl.load_workbook(XLSX, data_only=True)
    except PermissionError:                        # file open in Excel -> read a copy
        tmp = Path(tempfile.gettempdir()) / "capture_log_copy.xlsx"
        shutil.copyfile(XLSX, tmp)
        return openpyxl.load_workbook(tmp, data_only=True)


def read_series(wb) -> dict:
    out = {}
    for i, row in enumerate(wb["Series"].iter_rows(min_row=2, values_only=True), start=2):
        name = FIXES_SERIES_ROW.get(i, row[0])
        if name and num(row[2]) is not None:
            out[name] = {"tare": to_g(row[2]), "m0_sheet": to_g(row[3])}
    return out


def read_log(wb) -> list[dict]:
    rows = []
    for i, r in enumerate(wb["Log"].iter_rows(min_row=2, max_col=8, values_only=True), start=2):
        series, _step, _time, start, water, final, tint, image = r
        image = FIXES_IMAGE_FOR_ROW.get(i, image)
        final = num(final) if num(final) else None          # 0 = empty formula row
        if not series or (final is None and image is None):
            continue
        rows.append({"xlsx_row": i, "series": series, "start": num(start), "water": num(water),
                     "final": final, "tint_log": num(tint), "image": int(image) if image else None})
    return rows


# --------------------------------------------------------------------------- #
def build():
    wb = open_workbook()
    series = read_series(wb)
    log = read_log(wb)
    captures = sorted(int(p.name) for p in RAW_DIR.iterdir() if p.name.isdigit() and (p / "capture").is_dir())
    meta = {c: capture_meta(f"{c:03d}") for c in captures}
    warnings = []

    # ---- logged rows -> per-image records
    recs = []
    for r in log:
        if r["image"] is None:
            warnings.append(f"Log row {r['xlsx_row']}: weight {r['final']} g but no image number -> skipped")
            continue
        if r["image"] not in meta:
            warnings.append(f"Log row {r['xlsx_row']}: image {r['image']} not in raw_data -> skipped")
            continue
        water = r["water"] or 0.0
        note = []
        if r["water"] is None and r["start"] and r["final"] and r["final"] - r["start"] > 0.05:
            water = r["final"] - r["start"]
            note.append(f"water not logged; {water:.3f} g from final - start weight")
        m = meta[r["image"]]
        if r["tint_log"] is not None and r["tint_log"] != m["tint"]:
            note.append(f"logged tint {r['tint_log']:g} ms, header says {m['tint']:g} ms")
        recs.append({"image": r["image"], "series": r["series"], "weight_g": r["final"], "start_g": r["start"],
                     "water_added_g": water, "tint_ms": m["tint"], "time": m["time"],
                     "weight_source": "measured", "notes": note, "xlsx_row": r["xlsx_row"]})

    # ---- captures not in the log
    logged = {r["image"] for r in recs}
    by_series = {}
    for r in recs:
        by_series.setdefault(r["series"], []).append(r["image"])
    for c in captures:
        if c in logged:
            continue
        owner = next((s for s, imgs in by_series.items() if min(imgs) < c < max(imgs)), None)
        rec = {"image": c, "series": owner or "", "weight_g": None, "start_g": None, "water_added_g": 0.0,
               "tint_ms": meta[c]["tint"], "time": meta[c]["time"], "weight_source": "none",
               "notes": ["not in log"], "xlsx_row": None}
        if owner is None:
            if meta[c]["time"] and any(meta[i]["time"] and meta[i]["time"].date() == meta[c]["time"].date()
                                       and i > c for i in logged):
                rec["notes"] = [PRE_SERIES_NOTE]
            else:
                continue                                  # older, unrelated captures (000, 080-088)
        recs.append(rec)
    recs.sort(key=lambda r: r["image"])

    # ---- per series: step, shot, weights, moisture
    for s, info in series.items():
        rs = [r for r in recs if r["series"] == s]
        if not rs:
            continue
        first = rs[0]["weight_g"]
        info["m0"] = first - info["tare"]
        if info["m0_sheet"] and abs(info["m0"] - info["m0_sheet"]) > 0.005:
            warnings.append(f"{s}: Series sheet m0 = {info['m0_sheet']:.3f} g, but first weight - tare = "
                            f"{info['m0']:.3f} g -> using {info['m0']:.3f} g")
        solids = info["m0"] * (1 - INITIAL_MOISTURE)
        t0 = rs[0]["time"]
        step, shot, cum, prev = 0, 0, 0.0, None
        for k, r in enumerate(rs):
            if r["water_added_g"] > 0:
                step, shot = step + 1, 0
                cum += r["water_added_g"]
            shot += 1
            r["step"], r["shot"], r["cum_water_g"] = step, shot, cum
            if r["weight_source"] == "none":
                # interpolate in time: previous capture weight -> next row's weighing (its start weight)
                nxt = next((q for q in rs[k + 1:] if q["weight_source"] == "measured"), None)
                if prev and nxt and r["time"] and prev["time"] and nxt["time"]:
                    w1 = nxt["start_g"] if nxt["start_g"] is not None else nxt["weight_g"]
                    f = (r["time"] - prev["time"]) / (nxt["time"] - prev["time"])
                    r["weight_g"] = prev["weight_g"] + f * (w1 - prev["weight_g"])
                    r["weight_source"] = "interpolated"
            elif prev and r["water_added_g"] == 0 and r["weight_g"] == prev["weight_g"]:
                r["weight_source"] = "not re-weighed"
            if r["weight_g"] is not None:
                net = r["weight_g"] - info["tare"]
                r["net_mass_g"] = net
                r["water_g"] = net - solids
                r["moisture_wb_pct"] = 100 * (net - solids) / net
                r["moisture_added_pct"] = 100 * (net - info["m0"]) / net
            r["minutes"] = (r["time"] - t0).total_seconds() / 60 if (r["time"] and t0) else None
            prev = r if r["weight_g"] is not None else prev
    return recs, series, warnings


def write(recs):
    cols = ["image", "series", "step", "shot", "capture_time", "minutes_since_series_start", "tint_ms",
            "weight_g", "weight_source", "water_added_g", "cum_water_g", "net_mass_g", "water_g",
            "moisture_wb_pct", "moisture_added_pct", "usable", "xlsx_row", "notes"]
    f3 = lambda v, d=3: "" if v is None else f"{v:.{d}f}"
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in recs:
            w.writerow([f"{r['image']:03d}", r["series"], r.get("step", ""), r.get("shot", ""),
                        r["time"].isoformat() if r["time"] else "", f3(r.get("minutes"), 1), f"{r['tint_ms']:g}",
                        f3(r["weight_g"]), r["weight_source"], f3(r["water_added_g"]), f3(r.get("cum_water_g")),
                        f3(r.get("net_mass_g")), f3(r.get("water_g")), f3(r.get("moisture_wb_pct"), 2),
                        f3(r.get("moisture_added_pct"), 2), r["image"] not in UNUSABLE, r["xlsx_row"] or "",
                        "; ".join(r["notes"] + ([UNUSABLE[r["image"]]] if r["image"] in UNUSABLE else []))])


def main():
    recs, series, warnings = build()
    write(recs)
    for s, i in series.items():
        if "m0" in i:
            print(f"{s}: tare {i['tare']:.3f} g, dry meal m0 {i['m0']:.3f} g "
                  f"(solids {i['m0'] * (1 - INITIAL_MOISTURE):.3f} g at {100 * INITIAL_MOISTURE:g} % initial moisture)")
    for w in warnings:
        print("NOTE:", w)
    for s in series:
        rs = [r for r in recs if r["series"] == s]
        if not rs:
            continue
        print(f"\n{s}: {len(rs)} images, {max(r['step'] for r in rs) + 1} moisture levels")
        print(f"  {'step':>4} {'images':<28} {'moisture %':>16} {'tints (ms)'}")
        for st in sorted({r["step"] for r in rs}):
            g = [r for r in rs if r["step"] == st]
            mo = [r["moisture_wb_pct"] for r in g if "moisture_wb_pct" in r]
            print(f"  {st:>4} {', '.join(f'{r['image']:03d}' for r in g):<28} "
                  f"{min(mo):>6.1f} - {max(mo):>5.1f}   {', '.join(f'{r['tint_ms']:g}' for r in g)}")
    pre = [r for r in recs if not r["series"]]
    if pre:
        print(f"\nNot in any series: {', '.join(f'{r['image']:03d}' for r in pre)} ({PRE_SERIES_NOTE})")
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
