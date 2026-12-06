"""
Explore a Specim IQ hyperspectral capture.

Usage (from anywhere; paths are resolved from the repo root):
    python tests/test_initial_exploration/specim_explore.py 081                # figures -> <this test>/results/081_analysis/
    python tests/test_initial_exploration/specim_explore.py 081 --interactive  # also open a click-a-pixel spectrum viewer

Captures are read from raw_data/<id>/ (the folder exactly as copied off the camera).

What the Specim IQ records
--------------------------
A *datacube*: 512 x 512 pixels x 204 wavelength bands from ~397 nm (violet)
to ~1003 nm (near-infrared). Every pixel holds a full spectrum instead of 3
RGB numbers. It is a push-broom scanner: it captures one line at a time
(~4 lines/s here), so the scene must stay still for ~2 minutes.

Files in a capture folder
  capture/081.raw            raw sensor counts (uint16), the scene
  capture/DARKREF_081.raw    one line recorded with the shutter closed (sensor offset/noise)
  capture/WHITEREF_081.raw   one line of a white reference panel (the light source spectrum)
  capture/WHITEDARKREF_...   dark frame belonging to the white reference
  results/REFLECTANCE_081.*  camera-computed reflectance = (raw-dark)/(white-whitedark)

The ENVI format is just a flat binary array + a text header, so plain numpy
reads it; the `spectral` package is optional.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
TEST_DIR = Path(__file__).resolve().parent          # tests/test_initial_exploration
REPO_ROOT = TEST_DIR.parent.parent
RAW_DIR = REPO_ROOT / "raw_data"
RESULTS_DIR = TEST_DIR / "results"                 # tests never write to the main results_data/

ENVI_DTYPES = {1: "u1", 2: "<i2", 3: "<i4", 4: "<f4", 5: "<f8", 12: "<u2"}


def read_envi_header(hdr: Path) -> dict:
    """Parse an ENVI .hdr into a dict (handles multi-line {...} values)."""
    text = hdr.read_text()
    out = {}
    for key, val in re.findall(r"^\s*([^=\n]+?)\s*=\s*(\{[^}]*\}|[^\n]*)", text, flags=re.M):
        val = val.strip()
        if val.startswith("{"):
            val = [v.strip() for v in val.strip("{}").split(",") if v.strip()]
        out[key.strip().lower()] = val
    return out


def load_envi(hdr: Path, data: Path | None = None):
    """Return (cube[rows, cols, bands], wavelengths, header)."""
    h = read_envi_header(hdr)
    if data is None:
        for ext in (".raw", ".dat", ".img", ""):
            cand = hdr.with_suffix(ext)
            if cand.exists() and cand != hdr:
                data = cand
                break
    rows, cols, bands = int(h["lines"]), int(h["samples"]), int(h["bands"])
    arr = np.fromfile(data, dtype=ENVI_DTYPES[int(h["data type"])])
    inter = h.get("interleave", "bil").lower()
    if inter == "bil":
        cube = arr.reshape(rows, bands, cols).transpose(0, 2, 1)
    elif inter == "bip":
        cube = arr.reshape(rows, cols, bands)
    else:  # bsq
        cube = arr.reshape(bands, rows, cols).transpose(1, 2, 0)
    wl = np.array([float(w) for w in h["wavelength"]])
    return cube, wl, h


def orient(img: np.ndarray) -> np.ndarray:
    """Specim IQ stores the cube rotated (datacube_angle = -90). Rotate so that
    up is up, matching the camera's own PNG previews."""
    return np.rot90(img, k=-1, axes=(0, 1))


def band_index(wl: np.ndarray, nm: float) -> int:
    return int(np.argmin(np.abs(wl - nm)))


def stretch(img: np.ndarray, lo=2, hi=98) -> np.ndarray:
    """Percentile contrast stretch to 0..1, per channel."""
    img = img.astype(np.float32)
    if img.ndim == 2:
        a, b = np.nanpercentile(img, [lo, hi])
        return np.clip((img - a) / (b - a + 1e-12), 0, 1)
    return np.dstack([stretch(img[..., i], lo, hi) for i in range(img.shape[-1])])


def composite(cube, wl, r_nm, g_nm, b_nm, lo=2, hi=98):
    idx = [band_index(wl, x) for x in (r_nm, g_nm, b_nm)]
    return stretch(cube[..., idx], lo, hi)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
# Probe points in *oriented* image coordinates (row, col). Chosen for capture 081
# (snowy field behind a window at dusk) - change them for other scenes.
DEFAULT_POINTS = {
    "snow (foreground)": (470, 256),
    "snow (middle)": (260, 256),
    "grass under thin snow": (398, 256),
    "tree outside (behind glass)": (110, 205),
    "room reflection in glass": (60, 90),
}


def fig_overview(radiance, refl, wl, out):
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    ax[0, 0].imshow(composite(radiance, wl, 640, 550, 460))
    ax[0, 0].set_title("True colour (radiance, 640/550/460 nm)")
    ax[0, 1].imshow(composite(radiance, wl, 850, 650, 550))
    ax[0, 1].set_title("Colour-infrared (radiance, NIR/red/green)\nvegetation -> red")
    ax[0, 2].imshow(stretch(radiance.mean(axis=2)), cmap="gray")
    ax[0, 2].set_title("Panchromatic (mean of all bands)")
    ax[1, 0].imshow(composite(refl, wl, 640, 550, 460))
    ax[1, 0].set_title("True colour (camera reflectance)")
    ax[1, 1].imshow(composite(refl, wl, 850, 650, 550))
    ax[1, 1].set_title("Colour-infrared (camera reflectance)")
    ax[1, 2].imshow(np.clip(refl[..., band_index(wl, 550)], 0, 1), cmap="magma", vmin=0)
    ax[1, 2].set_title("Reflectance @ 550 nm (absolute scale)")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle("Overview: radiance = raw - dark (what the sensor saw);  reflectance = radiance / white reference", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "01_overview.png", dpi=110)
    plt.close(fig)


def fig_band_gallery(radiance, wl, out):
    targets = [420, 460, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950]
    fig, ax = plt.subplots(3, 4, figsize=(16, 12))
    for a, nm in zip(ax.flat, targets):
        i = band_index(wl, nm)
        a.imshow(stretch(radiance[..., i]), cmap="gray")
        a.set_title(f"band {i}: {wl[i]:.0f} nm")
        a.axis("off")
    fig.suptitle("Single bands (each contrast-stretched on its own). Each of the 204 bands is its own greyscale image.")
    fig.tight_layout()
    fig.savefig(out / "02_band_gallery.png", dpi=90)
    plt.close(fig)


def fig_signal_check(raw, dark, white, whitedark, wl, out):
    """Is there actually signal in each band? Compare scene/white counts to dark."""
    scene_mean = raw.reshape(-1, raw.shape[-1]).mean(0)
    scene_p99 = np.percentile(raw.reshape(-1, raw.shape[-1]), 99, axis=0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(wl, white.mean(0), label="white reference (mean over line)")
    ax[0].plot(wl, scene_p99, label="scene, 99th percentile pixel")
    ax[0].plot(wl, scene_mean, label="scene, mean pixel")
    ax[0].plot(wl, dark.mean(0), "k--", label="dark reference (shutter closed)")
    ax[0].axhline(4095, color="r", lw=0.8, ls=":", label="12-bit saturation")
    ax[0].set_xlabel("Wavelength [nm]"); ax[0].set_ylabel("Raw counts")
    ax[0].set_title("Raw signal levels per band"); ax[0].legend(fontsize=8)
    ax[0].set_yscale("log")

    sig = scene_mean - dark.mean(0)
    noise = dark.std(0) + 1e-6                     # read noise from dark line
    shot = np.sqrt(np.clip(sig, 0, None))           # ~photon shot noise (counts ~ electrons, rough)
    snr = sig / np.sqrt(noise**2 + shot**2)
    ax[1].plot(wl, snr)
    ax[1].set_xlabel("Wavelength [nm]"); ax[1].set_ylabel("approx. SNR (mean pixel)")
    ax[1].set_title("Rough signal-to-noise ratio\n(low = noisy band; dusk light is weak in NIR)")
    ax[1].set_yscale("log"); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "03_signal_check.png", dpi=110)
    plt.close(fig)


def fig_point_spectra(radiance, refl, wl, points, out):
    rgb = composite(radiance, wl, 640, 550, 460)
    fig = plt.figure(figsize=(16, 6))
    a0 = fig.add_subplot(1, 3, 1)
    a1 = fig.add_subplot(1, 3, 2)
    a2 = fig.add_subplot(1, 3, 3)
    a0.imshow(rgb); a0.axis("off"); a0.set_title("Probe points (5x5 px average)")
    for k, (name, (r, c)) in enumerate(points.items()):
        col = f"C{k}"
        win = (slice(max(r - 2, 0), r + 3), slice(max(c - 2, 0), c + 3))
        a0.plot(c, r, "o", mfc="none", mec=col, ms=10, mew=2)
        a0.text(c + 8, r, name, color=col, fontsize=8, weight="bold",
                bbox=dict(fc="white", alpha=0.6, lw=0))
        a1.plot(wl, radiance[win].reshape(-1, len(wl)).mean(0), color=col, label=name)
        a2.plot(wl, refl[win].reshape(-1, len(wl)).mean(0), color=col, label=name)
    a1.set_title("Radiance (raw - dark): light arriving at the sensor")
    a1.set_xlabel("Wavelength [nm]"); a1.set_ylabel("counts")
    a2.set_title("Reflectance (camera result)")
    a2.set_xlabel("Wavelength [nm]"); a2.set_ylabel("reflectance (0-1)")
    for a in (a1, a2):
        a.grid(alpha=0.3); a.legend(fontsize=7)
        a.axvspan(700, 1003, color="0.9", zorder=-1)
        a.text(705, a.get_ylim()[1] * 0.95, "near-IR (invisible)", fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(out / "04_point_spectra.png", dpi=110)
    plt.close(fig)


def fig_indices(radiance, refl, wl, out):
    """Spectral indices: band math that highlights materials."""
    def b(c, nm):
        return c[..., band_index(wl, nm)].astype(np.float32)

    eps = 1e-6
    nir, red = b(refl, 800), b(refl, 670)
    ndvi = (nir - red) / (nir + red + eps)            # vegetation
    green = b(refl, 550)
    ndsi_vis = (green - nir) / (green + nir + eps)    # crude snow/bright-vs-NIR index
    red_edge = b(refl, 750) / (b(refl, 705) + eps)    # chlorophyll red-edge ratio

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    im = ax[0].imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)
    ax[0].set_title("NDVI = (R800 - R670)/(R800 + R670)\n> ~0.3 usually means living vegetation")
    plt.colorbar(im, ax=ax[0], fraction=0.046)
    im = ax[1].imshow(ndsi_vis, cmap="Blues", vmin=-1, vmax=1)
    ax[1].set_title("(R550 - R800)/(R550 + R800)\nvisible-vs-NIR contrast")
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    im = ax[2].imshow(np.clip(red_edge, 0, 3), cmap="viridis")
    ax[2].set_title("Red-edge ratio R750/R705\n(chlorophyll -> high)")
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "05_indices.png", dpi=110)
    plt.close(fig)


def pca(cube, n=10, sample=40000, seed=0):
    X = cube.reshape(-1, cube.shape[-1]).astype(np.float64)
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    rng = np.random.default_rng(seed)
    S = (X[rng.choice(len(X), min(sample, len(X)), replace=False)] - mu) / sd
    _, s, Vt = np.linalg.svd(S, full_matrices=False)
    var = s**2 / (s**2).sum()
    scores = ((X - mu) / sd) @ Vt[:n].T
    return scores.reshape(*cube.shape[:2], n), Vt[:n], var


def kmeans(X, k=6, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    return lab, C


def fig_pca_clusters(radiance, wl, out, k=6):
    # Drop the noisiest extreme bands before PCA/clustering.
    keep = (wl > 420) & (wl < 950)
    cube = radiance[..., keep].astype(np.float32)
    scores, comps, var = pca(cube, n=10)

    # Cluster on the first few PCs (fast, denoised), on a downsampled image.
    feat = scores[..., :6]
    lab, _ = kmeans(feat[::2, ::2].reshape(-1, 6), k=k)
    # assign full-res pixels to nearest centre
    cents = np.array([feat[::2, ::2].reshape(-1, 6)[lab == j].mean(0) for j in range(k)])
    full = ((feat.reshape(-1, 1, 6) - cents[None]) ** 2).sum(-1).argmin(1).reshape(feat.shape[:2])

    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    ax[0, 0].imshow(stretch(scores[..., :3])); ax[0, 0].set_title("PC1/PC2/PC3 as RGB")
    for i, a in enumerate([ax[0, 1], ax[0, 2]]):
        a.imshow(stretch(scores[..., i + 3]), cmap="gray"); a.set_title(f"PC{i + 4} ({var[i + 3] * 100:.2f}% var)")
    ax[1, 0].bar(np.arange(1, 11), var[:10] * 100); ax[1, 0].set_yscale("log")
    ax[1, 0].set_title("Explained variance per component [%]"); ax[1, 0].set_xlabel("PC")
    for i in range(4):
        ax[1, 1].plot(wl[keep], comps[i], label=f"PC{i + 1} ({var[i] * 100:.1f}%)")
    ax[1, 1].legend(fontsize=8); ax[1, 1].set_xlabel("Wavelength [nm]"); ax[1, 1].set_title("PC loadings (which wavelengths matter)")
    cmap = plt.get_cmap("tab10", k)
    ax[1, 2].imshow(full, cmap=cmap, interpolation="nearest"); ax[1, 2].set_title(f"Unsupervised k-means, k={k}")
    for a in [ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 2]]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "06_pca_kmeans.png", dpi=110)
    plt.close(fig)

    # Mean spectrum per cluster
    fig, a = plt.subplots(figsize=(9, 5))
    for j in range(k):
        m = full == j
        a.plot(wl, radiance[m].mean(0), color=cmap(j), label=f"cluster {j} ({m.mean() * 100:.0f}% of px)")
    a.set_xlabel("Wavelength [nm]"); a.set_ylabel("radiance [counts]"); a.legend(fontsize=8); a.grid(alpha=0.3)
    a.set_title("Mean spectrum of each k-means cluster")
    fig.tight_layout(); fig.savefig(out / "07_cluster_spectra.png", dpi=110); plt.close(fig)


def fig_reflectance_check(raw, dark, white, whitedark, refl_cam, wl, out, tint_scene, tint_white):
    """Re-derive reflectance ourselves to show what the camera does.

    R = [(raw - dark) / t_scene] / [(white - whitedark) / t_white]
    Dividing by the exposure time t makes scene and reference comparable when
    they were recorded with different integration times.
    """
    num = (raw.astype(np.float32) - dark[None].astype(np.float32)) / tint_scene
    den = (white.astype(np.float32) - whitedark.astype(np.float32)) / tint_white
    refl_me = num / np.clip(den[None], 1e-3, None)
    diff = np.nanmedian(np.abs(refl_me - refl_cam))
    fig, a = plt.subplots(figsize=(9, 5))
    r, c = 256, 256
    a.plot(wl, refl_cam[r, c], label="camera REFLECTANCE file")
    a.plot(wl, refl_me[r, c], "--", label=f"recomputed: (raw-dark)/{tint_scene:g}ms / ((white-whitedark)/{tint_white:g}ms)")
    a.set_title(f"Reflectance recomputed from raw, centre pixel (median |diff| over cube = {diff:.4f})")
    a.set_xlabel("Wavelength [nm]"); a.set_ylabel("reflectance"); a.grid(alpha=0.3); a.legend()
    fig.tight_layout(); fig.savefig(out / "08_reflectance_recomputed.png", dpi=110); plt.close(fig)
    return diff


# --------------------------------------------------------------------------- #
# Interactive viewer
# --------------------------------------------------------------------------- #
def interactive(radiance, refl, wl):
    """Click on the image to plot that pixel's spectrum. Close the window to quit."""
    rgb = composite(radiance, wl, 640, 550, 460)
    fig, (ai, a1, a2) = plt.subplots(1, 3, figsize=(17, 6))
    ai.imshow(rgb); ai.set_title("Click a pixel (3x3 average)"); ai.axis("off")
    a1.set_title("Radiance"); a2.set_title("Reflectance")
    for a in (a1, a2):
        a.set_xlabel("Wavelength [nm]"); a.grid(alpha=0.3)
    n = [0]

    def onclick(ev):
        if ev.inaxes is not ai or ev.xdata is None:
            return
        c, r = int(round(ev.xdata)), int(round(ev.ydata))
        win = (slice(max(r - 1, 0), r + 2), slice(max(c - 1, 0), c + 2))
        col = f"C{n[0] % 10}"
        ai.plot(c, r, "+", color=col, ms=12, mew=2)
        a1.plot(wl, radiance[win].reshape(-1, len(wl)).mean(0), color=col, label=f"({r},{c})")
        a2.plot(wl, refl[win].reshape(-1, len(wl)).mean(0), color=col, label=f"({r},{c})")
        a1.legend(fontsize=7); a2.legend(fontsize=7)
        n[0] += 1
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", onclick)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", nargs="?", default="081", help="capture id in raw_data/, e.g. 081")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    root = RAW_DIR / args.capture
    cid = root.name
    out = RESULTS_DIR / f"{cid}_analysis"
    out.mkdir(parents=True, exist_ok=True)

    raw, wl, hdr = load_envi(root / "capture" / f"{cid}.hdr")
    refl, _, _ = load_envi(root / "results" / f"REFLECTANCE_{cid}.hdr")
    dark = load_envi(root / "capture" / f"DARKREF_{cid}.hdr")[0][0]          # (cols, bands)
    white_cube, _, hw = load_envi(root / "capture" / f"WHITEREF_{cid}.hdr")
    white = white_cube[0]
    whitedark = load_envi(root / "capture" / f"WHITEDARKREF_{cid}.hdr")[0][0]
    t_scene, t_white = float(hdr["tint"]), float(hw["tint"])

    print(f"Cube {raw.shape} (rows, cols, bands), {wl[0]:.0f}-{wl[-1]:.0f} nm, "
          f"integration {t_scene:g} ms, {float(hdr.get('fps', 0)):.2f} lines/s")
    print(f"White reference: recorded {hw.get('acquisition date')}, integration {t_white:g} ms")
    if hw.get("acquisition date") != hdr.get("acquisition date"):
        print("  !! White reference is NOT from this session (factory/stored reference).\n"
              "     Reflectance is then relative to that lamp, not to today's light -> not absolute.")

    diff = fig_reflectance_check(raw, dark, white, whitedark, refl, wl, out, t_scene, t_white)
    print(f"Recomputed reflectance vs camera file: median abs diff {diff:.4f}")
    fig_signal_check(raw, dark, white, whitedark, wl, out)

    # Work in display orientation from here on
    radiance = orient(raw.astype(np.float32) - dark[None].astype(np.float32))
    refl_o = orient(refl)

    fig_overview(radiance, refl_o, wl, out)
    fig_band_gallery(radiance, wl, out)
    fig_point_spectra(radiance, refl_o, wl, DEFAULT_POINTS, out)
    fig_indices(radiance, refl_o, wl, out)
    fig_pca_clusters(radiance, wl, out)
    print(f"Figures written to {out.resolve()}")

    if args.interactive:
        interactive(radiance, refl_o, wl)


if __name__ == "__main__":
    main()
