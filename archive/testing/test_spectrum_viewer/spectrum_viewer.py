import os
import numpy as np
import spectral.io.envi as envi
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox, RadioButtons
from matplotlib.patches import Rectangle

ID   = '086'  # image number: the only thing to change between captures
# Paths resolve from the repo root, so the script runs from any working directory
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
root = os.path.join(REPO_ROOT, 'data', 'images_raw', ID) + '/'
base = root + 'capture/'
img   = envi.open(base + f'{ID}.hdr', base + f'{ID}.raw')
raw   = img.load().astype(np.float32)
dark  = envi.open(base + f'DARKREF_{ID}.hdr', base + f'DARKREF_{ID}.raw').load().astype(np.float32)
# Newer captures have no separate white-dark frame; reuse the scene dark (same tint).
if os.path.exists(base + f'WHITEDARKREF_{ID}.hdr'):
    wdark = envi.open(base + f'WHITEDARKREF_{ID}.hdr', base + f'WHITEDARKREF_{ID}.raw').load().astype(np.float32)
else:
    wdark = dark
white_img = envi.open(base + f'WHITEREF_{ID}.hdr', base + f'WHITEREF_{ID}.raw')
white = white_img.load().astype(np.float32)
wl = np.array(img.bands.centers)

t_scene = float(img.metadata['tint'])
t_white = float(white_img.metadata['tint'])
refl = (raw - dark) / (white - wdark) * (t_white / t_scene)

def band(nm):
    return np.argmin(np.abs(wl - nm))

fig, (ax_img, ax_spec) = plt.subplots(1, 2, figsize=(12, 5))
# Photo from the IQ's built-in normal camera, cropped to the hyperspectral view.
# extent maps it onto the cube's 512 x 512 pixel grid so clicks index refl_up directly.
photo = plt.imread(root + f'results/RGBBACKGROUND_{ID}.png')
ax_img.imshow(photo, extent=(-0.5, 511.5, 511.5, -0.5))
fig.subplots_adjust(bottom=0.2)
ax_spec.set_xlabel('Wavelength (nm)')
ax_spec.set_ylabel('Reflectance')

refl_up = np.rot90(refl, -1)
cmap = plt.get_cmap('rainbow')
edges = np.linspace(400, 700, 61)
for a, b in zip(edges[:-1], edges[1:]):
    ax_spec.axvspan(a, b, color=cmap((a - 400) / 300), alpha=0.3, linewidth=0)
ax_spec.axvspan(700, wl[-1], color='grey', alpha=0.35, linewidth=0)
ax_spec.text(850, 0.97, 'near infrared\n(invisible)', ha='center', va='top',
             transform=ax_spec.get_xaxis_transform())
# Two selections to compare: A (left click) and B (right click, or shift + click)
SEL = {'A': {'color': 'tab:red', 'px': None},
       'B': {'color': 'tab:blue', 'px': None}}
for k, sel in SEL.items():
    sel['line'], = ax_spec.plot(wl, np.full_like(wl, np.nan), color=sel['color'],
                                linewidth=1.5, label=k)
    sel['box'] = ax_img.add_patch(Rectangle((0, 0), 1, 1, fill=False, linewidth=1.5,
                                            edgecolor=sel['color'], visible=False))
    sel['tag'] = ax_img.text(0, 0, k, color=sel['color'], fontweight='bold',
                             ha='right', va='bottom', visible=False)
# A/B mode: the two spectra divided band by band. Errors in the white/dark
# reference multiply both selections equally, so they cancel here.
ratio_line, = ax_spec.plot(wl, np.full_like(wl, np.nan), color='black',
                           linewidth=1.5, visible=False)
mode = {'ratio': False}

# Marker wavelengths: vertical line at each, value read from the nearest band
MARKERS = [900, 970]
for nm in MARKERS:
    ax_spec.axvline(nm, color='dimgrey', linestyle='--', linewidth=1)
    ax_spec.text(nm, 0.02, f'{nm} nm', rotation=90, ha='right', va='bottom',
                 color='dimgrey', transform=ax_spec.get_xaxis_transform())
values = ax_spec.text(0.02, 0.97, '', ha='left', va='top', family='monospace',
                      transform=ax_spec.transAxes, zorder=5,
                      bbox=dict(facecolor='white', alpha=0.85, edgecolor='grey'))

PATCHES = [1, 5, 31]          # averaging patch sides in pixels (odd, so they centre on the click)
avg = {'size': 1}             # set by the radio buttons below

def measure(row, col):
    """Mean spectrum over the current patch around (row, col), clipped at the image
    edges, plus the patch bounds and the pixel-to-pixel sd of the 900/970 ratio."""
    h = avg['size'] // 2
    r0, r1 = max(row - h, 0), min(row + h + 1, refl_up.shape[0])
    c0, c1 = max(col - h, 0), min(col + h + 1, refl_up.shape[1])
    patch = refl_up[r0:r1, c0:c1].reshape(-1, len(wl))
    sd = (patch[:, band(900)] / patch[:, band(970)]).std() if len(patch) > 1 else np.nan
    return patch.mean(axis=0), (r0, r1, c0, c1), sd

def redraw():
    rows = {}
    for k, sel in SEL.items():
        if sel['px'] is None:
            continue
        spec, (r0, r1, c0, c1), sd = measure(*sel['px'])
        sel['spec'] = spec
        sel['line'].set_ydata(spec)
        sel['line'].set_visible(not mode['ratio'])
        sel['box'].set_bounds(c0 - 0.5, r0 - 0.5, c1 - c0, r1 - r0)
        sel['box'].set_visible(True)
        sel['tag'].set_position((c0 - 1, r0 - 1))
        sel['tag'].set_visible(True)
        r900, r970 = spec[band(900)], spec[band(970)]
        # Water band index: >1 means absorption at 970 nm, higher = more water.
        # With a patch it is the ratio of the mean reflectances.
        rows[k] = [f'{r900:7.3f}', f'{r970:7.3f}', f'{r900 / r970:7.3f}',
                   '      -' if np.isnan(sd) else f'{sd:7.3f}']

    both = len(rows) == 2
    if mode['ratio'] and both:
        ratio_line.set_ydata(SEL['A']['spec'] / SEL['B']['spec'])
        ax_spec.set_ylabel('A / B')
    else:
        ax_spec.set_ylabel('Reflectance')
    ratio_line.set_visible(mode['ratio'] and both)

    # Value table: one column per selection, then the difference in the ratio
    keys = list(rows)
    lines = ['           ' + ''.join(f'{k:>7}' for k in keys)]
    for i, name in enumerate(['R(900 nm)', 'R(970 nm)', 'R900/R970', 'pixel sd ']):
        lines.append(f'{name}  ' + ''.join(rows[k][i] for k in keys))
    if both:
        d = float(rows['B'][2]) - float(rows['A'][2])
        lines.append(f'ratio B - A = {d:+.3f}')
    values.set_text('\n'.join(lines) if rows else '')

    size = 'pixel' if avg['size'] == 1 else f'{avg["size"]}x{avg["size"]} mean'
    ax_spec.set_title(f'{"A / B" if mode["ratio"] and both else "Spectra"} ({size})')
    ax_spec.relim(visible_only=True)
    ax_spec.autoscale_view()
    fig.canvas.draw_idle()

def on_click(event):
    if event.inaxes != ax_img:
        return
    k = 'B' if event.button == 3 or event.key == 'shift' else 'A'
    SEL[k]['px'] = (int(round(event.ydata)), int(round(event.xdata)))
    redraw()

fig.canvas.mpl_connect('button_press_event', on_click)

# Band slider: shows the reflectance image at the chosen wavelength on top of the photo.
# Each band gets its own 1-99 percentile contrast stretch, so brightness is not
# comparable between bands; read actual values from the spectrum panel.
band_img = ax_img.imshow(refl_up[:, :, 0], cmap='gray', visible=False,
                         extent=(-0.5, 511.5, 511.5, -0.5))
band_line = ax_spec.axvline(wl[0], color='black', linestyle=':', linewidth=1.2, visible=False)
ax_slider = fig.add_axes([0.125, 0.06, 0.24, 0.04])
ax_text   = fig.add_axes([0.38, 0.055, 0.055, 0.05])
ax_button = fig.add_axes([0.465, 0.055, 0.05, 0.05])
slider = Slider(ax_slider, 'Band', wl[0], wl[-1], valinit=wl[band(970)], valstep=wl)
slider.valtext.set_visible(False)   # value lives in the text box instead
fig.text(0.437, 0.08, 'nm', va='center')
text_box = TextBox(ax_text, '', initial=f'{slider.val:.1f}')
button = Button(ax_button, 'Photo')
ax_radio = fig.add_axes([0.53, 0.01, 0.1, 0.14], frameon=False)
labels = ['1 pixel'] + [f'{n}x{n} avg' for n in PATCHES[1:]]
radio = RadioButtons(ax_radio, labels, active=0)

ax_ratio = fig.add_axes([0.64, 0.055, 0.05, 0.05])
ratio_button = Button(ax_ratio, 'A / B')

def on_radio(label):
    avg['size'] = PATCHES[labels.index(label)]
    redraw()

def toggle_ratio(event):
    mode['ratio'] = not mode['ratio']
    ratio_button.label.set_text('Spectra' if mode['ratio'] else 'A / B')
    redraw()

def show_band(nm):
    b = band(nm)
    img_b = refl_up[:, :, b]
    lo, hi = np.percentile(img_b, [1, 99])
    band_img.set_data(img_b)
    band_img.set_clim(lo, hi)
    band_img.set_visible(True)
    band_line.set_xdata([wl[b], wl[b]])
    band_line.set_visible(True)
    ax_img.set_title(f'Reflectance at {wl[b]:.1f} nm')
    if text_box.text != f'{wl[b]:.1f}':
        text_box.set_val(f'{wl[b]:.1f}')
    fig.canvas.draw_idle()

def on_text(text):
    # Typed wavelength: snap to the nearest band; restore the box if it's not a number
    try:
        nm = float(text.replace(',', '.'))
    except ValueError:
        text_box.set_val(f'{slider.val:.1f}')
        return
    b = band(nm)
    if slider.val != wl[b]:
        slider.set_val(wl[b])          # triggers show_band, which rewrites the box
    else:
        show_band(wl[b])               # same band (e.g. re-entered after Photo)

def show_photo(event):
    band_img.set_visible(False)
    band_line.set_visible(False)
    ax_img.set_title('Photo  (left click = A, right click = B)')
    fig.canvas.draw_idle()

slider.on_changed(show_band)
text_box.on_submit(on_text)
button.on_clicked(show_photo)
radio.on_clicked(on_radio)
ratio_button.on_clicked(toggle_ratio)
show_photo(None)
plt.show()
