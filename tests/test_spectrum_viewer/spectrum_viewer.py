import os
import numpy as np
import spectral.io.envi as envi
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox

ID   = '087'   # image number: the only thing to change between captures
# Paths resolve from the repo root, so the script runs from any working directory
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
root = os.path.join(REPO_ROOT, 'raw_data', ID) + '/'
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
    ax_spec.axvspan(a, b, color=cmap((a - 400) / 300), alpha=0.5, linewidth=0)
ax_spec.axvspan(700, wl[-1], color='grey', alpha=0.35, linewidth=0)
ax_spec.text(850, 0.97, 'near infrared\n(invisible)', ha='center', va='top',
             transform=ax_spec.get_xaxis_transform())
line, = ax_spec.plot(wl, np.zeros_like(wl), color='black', linewidth=1.5)

# Marker wavelengths: vertical line at each, value read from the nearest band
MARKERS = [900, 970]
for nm in MARKERS:
    ax_spec.axvline(nm, color='blue', linestyle='--', linewidth=1)
    ax_spec.text(nm, 0.02, f'{nm} nm', rotation=90, ha='right', va='bottom',
                 color='blue', transform=ax_spec.get_xaxis_transform())
values = ax_spec.text(0.02, 0.97, '', ha='left', va='top', family='monospace',
                      transform=ax_spec.transAxes,
                      bbox=dict(facecolor='white', alpha=0.85, edgecolor='grey'))

def on_click(event):
    if event.inaxes != ax_img:
        return
    col, row = int(round(event.xdata)), int(round(event.ydata))
    spec = refl_up[row, col]
    line.set_ydata(spec)
    r900, r970 = spec[band(900)], spec[band(970)]
    # Water band index: >1 means absorption at 970 nm, higher = more water
    values.set_text(f'R(900 nm) = {r900:.3f}\nR(970 nm) = {r970:.3f}\nR900/R970 = {r900 / r970:.3f}')
    ax_spec.relim()
    ax_spec.autoscale_view()
    ax_spec.set_title(f'Pixel (row {row}, col {col})')
    fig.canvas.draw_idle()
    
fig.canvas.mpl_connect('button_press_event', on_click)

# Band slider: shows the reflectance image at the chosen wavelength on top of the photo.
# Each band gets its own 1-99 percentile contrast stretch, so brightness is not
# comparable between bands; read actual values from the spectrum panel.
band_img = ax_img.imshow(refl_up[:, :, 0], cmap='gray', visible=False,
                         extent=(-0.5, 511.5, 511.5, -0.5))
band_line = ax_spec.axvline(wl[0], color='red', linewidth=1, visible=False)
ax_slider = fig.add_axes([0.125, 0.06, 0.24, 0.04])
ax_text   = fig.add_axes([0.38, 0.055, 0.055, 0.05])
ax_button = fig.add_axes([0.465, 0.055, 0.05, 0.05])
slider = Slider(ax_slider, 'Band', wl[0], wl[-1], valinit=wl[band(970)], valstep=wl)
slider.valtext.set_visible(False)   # value lives in the text box instead
fig.text(0.437, 0.08, 'nm', va='center')
text_box = TextBox(ax_text, '', initial=f'{slider.val:.1f}')
button = Button(ax_button, 'Photo')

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
    ax_img.set_title('Photo')
    fig.canvas.draw_idle()

slider.on_changed(show_band)
text_box.on_submit(on_text)
button.on_clicked(show_photo)
show_photo(None)
plt.show()
