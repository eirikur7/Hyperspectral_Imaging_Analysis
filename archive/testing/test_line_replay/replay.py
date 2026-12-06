import os
import time
import numpy as np
import spectral.io.envi as envi
import cv2

LINES_PER_S = 50   # replay speed: 512 lines take about 10 s

ID   = '088'   # image number: the only thing to change between captures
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

def band(nm):
    return np.argmin(np.abs(wl - nm))

gain = t_white / t_scene

# Full photo shown at the start: the IQ's built-in normal camera, cropped to the hyperspectral view
photo = cv2.imread(root + f'results/RGBBACKGROUND_{ID}.png')
photo = cv2.resize(photo, (512, 512), interpolation=cv2.INTER_AREA)

# Brightness scale for the algorithm box, estimated from every 16th line
sample = (raw[::16] - dark) / (white - wdark) * gain
vmax = np.percentile(sample, 99)

# Layout of the window
M, TOP, GAP, BOX_W = 20, 90, 60, 408      # margin, top area for text, gap with arrow, box width
H = TOP + 512 + 50
W = M + 512 + GAP + BOX_W + M
PX, BX = M, M + 512 + GAP                 # x position of photo and of algorithm box
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, RED = (255, 255, 255), (0, 0, 255)

# Wavelength colour strip under the box: rainbow for visible light, grey for near infrared
hue = np.clip((700 - wl) / 300, 0, 1) * 130
sat = np.where(wl <= 700, 255, 0)
val = np.where(wl <= 700, 255, 130)
strip = cv2.cvtColor(np.stack([hue, sat, val], -1)[None].astype(np.uint8), cv2.COLOR_HSV2BGR)
strip = cv2.resize(strip, (BOX_W, 14), interpolation=cv2.INTER_NEAREST)
x700 = BX + int(band(700) / len(wl) * BOX_W)


def put(frame, text, x, y):
    cv2.putText(frame, text, (x, y), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def draw(photo_now, box, status):
    frame = np.full((H, W, 3), 30, np.uint8)
    frame[TOP:TOP + 512, PX:PX + 512] = photo_now
    frame[TOP:TOP + 512, BX:BX + BOX_W] = box
    frame[TOP + 516:TOP + 530, BX:BX + BOX_W] = strip
    put(frame, '400 nm', BX, TOP + 546)
    put(frame, '700', x700 - 12, TOP + 546)
    put(frame, '1000 nm', BX + BOX_W - 62, TOP + 546)
    put(frame, f'Camera image (cube {ID})', PX, TOP - 10)
    put(frame, 'Algorithm input: 1 line = 512 px x 204 bands', BX, TOP - 10)
    cv2.arrowedLine(frame, (PX + 512 + 8, TOP + 256), (BX - 8, TOP + 256), WHITE, 2, tipLength=0.3)
    for k, text in enumerate(status):
        put(frame, text, M, 22 + 20 * k)
    return frame


cv2.namedWindow('replay', cv2.WINDOW_NORMAL)
cv2.resizeWindow('replay', W, H)

empty_box = np.full((512, BOX_W, 3), 50, np.uint8)
cv2.imshow('replay', draw(photo, empty_box, ['Simulated line camera', 'Press S to start, Q to quit']))
while True:
    key = cv2.waitKey(50)
    if key == ord('s'):
        break
    if key == ord('q'):
        cv2.destroyAllWindows()
        raise SystemExit

remaining = photo.copy()
for i in range(raw.shape[0]):
    t_iter = time.perf_counter()

    # The algorithm: everything in this block only ever sees line i
    line = (raw[i] - dark[0]) / (white[0] - wdark[0]) * gain

    # Display: remove the line from the photo, show what the algorithm received
    col = 511 - i
    remaining[:, col] = 0
    shown = remaining.copy()
    cv2.line(shown, (col, 0), (col, 511), RED, 1)
    box = cv2.cvtColor((np.clip(line / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    box = cv2.resize(box, (BOX_W, 512), interpolation=cv2.INTER_NEAREST)
    cv2.imshow('replay', draw(shown, box, [f'Simulated line camera: line {i + 1}/512']))

    # Wait out the rest of this line's time slot
    elapsed_ms = (time.perf_counter() - t_iter) * 1000
    if cv2.waitKey(max(1, int(1000 / LINES_PER_S - elapsed_ms))) == ord('q'):
        break

# Keep the last frame open until Q is pressed
while cv2.waitKey(50) != ord('q'):
    pass
cv2.destroyAllWindows()
