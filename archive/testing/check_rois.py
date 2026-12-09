"""
Temporary: flip through the images with their ROIs to confirm them before making spectra_all.csv.
Left/right arrow = previous/next image. Blue = white box, green = circle, other colours = special test areas.
Special images (086, 180, 181): press 1/2/3 to pick an area, then drag a new box for it. Saved right away to
data/rois_test_areas.json. To add or rename an area, change AREA_NAMES below.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from helpers import capture_log, hsi_loading, hsi_rois

START_AT = "86"   # e.g. "180"

TEST_AREAS_FILE = REPO / "data" / "rois_test_areas.json"
# Areas per special image (keys 1, 2, 3, ... in this order). New names start without a box: drag one.
AREA_NAMES = {
    "086": ["banana_flesh", "banana_peel"],
    "180": ["clear_glass", "steamed_glass"],
    "181": ["clear_glass", "glass_with_glare", "steamed_glass"],
}
# Only used the first time, when the json does not exist yet (the boxes from the banana_and_glass notebook)
FIRST_BOXES = {
    "086": {"banana_flesh": (235, 275, 100, 380), "banana_peel": (390, 422, 140, 330)},
    "180": {"clear_glass": (195, 265, 212, 234), "steamed_glass": (190, 270, 280, 318)},
    "181": {"clear_glass": (226, 246, 195, 245), "glass_with_glare": (252, 264, 190, 255), "steamed_glass": (175, 235, 280, 318)},
}
COLORS = ["lime", "red", "yellow", "magenta", "orange", "cyan"]


def box_dict(box):
    row0, row1, col0, col1 = box
    return {"row0": row0, "row1": row1, "col0": col0, "col1": col1}


if TEST_AREAS_FILE.exists():
    test_areas = json.loads(TEST_AREAS_FILE.read_text())
else:
    test_areas = {image: {name: box_dict(box) for name, box in boxes.items()} for image, boxes in FIRST_BOXES.items()}


def save():
    TEST_AREAS_FILE.write_text(json.dumps(test_areas, indent=2))
    print(f"saved {TEST_AREAS_FILE}")


log = capture_log.load_capture_log().set_index("image")
images = sorted(image for image in hsi_rois.load_all_rois() if image >= "099" or image in AREA_NAMES)
images = [image for image in images if image in hsi_loading.list_raw_images()]
print(f"{len(images)} images: {images[0]} ... {images[-1]}")

position = images.index(START_AT) if START_AT in images else 0
selected = 0          # index in AREA_NAMES of the area that a drag changes
drag_start = None
preview = None
fig, ax = plt.subplots(figsize=(9, 9))


def show():
    global preview
    image = images[position]
    ax.clear()
    preview = None
    ax.imshow(hsi_loading.make_rgb_picture(image))
    white_box, circle = hsi_rois.white_box_and_circle(hsi_rois.load_rois(image))
    row0, row1, col0, col1 = white_box
    ax.add_patch(Rectangle((col0, row0), col1 - col0, row1 - row0, fill=False, edgecolor="deepskyblue", linewidth=2))

    info = ""
    if image in log.index:
        row = log.loc[image]
        info = f"{row['series']} step {row['step']} shot {row['shot']}   {row['tint_ms']} ms   usable={row['usable']}"

    if image in AREA_NAMES:
        boxes = test_areas.get(image, {})
        for number, name in enumerate(AREA_NAMES[image]):
            label = f"{number + 1}: {name}" + ("   <- selected" if number == selected else "") + ("" if name in boxes else "   (no box yet)")
            if name in boxes:
                box = boxes[name]
                ax.add_patch(Rectangle((box["col0"], box["row0"]), box["col1"] - box["col0"], box["row1"] - box["row0"], fill=False,
                                       edgecolor=COLORS[number], linewidth=3 if number == selected else 1.5, label=label))
            else:
                ax.plot([], [], color=COLORS[number], label=label)
        ax.legend(loc="lower left")
        info += "\n1/2/3 = pick area, drag = new box for it (saved right away)"
    else:
        ax.add_patch(Circle((circle[1], circle[0]), circle[2], fill=False, edgecolor="lime", linewidth=2))

    ax.set_title(f"{image}   ({position + 1}/{len(images)})\n{info}", fontsize=10)
    fig.canvas.draw_idle()


def toolbar_busy():
    toolbar = getattr(fig.canvas, "toolbar", None)
    return toolbar is not None and toolbar.mode


def on_press(event):
    global drag_start
    if images[position] in AREA_NAMES and event.inaxes is ax and event.button == 1 and not toolbar_busy():
        drag_start = (event.ydata, event.xdata)


def on_move(event):
    global preview
    if drag_start is None or event.inaxes is not ax:
        return
    if preview is not None:
        preview.remove()
    (y0, x0), (y1, x1) = drag_start, (event.ydata, event.xdata)
    preview = ax.add_patch(Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fill=False,
                                     edgecolor="white", linestyle="--"))
    fig.canvas.draw_idle()


def on_release(event):
    global drag_start
    if drag_start is None:
        return
    (y0, x0) = drag_start
    drag_start = None
    if event.inaxes is not ax:
        show()
        return
    y1, x1 = event.ydata, event.xdata
    row0, row1 = sorted((int(round(y0)), int(round(y1))))
    col0, col1 = sorted((int(round(x0)), int(round(x1))))
    if row1 - row0 < 2 or col1 - col0 < 2:
        show()
        return
    image = images[position]
    name = AREA_NAMES[image][selected]
    test_areas.setdefault(image, {})[name] = box_dict((row0, row1, col0, col1))
    print(f"{image} {name}: rows {row0}-{row1}, cols {col0}-{col1}")
    save()
    show()


def on_key(event):
    global position, selected
    if event.key == "right":
        position = min(position + 1, len(images) - 1)
        selected = 0
    elif event.key == "left":
        position = max(position - 1, 0)
        selected = 0
    elif event.key is not None and event.key.isdigit() and images[position] in AREA_NAMES:
        number = int(event.key) - 1
        if 0 <= number < len(AREA_NAMES[images[position]]):
            selected = number
    else:
        return
    show()


for key in ("keymap.back", "keymap.forward", "keymap.save"):
    plt.rcParams[key] = []
fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("motion_notify_event", on_move)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("key_press_event", on_key)
if not TEST_AREAS_FILE.exists():
    save()       # write the first boxes, so the json exists even before any change
show()
plt.show()
