# pip install spectral matplotlib
import spectral as spy
import matplotlib.pyplot as plt
from pathlib import Path

RAW = Path(__file__).resolve().parents[3] / "data" / "images_raw" / "081"

img = spy.open_image(str(RAW / "results" / "REFLECTANCE_081.hdr"))   # or capture/081.hdr for raw
cube = img.load()                                       # numpy array (rows, cols, bands)
wl = img.bands.centers                                  # wavelengths in nm

spy.imshow(img, bands=(70, 53, 19))   # RGB preview (the camera's default bands)
plt.figure()
plt.plot(wl, cube[256, 256, :].squeeze())   # spectrum of the centre pixel
plt.xlabel("Wavelength [nm]"); plt.ylabel("Reflectance")
plt.show()