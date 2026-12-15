"""Generate a synthetic, blood-smear-like demo image (sample/sample_smear.png).

This is NOT a real clinical image. It is drawn with OpenCV so the demo workflow
works out of the box. Replace it with a real micrograph for realistic testing.
"""
import cv2
import numpy as np

rng = np.random.default_rng(7)
H, W = 600, 800
img = np.full((H, W, 3), (228, 214, 232), np.uint8)  # pale pink-lilac background (BGR)
img = cv2.add(img, rng.integers(0, 8, img.shape, dtype=np.uint8))

centers = []
tries = 0
while len(centers) < 45 and tries < 5000:
    tries += 1
    x, y = int(rng.integers(40, W - 40)), int(rng.integers(40, H - 40))
    r = int(rng.integers(20, 27))
    if all((x - cx) ** 2 + (y - cy) ** 2 > (r + cr + 6) ** 2 for cx, cy, cr in centers):
        centers.append((x, y, r))

for x, y, r in centers:
    cv2.circle(img, (x, y), r, (120, 90, 190), -1)          # red-cell body
    cv2.circle(img, (x, y), r // 2, (150, 125, 205), -1)    # paler centre
    cv2.circle(img, (x, y), r, (95, 65, 160), 2)

img = cv2.GaussianBlur(img, (3, 3), 0)
cv2.imwrite("sample/sample_smear.png", img)
print(f"Wrote sample/sample_smear.png with {len(centers)} drawn cells")
