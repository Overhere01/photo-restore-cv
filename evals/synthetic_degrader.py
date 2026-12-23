"""Add known scratches and dust to a clean photo, so repairs can be scored."""
import cv2
import numpy as np


def degrade(img, seed, scratches=10, specks=150):
    """Return (damaged photo, mask of every pixel that changed)."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    out = img.copy()

    def blend(draw):
        layer = np.zeros((h, w), np.uint8)
        draw(layer)
        tone = rng.integers(200, 256) if rng.random() < 0.7 else rng.integers(0, 50)
        alpha = (layer / 255.0 * rng.uniform(0.6, 1.0))[..., None]
        out[:] = np.rint(out * (1 - alpha) + tone * alpha).astype(np.uint8)

    for _ in range(scratches):
        steps = rng.integers((-6, 8), (7, 30), size=(12, 2))
        points = np.cumsum(np.vstack([rng.integers((0, 0), (w, h)), steps]), axis=0).astype(np.int32)
        width = int(rng.integers(1, 4))
        blend(lambda layer: cv2.polylines(layer, [points], False, 255, width, cv2.LINE_AA))
    for _ in range(specks):
        centre = tuple(int(v) for v in rng.integers((0, 0), (w, h)))
        radius = int(rng.integers(1, 4))
        blend(lambda layer: cv2.circle(layer, centre, radius, 255, -1, cv2.LINE_AA))
    return out, np.any(out != img, axis=2).astype(np.uint8) * 255
