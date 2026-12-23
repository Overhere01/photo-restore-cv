"""Find damage, then repair only the pixels inside the mask."""
from pathlib import Path

import cv2
import numpy as np
import yaml

FULL_CONTRAST = 200  # brightness range of a typical unfaded photo; threshold is set for this
MIN_THRESHOLD = 5  # below this, film grain and JPEG noise look like damage
METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
LIMITS = {
    "kernel_size": (3, 101), "threshold": (1, 255), "texture_weight": (0, 20), "min_area": (1, 10_000),
    "dilate_px": (0, 10), "inpaint_radius": (1, 50), "max_mask_pct": (0, 100),
}


def load_config(path=None):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path:
        custom = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(custom, dict):
            raise ValueError("config must be a list of 'setting: value' lines")
        if unknown := custom.keys() - cfg.keys():
            raise ValueError(f"unknown config settings: {', '.join(sorted(map(str, unknown)))}")
        cfg |= custom
    for key, (low, high) in LIMITS.items():
        whole = key not in ("texture_weight", "max_mask_pct")
        if type(cfg[key]) not in ((int,) if whole else (int, float)) or not low <= cfg[key] <= high:
            raise ValueError(f"{key} must be a {'whole ' if whole else ''}number from {low} to {high}")
    if cfg["kernel_size"] % 2 == 0:
        raise ValueError("kernel_size must be odd")
    if cfg["mode"] not in ("bright", "dark", "both"):
        raise ValueError("mode must be bright, dark or both")
    if cfg["method"] not in METHODS:
        raise ValueError("method must be telea or ns")
    return cfg


def load_image(path):
    """Return (pixels, colour profile or None)."""
    # These flags keep the bit depth, so 16-bit scans are refused instead of silently reduced to 8-bit.
    img, kinds, blobs = cv2.imreadWithMetadata(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if img is None:
        raise ValueError("not a readable image")
    if img.dtype != np.uint8:
        raise ValueError(f"only 8-bit images are supported, this one is {img.dtype}")
    profile = next((np.ravel(b) for k, b in zip(kinds, blobs) if k == cv2.IMAGE_METADATA_ICCP), None)
    # A CMYK profile no longer describes the pixels once OpenCV has converted them to RGB.
    if profile is not None and profile[16:20].tobytes() != (b"GRAY" if img.ndim == 2 else b"RGB "):
        profile = None
    return img, profile


def save_png(path, img, profile=None):
    kinds, blobs = ([], []) if profile is None else ([cv2.IMAGE_METADATA_ICCP], [profile])
    # Write under a temporary name first, so an interrupted run never leaves a half-written result.
    part = path.with_name(f".{path.stem}.part.png")
    if not cv2.imwriteWithMetadata(str(part), img, kinds, blobs):
        raise OSError(f"could not write {path}")
    part.replace(path)


def contrast_threshold(gray, threshold):
    """Lower the threshold for faded photos, where damage is faint too."""
    # Percentiles, so a few white scratches do not make a faded photo look contrasty.
    dark, light = np.percentile(gray, (5, 95))
    return min(threshold, max(MIN_THRESHOLD, threshold * (light - dark) / FULL_CONTRAST))


def detect(img, cfg):
    """Return a mask: 255 where the photo looks damaged, 0 elsewhere."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cfg["kernel_size"]
    threshold = contrast_threshold(gray, cfg["threshold"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    response = np.zeros_like(gray)
    if cfg["mode"] != "dark":
        response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    if cfg["mode"] != "bright":
        response = cv2.max(response, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel))

    # Busy areas (foliage, brickwork) respond everywhere; damage stands out from its surroundings.
    # Capping the response stops a strong scratch from raising its own threshold.
    capped = np.minimum(response, threshold)
    busy = cv2.blur(capped, (4 * k + 1, 4 * k + 1)).astype(np.float32)
    hits = (response > threshold + cfg["texture_weight"] * busy).astype(np.uint8)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(hits, connectivity=8)
    w, h, area = (stats[:, i].astype(np.float64) for i in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
    length_sq = w**2 + h**2
    speck = (np.maximum(w, h) <= k) & (area >= 0.4 * w * h)
    scratch = length_sq >= 8 * area
    keep = (area >= cfg["min_area"]) & (speck | scratch)
    keep[0] = False  # background
    mask = keep[labels].astype(np.uint8) * 255
    d = 2 * cfg["dilate_px"] + 1
    return cv2.dilate(mask, np.ones((d, d), np.uint8))


def find_faces(img):
    """Return a mask covering each face found, and how many there were."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 1000 / max(gray.shape))
    small = cv2.equalizeHist(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    if finder.empty():
        raise RuntimeError("the face detector is missing; reinstall opencv-contrib-python")
    faces = np.zeros_like(small)
    # The detector only knows upright faces, so turn the photo to catch scans made sideways.
    for turn in range(4):
        found = np.zeros_like(np.rot90(small, turn))
        for x, y, w, h in finder.detectMultiScale(np.rot90(small, turn).copy(), 1.1, 4):
            pad = w // 10  # the box can cut off the chin and ears
            found[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 255
        faces |= np.rot90(found, -turn)
    count = cv2.connectedComponents(faces)[0] - 1
    return cv2.resize(faces, gray.shape[::-1], interpolation=cv2.INTER_NEAREST), count


def detect_outside_faces(img, cfg):
    """Detect damage for unattended repair. Return the mask and the number of faces left alone."""
    faces, count = find_faces(img)
    mask = detect(img, cfg)
    mask[faces > 0] = 0
    return mask, count


def restore(img, mask, cfg):
    out = cv2.inpaint(img, mask, cfg["inpaint_radius"], METHODS[cfg["method"]])
    keep = mask == 0
    out[keep] = img[keep]
    return out


def mask_pct(mask):
    return 100 * cv2.countNonZero(mask) / mask.size


def overlay(img, mask):
    """Show the mask in red on top of the photo."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    out[mask > 0] = (0, 0, 255)
    return out
