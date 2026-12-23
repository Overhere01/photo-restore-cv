"""Rebuild the demo scan and the README's before/after GIF from a sample photo."""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from evals.synthetic_degrader import degrade  # noqa: E402
from photo_restore.core import detect, load_config, load_image, overlay, restore  # noqa: E402

demo = ROOT / "assets/demo"
damaged, _ = degrade(load_image(ROOT / "assets/sample_photos/flower.jpg")[0], seed=1)
cfg = load_config()
mask = detect(damaged, cfg)
frames = [damaged, overlay(damaged, mask), restore(damaged, mask, cfg)]
for frame, label in zip(frames, ("1. Damaged", "2. Damage found automatically", "3. Repaired")):
    if frame is not damaged:
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(str(demo / "damaged.png"), damaged)
gif = cv2.Animation()
gif.frames = [cv2.cvtColor(f, cv2.COLOR_BGR2BGRA) for f in frames]
gif.durations = [1500] * 3
cv2.imwriteanimation(str(demo / "before_after.gif"), gif)
