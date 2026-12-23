"""Score the tool on photos with known, synthetic damage. Exits 1 if a gate fails."""
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from evals.synthetic_degrader import degrade  # noqa: E402
from photo_restore.cli import process  # noqa: E402
from photo_restore.core import detect_outside_faces, load_config, load_image, restore  # noqa: E402

SEEDS = range(1, 6)  # the defaults were tuned on seeds 101 to 108


def ssim(a, b):
    a, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float64) for x in (a, b))
    mean = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = mean(a), mean(b)
    va, vb, cov = mean(a * a) - ma * ma, mean(b * b) - mb * mb, mean(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean()


def fade(img):
    """Squeeze the contrast to a quarter, like a badly faded print."""
    return np.rint(img * 0.25 + 90).astype(np.uint8)


def benchmark():
    """Time full runs on a 1080p photo, including reading and writing files."""
    clean, _ = load_image(ROOT / "assets/sample_photos/grace_hopper.jpg")
    scan = degrade(cv2.resize(clean, (1920, 1080)), seed=1)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scan.png"
        cv2.imwrite(str(path), scan)
        runs = []
        for _ in range(10):
            started = time.perf_counter()
            assert process(path, Path(tmp), load_config(), overwrite=True)["status"] == "OK"
            runs.append(time.perf_counter() - started)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(statistics.median(runs), rss / (1e6 if sys.platform == "darwin" else 1e3))


def main():
    cfg = load_config()
    gates = {}
    print("| Photo | Repair gain, mask known | Repair gain, automatic | SSIM damaged → automatic | Damage found |")
    print("| --- | --- | --- | --- | --- |")
    known_all, auto_all, ssim_all, faded_all, exact = [], [], [], [], True
    faded_rows = []
    for photo in sorted((ROOT / "assets/sample_photos").glob("*.jpg")):
        clean, _ = load_image(photo)
        rows = []
        for seed in SEEDS:
            damaged, truth = degrade(clean, seed)
            mask, _ = detect_outside_faces(damaged, cfg)
            auto, known = restore(damaged, mask, cfg), restore(damaged, truth, cfg)
            base = cv2.PSNR(clean, damaged)
            exact &= np.array_equal(auto[mask == 0], damaged[mask == 0])
            rows.append((cv2.PSNR(clean, known) - base, cv2.PSNR(clean, auto) - base, ssim(clean, damaged),
                         ssim(clean, auto), 100 * np.mean(mask[truth > 0] > 0)))
            faint = fade(damaged)
            mask, _ = detect_outside_faces(faint, cfg)
            gain = cv2.PSNR(fade(clean), restore(faint, mask, cfg)) - cv2.PSNR(fade(clean), faint)
            faded_all.append((gain, 100 * np.mean(mask[truth > 0] > 0)))
        known, auto, before, after, found = np.array(rows).T
        known_all += [*known]
        auto_all += [*auto]
        ssim_all += [*(after - before)]
        print(f"| {photo.stem} | {known.mean():+.1f} dB (worst {known.min():+.1f}) | {auto.mean():+.1f} dB "
              f"(worst {auto.min():+.1f}) | {before.mean():.3f} → {after.mean():.3f} | {found.mean():.0f}% |")
        gain, found = np.array(faded_all[-len(SEEDS):]).T
        faded_rows.append(f"| {photo.stem} | {gain.mean():+.1f} dB (worst {gain.min():+.1f}) | {found.mean():.0f}% |")
    print("\n| Faded copy | Repair gain, automatic | Damage found |\n| --- | --- | --- |", *faded_rows, sep="\n")
    # A separate process, so the peak memory is the tool's own and not the scoring's.
    seconds, memory = map(float, subprocess.run([sys.executable, __file__, "--benchmark"], check=True,
                                                capture_output=True, text=True).stdout.split())
    gates[f"EV-01a known mask: worst gain {min(known_all):+.1f} dB (need +4.0)"] = min(known_all) >= 4
    gates[f"EV-01b automatic: worst gain {min(auto_all):+.1f} dB (need above 0)"] = min(auto_all) > 0
    worst_faded = min(gain for gain, _ in faded_all)
    gates[f"EV-01c faded, automatic: worst gain {worst_faded:+.1f} dB (need above 0)"] = worst_faded > 0
    gates[f"EV-02 automatic: worst SSIM change {min(ssim_all):+.4f} (need above 0)"] = min(ssim_all) > 0
    gates["EV-03 pixels outside the mask are identical"] = bool(exact)
    gates[f"EV-04 1080p median {seconds:.2f} s (need 1.5 or less)"] = seconds <= 1.5
    gates[f"NFR peak memory {memory:.0f} MB (need under 300)"] = memory < 300
    print()
    for text, passed in gates.items():
        print(f"- {'PASS' if passed else 'FAIL'}: {text}")
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    sys.exit(benchmark() if "--benchmark" in sys.argv else main())
