import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from photo_restore.core import detect_outside_faces, load_config, load_image, mask_pct, overlay, restore, save_png

SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def process(path, out, cfg, overwrite=False, reviewer=None):
    """Repair one photo and return its summary. The source file is only ever read."""
    started = time.perf_counter()
    files = {kind: out / f"{kind}_{path.stem}.png" for kind in ("mask", "overlay", "comparison", "restored")}
    if files["restored"].exists() and not overwrite:
        return {"source": path.name, "status": "OUTPUT_EXISTS"}
    img, profile = load_image(path)
    if reviewer:
        result = reviewer(img, cfg)
        if result is None:
            return {"source": path.name, "status": "SKIPPED"}
        mask, cfg = result
        started = time.perf_counter()  # leave the person's review time out of runtime_ms
    else:
        mask, faces = detect_outside_faces(img, cfg)

    summary = {"source": path.name, "status": "OK", "mask_area_pct": round(mask_pct(mask), 3),
               "reviewed": bool(reviewer), "config": cfg}
    if not reviewer:
        summary["faces_protected"] = faces
    save_png(files["mask"], mask)
    save_png(files["overlay"], overlay(img, mask))
    if not reviewer and mask_pct(mask) > cfg["max_mask_pct"]:
        summary["status"] = "MASK_TOO_LARGE"
        # Drop the old results: they would no longer match the mask just written.
        files["comparison"].unlink(missing_ok=True)
        files["restored"].unlink(missing_ok=True)
    else:
        restored = restore(img, mask, cfg)
        save_png(files["comparison"], cv2.hconcat([img, restored]), profile)
        save_png(files["restored"], restored, profile)
    summary["runtime_ms"] = round((time.perf_counter() - started) * 1000)
    (out / f"summary_{path.stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="photo-restore", description="Repair scratches and dust on scanned photos.")
    parser.add_argument("input", type=Path, help="a photo, or a folder of photos")
    parser.add_argument("--out", type=Path, default=Path("restored"), help="output folder (default: restored)")
    parser.add_argument("--config", type=Path, help="YAML file with settings to change")
    parser.add_argument("--auto", action="store_true",
                        help="repair without the review window, leaving any faces it finds alone")
    parser.add_argument("--overwrite", action="store_true", help="replace earlier results")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.input.is_dir():
        photos = sorted(p for p in args.input.iterdir()
                        if p.is_file() and p.suffix.lower() in SUFFIXES and not p.name.startswith("."))
    else:
        photos = [args.input]
    if not photos or not photos[0].is_file():
        parser.error(f"no photos found at {args.input}")
    if args.out.resolve() == photos[0].resolve().parent:
        parser.error("--out must not be the folder that holds the originals")
    args.out.mkdir(parents=True, exist_ok=True)

    reviewer = None
    if args.auto:
        print("Warning: --auto leaves the faces it finds alone, but it can miss some. Check every result.",
              file=sys.stderr)
    else:
        from photo_restore.review import review as reviewer

    failed = 0
    for path in photos:
        try:
            result = process(path, args.out, cfg, args.overwrite, reviewer)
        except (OSError, ValueError, cv2.error) as error:
            result = {"status": f"ERROR: {error}"}
        failed += result["status"] not in ("OK", "SKIPPED")
        detail = f"  mask {result['mask_area_pct']:.1f}%  {result['runtime_ms']} ms" if "runtime_ms" in result else ""
        if "faces_protected" in result:
            detail += f"  faces protected: {result['faces_protected']}"
        hint = {"OUTPUT_EXISTS": "  (use --overwrite to replace it)",
                "MASK_TOO_LARGE": "  (raise threshold, or run without --auto)"}.get(result["status"], "")
        print(f"{path.name}: {result['status']}{detail}{hint}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
