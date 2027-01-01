# photo-restore-cv

Finds scratches and dust on scanned photos, lets you check what it found, and repairs only those pixels. It runs offline on your computer and never changes the original file.

![Damaged photo, detected damage, repaired photo](assets/demo/before_after.gif)

*Synthetic damage on a modern photo, using the default settings and no manual edits. Automatic detection leaves some damage behind, which is why there is a review window.*

## In plain terms

Imagine someone touching up an old print with a very fine brush. They find each scratch and speck of dust, then dab in
color that matches what's right beside it. This tool does that to a scan of the photo, and lets you check its plan
before it paints anything.

1. **It looks for damage.** Scratches and dust usually show up as thin lines or small dots that are lighter or darker
   than what's around them. The tool searches for those, and looks harder in faded photos, where damage is faint too.
   In busy areas such as leaves or brickwork, it's more careful about what it calls damage.
2. **It leaves faces alone.** A closed mouth can look a lot like a scratch. When the tool finds a face, it marks nothing
   there, and only you can change that. It can miss a face, though, so check those first.
3. **You check the plan.** The tool shows your photo with the suspected damage in red. You paint over anything it missed
   and erase any red that's on something real, such as a button or an eye.
4. **It fills the gaps.** Each red spot is filled by blending in the colors around its edge. This works well for thin
   scratches and small specks, but not for big holes such as a torn corner, because there's too much to guess.

Everything outside the red stays exactly as it was. The tool doesn't sharpen the photo, add color or use AI to imagine
missing details. The repaired photo is a new file, and your original isn't changed.

Your part matters. In tests with artificial damage, the tool found between about an eighth and a little over half of it
by itself, depending on the photo, and sometimes it marks real detail by mistake. Once the right spots are marked, the
repair is much better.

It all happens on your own computer, so your photos aren't uploaded.

## Quick start

You need [uv](https://docs.astral.sh/uv/). From this folder:

```bash
make run
```

This opens the demo photo in the review window. To use your own scans:

```bash
uv run photo-restore path/to/scan.jpg
```

Pass a folder to do several, one after another.

**Automatic mode:** add `--auto` to skip the review window. It looks for faces and leaves them alone, because a mouth can look like a scratch. It can miss faces that are in profile, tilted, partly hidden or very small, so check every result. Real damage on a face is left for you to paint in the review window.

### Review window

Red marks what will be repaired. Faces it finds start with no red on them, because a mouth can look like a scratch; the line under the photo says how many it found. To repair real damage on a face, paint over it. It can miss faces, so check them first and erase any red on eyes, nostrils or mouths.

| Control | Action |
| --- | --- |
| Drag | Paint on the mask |
| `e` | Switch the brush between add and erase (dragging with the right button also erases) |
| Sliders | Threshold, defect size, edge growth, repair radius, brush size |
| `v` | Switch between mask, repaired and original |
| `m` | Switch between Telea and Navier-Stokes repair |
| `+` `-` `0` | Zoom at the cursor, or reset the zoom |
| `r` | Undo all brush edits |
| `s` / `q` | Save / skip this photo |

### Output

Files go to `restored/`, or the folder you pass with `--out`: the repaired PNG, the mask, the mask drawn over the photo, a side-by-side comparison and a JSON summary. Earlier results are kept unless you add `--overwrite`.

With `--auto`, a photo is not repaired if more than 15% of it looks damaged. That usually means the threshold is too low.

To change settings, copy [`photo_restore/config.yaml`](photo_restore/config.yaml), edit it and pass it with `--config`.

## How it works

1. Top-hat and black-hat filters pick out thin bright and dark marks.
2. The threshold drops for faded, low-contrast photos, where damage is faint too. It rises in busy areas such as foliage or brickwork, and shapes that look like neither a speck nor a scratch are dropped.
3. OpenCV's Telea or Navier-Stokes inpainting fills the mask from the surrounding pixels. No neural network is involved, so nothing is invented.
4. OpenCV's built-in face detector (a Haar cascade, also not a neural network) finds faces, and nothing inside them is marked. Only your own brush strokes in the review window can change a face it found.
5. Every pixel outside the mask is copied back from the original.

## Results

Three clean photos, each with five random patterns of synthetic damage. Run on an Apple M5 Pro with `make eval`.

| Photo | Repair gain (PSNR), mask known | Repair gain (PSNR), automatic | SSIM, damaged → automatic | Damage found automatically |
| --- | --- | --- | --- | --- |
| china | +9.5 dB (worst +7.9) | +2.0 dB (worst +0.4) | 0.944 → 0.956 | 18% |
| flower | +18.4 dB (worst +14.2) | +7.1 dB (worst +4.2) | 0.907 → 0.970 | 57% |
| grace_hopper | +14.0 dB (worst +12.4) | +1.4 dB (worst +0.7) | 0.922 → 0.934 | 31% |

The same photos with their contrast cut to a quarter, like badly faded prints:

| Faded copy | Repair gain (PSNR), automatic | Damage found automatically |
| --- | --- | --- |
| china | +1.5 dB (worst +0.5) | 13% |
| flower | +7.0 dB (worst +4.2) | 57% |
| grace_hopper | +1.5 dB (worst +0.7) | 31% |

- Pixels outside the mask: identical in every run
- Median time for a 1080p photo, including reading and writing files: 0.32 s
- Peak memory: about 295 MB
- Installed size: 115 MB

Repair is strong once the mask is right. Automatic detection misses much of the damage, and it can also mistake real detail for damage. These scores are averages over the whole photo, so they do not show small but serious errors such as an erased mouth. The defaults were tuned on these same photos with different damage patterns, so expect other photos to vary. **It has not been measured on a set of real old scans.** In informal tests on four portraits, automatic mode partly erased the mouth in two before face protection was added. With it, all four faces were left unchanged, but clothing detail was still marked as damage in two. That is why review is the default.

## Limits

- 8-bit images only. 16-bit scans are refused, not converted.
- Colour profiles are kept for JPEG and PNG but not for TIFF. Convert wide-gamut TIFFs to PNG first.
- Transparency, EXIF data and all but the first page of a multi-page TIFF are not carried over.
- Large missing areas, such as torn corners, are beyond this method.

## Development

```bash
make test
```

The product requirements are in [`docs/PRD.md`](docs/PRD.md). The code is [MIT licensed](LICENSE); the sample photos have [their own licenses](assets/sample_photos/README.md).
