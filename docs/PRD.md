# AI Product Requirements Document: Old Photo Scratch & Dust Inpainting Tool

*Reusable AI product specification and evaluation framework applied to a local, privacy-first classical and optional neural image restoration tool running on Apple Silicon.*

| Field | Enter or link project-specific information |
| --- | --- |
| **Product / initiative** | Old Photo Scratch & Dust Inpainting Tool (`photo-restore-cv`) |
| **Document version** | v1.1; December 23, 2026; Draft |
| **Product owner** | Portfolio Author |
| **Executive sponsor** | Self-directed GitHub Portfolio Showcase (Computational Photography & Restoration CV) |
| **Delivery team** | Computer Vision Engineering, UX/UI, QA/Eval, Security/Privacy |
| **Target release** | v1.0 MVP Open-Source Release (Milestone: Local Apple Silicon Demo) |
| **Source of truth** | `photo-restore-cv` repository (README, `/docs`, `/evals`) |

## Document control and artifact ownership

| Version / date | Author | Change / decision | Status |
| --- | --- | --- | --- |
| v1.0 / 2026-12-23 | CV Engineering Lead | Initial AI PRD generated from master template for MVP local MacBook deployment | Draft |
| v1.1 / 2026-12-23 | CV Engineering Lead | Separate targets for repair and automatic detection; SSIM measured as improvement; 8-bit input only; `scikit-image` removed; review window toolkit chosen; AC-01 to AC-04 defined | Draft |

### Specification index and accountability

| Artifact / section | Accountable role | Evidence / link |
| --- | --- | --- |
| Product strategy, scope and requirements | Product Manager | Sections 1–3 |
| AI / CV behavior and human oversight | PM + AI Lead | Sections 4–5 |
| Model, architecture and integrations | Engineering Lead | Section 6 |
| Data and context specification | Data / AI Engineering Lead | Section 7 |
| Prompt and tool configuration | AI Engineering Lead | Section 8 (Marked N/A for pure CV; see config manifest) |
| Evaluation plan and results | Evaluation / QA Lead | Sections 9–10 |
| Safety, privacy and security | Security / Risk Lead | Section 11 |
| Experimentation and economics | Product Manager | Section 12 |
| Release, monitoring and roadmap | Delivery / Operations Lead | Sections 13–14 |

### Decision log

| ID / date | Decision and alternatives | Owner / evidence |
| --- | --- | --- |
| DEC-01 / 2026-12-23 | **Default to deterministic morphological top-hat/black-hat defect detection + Navier-Stokes / Telea inpainting (OpenCV).** Delivers zero-weight, fast, explainable restoration without hallucinating facial features or altering historical authenticity. | AI Lead / Section 6 |
| DEC-02 / 2026-12-23 | **Expose an interactive mask-review step before inpainting.** Prevents accidental removal of legitimate fine details (e.g., white shirt collars, specular eye glints, handwritten dates) that resemble dust specks. | UX + QA Lead / Section 4 |
| DEC-03 / 2026-12-23 | **100% offline local execution on Apple Silicon with non-destructive outputs.** Ensures irreplaceable family/archival scans never leave the user's device and originals are never overwritten. | Security Lead / Section 11 |
| DEC-04 / 2026-12-23 | **Mask review is the main workflow; automatic mode is tuned to be cautious.** Prototype testing showed detection, not inpainting, limits quality. | AI Lead / Section 9 |
| DEC-05 / 2026-12-23 | **Use OpenCV's own window for review.** It provides sliders and mouse input with no extra dependency. | UX Lead / Section 6 |
| DEC-06 / 2026-12-23 | **Review is the default; automatic repair needs `--auto` and prints a warning.** In informal tests on four portraits, automatic mode partly erased two mouths, which PSNR and SSIM did not reveal. | QA Lead / Section 11 |
| DEC-07 / 2026-12-23 | **Detected faces are left alone, in both automatic mode and the review window,** where only the user's brush can mark them, using the Haar cascade in `opencv-contrib-python`. No model download, so NFR-03 still holds. | QA Lead / Section 11 |

## 1. Product strategy and business case

| Field | Enter or link project-specific information |
| --- | --- |
| **Executive summary** | A local, offline computational photography tool that automatically detects scratches, dust specks, and creases on scanned archival photos using morphological filtering, lets users review/refine the defect mask, and restores damaged regions using Navier-Stokes or Telea fast-marching inpainting on Apple Silicon. |
| **Problem statement** | Archival photographs, historical records, and scanned blueprints degrade with scratches, dust specks, water spots, and fold creases. Manual Photoshop retouching is slow and expensive, while cloud-based AI photo restorers risk uploading private family/archival images and hallucinating altered faces. |
| **Current workflow** | Manual clone-stamp/healing-brush retouching in Photoshop ($25–$100+/image via freelancers) or uploading scans to subscription cloud restoration apps with privacy and generative-artifact concerns. |
| **Financial impact** | Automates baseline dust/scratch cleanup that otherwise costs $25–$100+ per image in manual retouching labor, cutting restoration turnaround from ~30–60 minutes to under 2 minutes per scan. *(Illustrative industry ranges.)* |
| **Target users** | **Primary:** Archivists, Genealogists, Photographers, Print/Scan Shops, Consumers restoring old prints. **Secondary:** CV Hiring Managers evaluating classical morphological CV & image-inpainting engineering. **Exclusions:** Generative face replacement or speculative colorization without explicit user opt-in. |
| **Product vision** | Drop in a scanned archival photo, visually inspect the auto-detected scratch/dust mask, tweak sensitivity if needed, and export a faithfully restored lossless PNG without altering non-damaged pixels. |
| **Value proposition** | Zero cloud uploads, zero subscription fees, zero facial hallucination, deterministic mathematical restoration (Telea / Navier-Stokes), non-destructive originals, and side-by-side before/after comparison views. |
| **AI feasibility** | **Classical CV approach:** Morphological top-hat (bright dust/scratches) and black-hat (dark creases) transforms isolate high-frequency defects; Telea / Navier-Stokes PDEs propagate surrounding texture gradients smoothly into masked regions. **Optional extension:** Lightweight local LaMa inpainting for large torn borders. |
| **Evidence** | Morphological defect masking paired with Telea/NS inpainting reliably restores thin scratches ($\le 5\text{ px}$ wide) and isolated dust specks while preserving 100% of unmasked original pixels. |
| **Assumptions** | Input images are reasonably focused scans/photos of physical prints. Very large missing areas (e.g., missing faces or >15% torn corners) exceed classical PDE inpainting limits and are flagged for manual or optional neural inpainting. |

### Strategic alignment and decision

| Business objective | Proposed outcome | Sponsor / timeframe |
| --- | --- | --- |
| Showcase classical computational photography rigor | Open-source GitHub repo with side-by-side restoration GIF, mask-stage visualizer, and `make run` setup | Portfolio Author / v1.0 |
| Preserve archival fidelity | 100% bit-identical preservation of unmasked pixels outside the defect mask | QA Lead / v1.0 |

## 2. Users, use cases and MVP scope

| Field | Enter or link project-specific information |
| --- | --- |
| **Primary persona** | **Archivist / Photo Restorer:** Needs to batch-clean dust specks and thin creases from scanned prints quickly while preserving authentic textures and facial likenesses. |
| **Secondary persona** | **CV Engineering Reviewer:** Evaluates morphological kernel tuning, false-positive suppression, PSNR/SSIM synthetic-defect benchmarks, and pipeline modularity. |
| **Jobs to be done** | When I scan an old scratched or dusty photograph, I want a local tool to isolate and cleanly fill the defects without altering undamaged areas, so I can preserve historical fidelity at minimal cost and effort. |
| **MVP in scope** | Single/folder 8-bit PNG/JPEG/TIFF ingestion; automated bright-dust/scratch (top-hat) and dark-crease (black-hat) mask generation; interactive sensitivity/kernel sliders; optional manual brush erase/add on mask; Telea vs. Navier-Stokes inpainting selector; side-by-side before/after preview; lossless PNG export. |
| **Out of scope** | Cloud hosting, generative face swapping/upscaling, automatic colorization, raw film-scanner driver integration, 16-bit images. |
| **Constraints** | Runs strictly locally on macOS (Apple Silicon) via Python + OpenCV; zero external network calls or paid APIs. |

### Use case inventory

| ID / priority | Trigger and workflow | Desired outcome / exception |
| --- | --- | --- |
| **UC-01 / [M]** | User loads scanned photo → clicks **Detect Defects** → reviews binary mask overlay → clicks **Restore** | Generates `restored_<filename>.png` and side-by-side `comparison_<filename>.png` with unmasked pixels untouched. |
| **UC-02 / [M]** | User switches between `INPAINT_TELEA` (Fast Marching) and `INPAINT_NS` (Navier-Stokes) or adjusts inpaint radius | Live preview updates restoration output so user can pick the cleanest texture continuation. |
| **UC-03 / [S]** | Fine white detail (e.g., eye catchlight) is erroneously masked | User adjusts sensitivity threshold or erases region from mask before running final inpainting. |

### User journey and human handoff

| Step | Actor and action | Output / handoff |
| --- | --- | --- |
| **1** | User loads degraded photo scan and selects defect mode (bright dust / dark creases / both) | Input validation (resolution, bit depth, read-only open) |
| **2** | Pipeline generates morphological defect mask and computes area percentage | Visual mask overlay (`overlay_<filename>.png`) for user review |
| **3** | User approves/tweaks mask and runs Telea or Navier-Stokes inpainting | Restored lossless PNG + JSON summary (`mask_area_pct`, `config`, `runtime_ms`) |

## 3. Functional and non-functional requirements

### Functional requirements

| ID / priority | The system shall… | Acceptance / trace |
| --- | --- | --- |
| **FR-01 / [M]** | Detect thin bright scratches/dust via morphological **top-hat** transform and dark creases via **black-hat** transform with configurable kernel size and intensity threshold. | AC-01; UC-01; AI Lead |
| **FR-02 / [M]** | Filter isolated false-positive noise and dilate the defect mask slightly (1–2 px) so anti-aliased scratch edges are fully covered. | AC-02; UC-01; Eng Lead |
| **FR-03 / [M]** | Restore masked pixels using OpenCV **Telea** (`cv2.INPAINT_TELEA`) or **Navier-Stokes** (`cv2.INPAINT_NS`) with configurable inpaint radius. | AC-03; UC-02; AI Lead |
| **FR-04 / [M]** | Guarantee exact pixel preservation (`restored[~mask] == original[~mask]`) and write outputs to a separate file/directory without modifying source scans. | AC-04; UC-01; Security Lead |

### Acceptance criteria

| ID | Passes when |
| --- | --- |
| **AC-01** | A bright scratch and speck are fully masked in bright mode and ignored in dark mode, and the reverse for dark damage. |
| **AC-02** | Marks smaller than `min_area` are dropped, and the mask grows by `dilate_px`. |
| **AC-03** | Both `telea` and `ns` change masked pixels, and repeat runs are identical. |
| **AC-04** | Pixels outside the mask are identical, the source file's SHA-256 is unchanged, and writing into the source folder is refused. |

### Non-functional requirements

| ID / dimension | Target / constraint | Verification |
| --- | --- | --- |
| **NFR-01 / latency** | End-to-end detect + inpaint $\le 1.5\text{ s}$ for a 1080p scan ($\sim 2\text{ MP}$) on Apple M5 Pro CPU. | Benchmark script across 10 sample scans |
| **NFR-02 / privacy** | 100% offline processing; zero image bytes sent over any network interface. | Network isolation test |
| **NFR-03 / footprint** | Zero neural-network weight downloads required for MVP; base install $< 150\text{ MB}$. | Clean `venv`/`uv` install check |
| **NFR-04 / fidelity** | Unmasked pixels exhibit exact zero difference ($\text{MAE} = 0.0$) against the original input. | Automated NumPy assertion test |

## 4. AI / CV behavior specification

| ID / behavior | Expected behavior | Unacceptable behavior / fallback |
| --- | --- | --- |
| **AB-01 / fidelity preservation** | Only modify pixels inside the approved binary defect mask. | Global blurring, sharpening, or altering undamaged regions. |
| **AB-02 / excessive-mask guard** | Warn user when detected defect mask exceeds $15\%$ of total image area (likely over-thresholding). | Blindly inpainting a large portion of a portrait or landscape. |
| **AB-03 / edge coverage** | Dilate scratch masks by 1–2 px so dark/bright halos around creases do not remain visible. | Leaving thin white/black ghost outlines along repaired scratches. |
| **AB-04 / determinism** | Identical inputs + `config.yaml` always yield bit-identical restored output images. | Non-deterministic random artifacts between runs. |

### Behavioral contract

| Field | Enter or link project-specific information |
| --- | --- |
| **Input contract** | Local `.png`, `.jpg`, `.jpeg`, `.tif`, or `.tiff` 8-bit image file + `config.yaml` (`mode`, `kernel_size`, `threshold`, `texture_weight`, `min_area`, `dilate_px`, `inpaint_radius`, `method`, `max_mask_pct`). |
| **Output contract** | `restored_<name>.png`, `mask_<name>.png`, `overlay_<name>.png`, side-by-side `comparison_<name>.png`, and `summary_<name>.json` JSON (`status`, `mask_area_pct`, `reviewed`, `config`, `runtime_ms`). |
| **Abstention rule** | If `mask_area_pct > 15%`, halt auto-inpainting in CLI batch mode with status `MASK_TOO_LARGE` and prompt user to raise threshold. |
| **Human oversight** | User reviews mask overlay before finalizing restoration on high-value archival prints. |

## 5. Agent actions, permissions and oversight

*Not applicable for MVP: This is a passive, local image-processing utility with zero autonomous external actions, cloud writes, or destructive edits to source files.*

## 6. Model and system architecture

| Dimension | Required capability / constraint | Evidence and decision |
| --- | --- | --- |
| **Defect detection** | Bright/dark thin scratches, specks, and creases. | Morphological top-hat & black-hat transforms + contrast- and texture-aware threshold + connected-component size and shape filtering. |
| **Restoration engine** | Fast, smooth texture/gradient propagation into masked regions. | OpenCV `INPAINT_TELEA` (Fast Marching) and `INPAINT_NS` (Navier-Stokes). |
| **Operating constraints** | $\le 1.5\text{ s}$ per 2 MP scan on Apple Silicon CPU; $< 300\text{ MB}$ peak RAM. | Meets target comfortably with zero GPU requirement. |
| **Licensing** | Open-source BSD/Apache 2.0 (`opencv-contrib-python`, `numpy`) and MIT (`pyyaml`). | Zero commercial API or model-weight licensing risk. |

### System architecture

1. **Image Loader:** Read-only decode into NumPy BGR/Grayscale buffer.
2. **Morphological Defect Detector:** Compute Top-Hat (bright defects) and Black-Hat (dark creases) → threshold → connected-component area filter → 1–2 px dilation.
3. **Safety Guard:** Compute `mask_area_pct`; warn/abort if exceeding `max_mask_pct` (default 15%).
4. **Inpainting Engine:** Execute `cv2.inpaint(img, mask, radius, method)` (`TELEA` or `NS`).
5. **Exact-Preserve Composite & Export:** Force `output[~mask] = original[~mask]` → export lossless PNG + mask + comparison strip.

## 7. Data and context requirements

| Data source / ID | Owner / access / permitted use | Quality and freshness |
| --- | --- | --- |
| **DS-01 / Bundled Sample Scans** | Repo `/assets/sample_photos/` (one public-domain portrait, two CC BY 2.0 photos; sources listed there) | 3 clean images. Real damaged scans still to be added. |
| **DS-02 / Synthetic Degradation Suite** | Repo `/evals/synthetic_degrader.py` | Takes clean reference images and procedurally overlays known scratches/dust masks to measure exact PSNR & SSIM recovery. |

## 8. Prompt and context engineering

*Not applicable: This tool relies entirely on deterministic morphological image processing and PDE inpainting with no LLM prompts or context windows. All tunable parameters are version-controlled in `config.yaml`.*

## 9. Evaluation specification: metrics and gates

| Eval ID / metric | Operational definition / method | Baseline → target |
| --- | --- | --- |
| **EV-01a / PSNR, mask known** | Worst-case PSNR gain over the damaged image when the exact damage mask is supplied | — → $\ge +4.0\text{ dB}$ |
| **EV-01b / PSNR, automatic** | Worst-case PSNR gain with automatic detection and default settings | — → $> 0\text{ dB}$ (never makes a test photo worse) |
| **EV-01c / PSNR, faded** | EV-01b on copies with contrast cut to a quarter | — → $> 0\text{ dB}$ |
| **EV-02 / SSIM, automatic** | Worst-case SSIM change against the damaged image | — → $> 0$ |
| **EV-03 / unmasked integrity** | Max absolute pixel difference outside the binary defect mask | — → $0$ (bit-exact) |
| **EV-04 / processing latency** | Median end-to-end runtime per 1080p image on Apple M5 Pro | — → $\le 1.5\text{ s}$ |

## 10. Evaluation dataset, scoring and acceptance

### Gherkin acceptance criteria: dataset-level

```
Given a clean reference image degraded with synthetic scratches and dust specks
And candidate configuration config.yaml (v1.0)
When the Old Photo Scratch & Dust Inpainting Tool executes end-to-end
Then PSNR shall improve by at least +4.0 dB when the damage mask is known
And PSNR and SSIM shall both improve with automatic detection
And 100% of pixels outside the defect mask shall remain bit-identical to the input
And processing time shall be <= 1.5 seconds per 1080p image on Apple Silicon.
```

## 11. Safety, privacy and guardrails

| Risk / ID | Preventive / detective control | Test and owner |
| --- | --- | --- |
| **R-01 / Overwriting irreplaceable scans** | Strict read-only input handling; outputs written to separate `restored/` path. | SHA-256 checksum test; Security Lead |
| **R-02 / Over-masking faces/details** | `max_mask_pct` guard (`15%`) + interactive mask-review preview step. | Over-threshold unit test; QA Lead |
| **R-04 / Erased facial features (reduced)** | Review by default; both modes leave detected faces unmarked and report how many were found. `--auto` warns that it can miss some. | Face-protection tests, including sideways scans. Profile and strongly tilted faces can still be missed; QA Lead |
| **R-03 / Cloud privacy leakage** | 100% offline execution; zero external API dependencies. | Network-disabled run test; Security Lead |

## 12. Experimentation, KPIs and AI economics

| KPI / definition | Baseline → target | Source / cadence / owner |
| --- | --- | --- |
| **Time per photo cleanup** | ~30–60 min manual → <2 min local tool + review | Timed benchmark; per release |
| **Retouching cost per image** | $25–$100+ freelancer → $0 incremental (local) | Pricing comparison; quarterly |

### Illustrative Financial Model (Archival project: 200 scanned photos)

* **Manual retouching baseline:** 200 photos × $30 = **$6,000**
* **Local tool + quick human mask review:** ~6 hrs × $35/hr = **$210** + **$0 API cost**
* **Estimated gross savings:** **~$5,790 per archival batch** *(hypothetical arithmetic for portfolio illustration)*

## 13. Release readiness and sign-off

| Gate | Exit criteria / evidence | Status / owner |
| --- | --- | --- |
| **G1 / value and scope** | Approved AI PRD & MVP scope | Pass / PM |
| **G2 / architecture** | Top-hat/black-hat detector + Telea/NS engine implemented | Pass / Eng Lead |
| **G3 / evaluations** | EV-01a through EV-04 benchmarks logged in README | Pass on synthetic damage; real scans pending / QA Lead |
| **G4 / safety & integrity** | Bit-exact unmasked check & SHA-256 source test passed | Pass / Security Lead |

## 14. Production monitoring and product roadmap

| Release | Objective / scope | Exit criterion / date |
| --- | --- | --- |
| **R0 / prototype** | CLI script detecting scratches + running Telea/NS inpainting on bundled scan | Before/after GIF generated |
| **R1 / MVP** | Add interactive mask review, excess-mask guard, synthetic PSNR/SSIM eval suite | All Section 9 gates passed |
| **R2 / expansion** | Optional local neural inpainting backend (e.g., LaMa ONNX/Core ML) for large torn borders | New accuracy/perf gates |