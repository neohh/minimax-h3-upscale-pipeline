# v1.0.0 — stable H3 texture on 16 GB

First public cut of the two-stage MiniMax H3 pipeline: **CodecOPSD base** →
**MMH3 Ultimate Upscale**.

## What's inside

- `workflows/h3_codecopsd_base_api.json` — clay blockout → 1088×608 textured
  clip. CodecOPSD token pruning (drop 66) + DMD 8-step turbo, 124 frames,
  ~11 min on RTX 5080 16 GB.
- `workflows/h3_mmh3_upscale_api.json` — 2× upscale + light refine.
  RealESRGAN ×2 → Lanczos 1664×960 → AV latent → `MMH3 Ultimate Upscale`
  (1 temporal chunk, 2 tiles 960×960, beta 4 steps, **denoise 0.25**,
  `sa_solver`), ~10 min 33 s.
- `scripts/h3run.py` — stages media into `ComfyUI/input`, patches the graph,
  POSTs to `/prompt`, optionally waits.
- `scripts/measure.py` — the stability metric used below.

## Results (124 frames, brick patch, compared at 832×480)

| clip | detail `amp` | change/frame | ratio |
|---|---|---|---|
| base 832, 20 steps | 6.06 | 5.20 | 0.86 |
| base 1088, DMD 8 | 6.76 | 6.02 | 0.89 |
| **upscale 1664 (this release)** | **6.78** | **5.62** | **0.83** |

Native-render detail at upscale cost, and less frame-to-frame churn than either
base. Tile seams checked: the per-column motion profile matches the base clip,
no frozen strips.

## The one line that matters

`denoise 0.25` with 4 turbo steps on an already-fixed latent. Every version that
shimmered used 0.5–1.0 or a per-frame restorer. Structure stays because it is
the input, not a re-guess.

## Requirements

ComfyUI + `ComfyUI-CodecOPSD` + `Comfyui-MMH3-UltimateUpscale`, 16 GB VRAM
minimum, plus the models listed in the README table. Nothing paid.

Full write-up, tuning table and the list of dead ends: see `README.md`.
