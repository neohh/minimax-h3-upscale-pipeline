# MiniMax H3 — stable texture at 1088p/1664p on a 16 GB GPU

A working two-stage pipeline for turning a grey clay blockout into a textured,
**temporally stable** clip with MiniMax H3 in ComfyUI, and then doubling its
resolution **without** the texture swimming frame-to-frame.

Everything here is local and free. Tested on RTX 5080 16 GB (Windows + ComfyUI
in Docker), 124-frame clips at 24 fps. The graphs are the API form of the exact
workflows that produced the numbers below.

> **По-русски, коротко.** Две стадии: (1) CodecOPSD + DMD 8 шагов даёт стабильный
> клип 1088×608 из глиняного блокинга; (2) RealESRGAN ×2 → AV-латент →
> `MMH3 Ultimate Upscale` с **denoise 0.25 и 4 шагами** даёт 1664×960 за ~10 минут.
> Мерцания нет потому, что структура уже зафиксирована в латенте, а второй проход
> только дочищает на 25 %, а не перерисовывает кадр. Всё что «плыло» раньше —
> это denoise 0.5–1.0 или покадровые реставраторы вроде FlashVSR.

```
clay blockout ──▶ [ 1. BASE ] CodecOPSD + DMD 8 steps ──▶ 1088×608 textured clip
                                                              │
                                    [ 2. UPSCALE ] RealESRGAN ×2 ──▶ Lanczos 1664×960
                                                              │
                     VAE encode (video+audio) ──▶ MMH3 Ultimate Upscale
                                        4 steps, beta, denoise 0.25, sa_solver
                                                              │
                                                        1664×960 clip
```

---

## Why this works (the short version)

H3 has two very different failure modes, and most "upscale" recipes hit the
wrong one:

1. **Re-synthesis shimmer.** Every generative pass that redraws pixels at high
   noise (denoise 0.6–1.0, `start_noise 0.63`, video restorers like FlashVSR)
   invents the micro-detail **again on every frame**. Brick edges, mortar lines
   and snow grain then breathe and crawl. This is the shimmer.
2. **Detail without structure.** Classical upscalers (Lanczos, LBH fallback
   interpolation) are perfectly stable but add no detail at all — soft.

The fix is to keep the **structure fixed in a latent** and only refine it
lightly:

- stage 1 generates at a modest resolution where CodecOPSD's token pruning
  keeps sampling cheap and the temporal attention strong → stable texture;
- stage 2 only **re-denoses the upscaled AV latent by 25 %** for 4 steps. The
  composition is already there; the model just sharpens it. Structure can't
  float because it is the input, not a guess.

`denoise 0.25` + 4 turbo steps is the whole trick. Everything that cost us hours
of flicker used `denoise 0.5–1.0` on top of the same latent.

### Measured (124 frames, luma high-pass on a brick patch)

| clip | detail `amp` | change/frame | ratio (`change/amp`) |
|---|---|---|---|
| base 832×480, 20 steps | 6.06 | 5.20 | 0.86 |
| base 1088×608, DMD 8 steps | 6.76 | 6.02 | 0.89 |
| **upscale 1664×960 (this repo)** | **6.78** | **5.62** | **0.83** |

Same detail as the bigger native render, but the frame-to-frame churn is lower
than both. All three measured after resampling to 832×480, same patch, same
metric (`scripts/measure.py`).

Timings on 16 GB:

| stage | setting | time (124 f) |
|---|---|---|
| base | 1088×608, DMD 8 steps, drop 66 | 11 min |
| upscale | 1664×960, 4 steps, denoise 0.25, 2 tiles 960×960 | 10 min 33 s |
| upscale | same, but 2 tiles 2176×1536 and 13 steps | OOM / 30 min+ |

---

## Requirements

Models (ComfyUI folder in brackets):

| file | size | where |
|---|---|---|
| `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 21 GB | `models/diffusion_models` |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB | `models/text_encoders` |
| `minimax_h3_video_vae_fp16.safetensors` | 0.6 GB | `models/vae` |
| `minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB | `models/vae` |
| `minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors` | 620 MB | `models/loras` |
| `minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors` | 2.3 GB | `models/loras` |
| `codecopsd_minimax_h3_ref2va.safetensors` | 2.6 GB | `models/loras` |
| `RealESRGAN_x2.pth` | 64 MB | `models/upscale_models` |

Custom nodes:

- **ComfyUI-CodecOPSD** — reference-token pruning for H3 (stage 1). Without it,
  a 124-frame 1088×608 sample does not fit comfortably in 16 GB.
- **Comfyui-MMH3-UltimateUpscale** — `MMH3 Ultimate Upscale` +
  `MMH3 Temporal/Spatial Split Params` (stage 2). It does the tile loop,
  boundary anchoring and seam stitching internally.

On 16 GB the W4A8 checkpoint (`minimax_h3_ref2va_pruned_w4a8_mixed`) is a valid
fallback if int8 OOMs with your clip length.

---

## Usage

```bash
# 1. clay blockout -> textured clip
python scripts/h3run.py base \
    --clay clay_124.mkv --ref plate.png \
    --width 1088 --height 608 --length 124 \
    --prompt-file prompt.txt --out-name court_base --wait

# 2. 2x upscale + light refine
python scripts/h3run.py upscale \
    --video court_base.mp4 --ref plate.png \
    --width 1664 --height 960 --length 124 --denoise 0.25 \
    --prompt-file prompt.txt --out-name court_up --wait
```

`--prompt-file` is the same prompt that made the clip (stage 2 reuses it for
conditioning; it does not need new text). Omit `--ref` / `--video` / `--clay`
to use the file names baked into the workflow.

Output lands in `<ComfyUI>/output/video/<out-name>_00001_.mp4` with the audio
track carried through from the base clip.

The graphs are plain ComfyUI API workflows in `workflows/`. You can also POST
them yourself; `h3run.py` just stages the media into `ComfyUI/input`, patches
paths/resolution/seed and polls `/history`.

### Tuning

| knob | effect | guidance |
|---|---|---|
| `--denoise` | how much of the picture is re-invented | 0.15 calmest, **0.25 default**, 0.35 more detail, >0.4 shimmer returns |
| `--steps` | quality per tile | 4 with turbo LoRA; 8 costs 2× and changes little |
| `--chunk` | temporal chunk length (multiple of 17) | 136 = whole 124-frame clip in one chunk. 68/17 if VRAM is tight |
| `--grid-cols` | spatial tiles | 2 × 960 px for 1664 wide. 1 tile OOMs on 16 GB |
| `--drop` (base) | CodecOPSD reference token pruning | 66 default; 72 cheaper, weaker adherence |

Stage 2 memory is set by **one tile**, not by the clip: that is why 1664×960
fits at all. Time is set by tiles × chunks × steps.

---

## What does NOT work (tested, so you don't repeat it)

| approach | result |
|---|---|
| FlashVSR 2× / Real-ESRGAN video / "AI upscale" in a browser | detail appears, then crawls — a restorer redraws micro-detail per frame. Ratio *increases* on motion |
| LBH latent upscale alone | public weights fall back to interpolation: smooth, zero new detail |
| ChainUpscale with `start_noise 0.63`, 37 latent steps | structurally fine but 30–60 min and still soft-shifts; OOM at 1664×960 on 16 GB |
| High-pass texture lock + Lanczos | −20 % churn, but no new detail: "stable but soft" — this repo beats it on both axes |
| Lower steps to 2 to "fit in memory" | steps do not change activation memory, only time. Tiles do |
| 22-frame tests | H3 is trained on 124–362 frames; shorter clips leave blockout residue and lie about quality |

---

## Repo layout

```
workflows/h3_codecopsd_base_api.json     stage 1, API format
workflows/h3_mmh3_upscale_api.json       stage 2, API format
scripts/h3run.py                         stage media, patch graph, submit, poll
scripts/measure.py                       amp / change / ratio stability metric
assets/                                  the comparison frames and motion strips
```

---

## Credits

- **CodecOPSD** — reference-token pruning + LoRA for H3 (stage 1 relies on it).
- **MMH3 Ultimate Upscale** node pack — tiled latentspace refine (stage 2).
- The upscale recipe (RealESRGAN ×2 → AV latent → 4-step `denoise 0.25`
  re-draw, temporal 136/17, spatial tiling) follows **Mickmumpitz's
  `H3-UPSCALE` workflow**; this repo is the 16 GB / API-format, measured
  version of it.
- MiniMax H3, and the DMD 8-step turbo LoRA used in stage 1.

MIT.
