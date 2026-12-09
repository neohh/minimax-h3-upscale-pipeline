#!/usr/bin/env python3
"""
Submit the bundled MiniMax H3 API workflows to a running ComfyUI server.

Two stages:

  base     - clay blockout -> textured 832x480 / 1088x608 clip (CodecOPSD + DMD 8 steps)
  upscale  - any clip -> 2x (RealESRGAN x2 -> AV latent -> MMH3 Ultimate Upscale, denoise 0.25)

Examples
--------
  python h3run.py base --clay clay.mp4 --ref plate.png --out-name court_base
  python h3run.py upscale --video court_base.mp4 --ref plate.png --out-name court_up

Both stages copy the media into the ComfyUI input folder, patch the graph,
POST it to /prompt and (with --wait) poll /history until the job finishes.

Env:
  COMFY_URL        default http://127.0.0.1:8188
  COMFY_INPUT      default <ComfyUI>/input next to this repo, else ./input
"""
import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
WF_DIR = HERE.parent / "workflows"
SERVER = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
DRY_RUN = False


def api(path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        SERVER + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8")
    return json.loads(body) if body.strip() else {}


def input_dir(cli_value):
    if cli_value:
        return Path(cli_value)
    if os.environ.get("COMFY_INPUT"):
        return Path(os.environ["COMFY_INPUT"])
    guess = HERE.parent.parent / "ComfyUI" / "input"
    return guess if guess.is_dir() else Path("input")


def stage(path, dst_dir):
    src = Path(path)
    if not src.exists():
        sys.exit(f"file not found: {src}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return src.name


def load_wf(name):
    return json.loads((WF_DIR / name).read_text(encoding="utf-8"))


def submit(graph, wait, label):
    if DRY_RUN:
        print(json.dumps(graph, ensure_ascii=False, indent=2))
        return
    pid = api("/prompt", {"prompt": graph, "client_id": str(uuid.uuid4())})["prompt_id"]
    print(f"queued {label}: {pid}")
    print(f"progress: {SERVER}/?prompt_id={pid}")
    if not wait:
        return
    t0 = time.time()
    while True:
        time.sleep(5)
        hist = api(f"/history/{pid}")
        if pid not in hist:
            continue
        entry = hist[pid]
        status = entry.get("status", {})
        print(f"finished in {time.time() - t0:.0f}s: {status.get('status_str', 'ok')}")
        for msg in status.get("messages", []):
            if msg and msg[0] in ("execution_error", "execution_interrupted"):
                print(json.dumps(msg, ensure_ascii=False, indent=2)[:3000])
        for node_id, outputs in entry.get("outputs", {}).items():
            for kind, value in outputs.items():
                print(f"  output[{node_id}].{kind}: {json.dumps(value, ensure_ascii=False)[:400]}")
        return


def prompt_text(args):
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    return args.prompt


def cmd_base(args):
    wf = load_wf("h3_codecopsd_base_api.json")
    d = input_dir(args.input_dir)
    clay = stage(args.clay, d) if args.clay else wf["6"]["inputs"]["file"]
    ref = stage(args.ref, d) if args.ref else wf["8"]["inputs"]["image"]

    enc = wf["9"]["inputs"]
    enc["prompt"] = prompt_text(args)
    enc["width"], enc["height"], enc["length"] = args.width, args.height, args.length
    enc["drop_rate"] = args.drop
    wf["6"]["inputs"]["file"] = clay
    wf["8"]["inputs"]["image"] = ref
    wf["14"]["inputs"]["steps"] = args.steps
    wf["15"]["inputs"]["noise_seed"] = args.seed
    wf["21"]["inputs"]["filename_prefix"] = f"video/{args.out_name}"
    submit(wf, args.wait, f"base {args.width}x{args.height} {args.length}f")


def cmd_upscale(args):
    wf = load_wf("h3_mmh3_upscale_api.json")
    d = input_dir(args.input_dir)
    video = stage(args.video, d) if args.video else wf["7"]["inputs"]["file"]
    ref = stage(args.ref, d) if args.ref else wf["9"]["inputs"]["image"]

    wf["7"]["inputs"]["file"] = video
    wf["9"]["inputs"]["image"] = ref
    cond = wf["10"]["inputs"]
    cond["prompt"] = prompt_text(args)
    cond["width"], cond["height"], cond["length"] = args.width, args.height, args.length

    wf["13"]["inputs"]["width"], wf["13"]["inputs"]["height"] = args.width, args.height
    sp = wf["18"]["inputs"]
    sp["upscale_width"], sp["upscale_height"] = args.width, args.height
    sp["grid_rows"], sp["grid_cols"] = args.grid_rows, args.grid_cols
    sp["spatial_w_overlap"], sp["spatial_h_overlap"] = args.overlap_w, args.overlap_h

    wf["17"]["inputs"]["chunk_length"] = args.chunk
    wf["17"]["inputs"]["temporal_overlap"] = args.chunk_overlap
    wf["19"]["inputs"]["steps"] = args.steps
    wf["19"]["inputs"]["denoise"] = args.denoise
    wf["20"]["inputs"]["noise_seed"] = args.seed
    wf["27"]["inputs"]["filename_prefix"] = f"video/{args.out_name}"
    submit(wf, args.wait, f"upscale {args.width}x{args.height} denoise {args.denoise}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    def common(sp):
        sp.add_argument("--ref", help="look plate image (copied into ComfyUI/input)")
        sp.add_argument("--prompt", default="", help="generation prompt")
        sp.add_argument("--prompt-file", help="read prompt from a text file")
        sp.add_argument("--seed", type=int, default=2026)
        sp.add_argument("--out-name", default="H3_out")
        sp.add_argument("--input-dir", help="ComfyUI input folder")
        sp.add_argument("--wait", action="store_true", help="poll until the job finishes")
        sp.add_argument("--json-only", action="store_true", help="print the patched graph instead of submitting")

    b = sub.add_parser("base", help="clay blockout -> textured clip (CodecOPSD)")
    common(b)
    b.add_argument("--clay", help="clay/blockout video")
    b.add_argument("--width", type=int, default=1088)
    b.add_argument("--height", type=int, default=608)
    b.add_argument("--length", type=int, default=124)
    b.add_argument("--steps", type=int, default=8, help="DMD 8-step LoRA -> keep 8")
    b.add_argument("--drop", type=int, default=66, help="CodecOPSD reference token drop rate")
    b.set_defaults(func=cmd_base)

    u = sub.add_parser("upscale", help="2x upscale + light H3 refine (MMH3 Ultimate Upscale)")
    common(u)
    u.add_argument("--video", help="clip to upscale")
    u.add_argument("--width", type=int, default=1664)
    u.add_argument("--height", type=int, default=960)
    u.add_argument("--length", type=int, default=124)
    u.add_argument("--steps", type=int, default=4)
    u.add_argument("--denoise", type=float, default=0.25, help="0.15 safer, 0.35 more detail")
    u.add_argument("--chunk", type=int, default=136, help="frames per temporal chunk, multiple of 17")
    u.add_argument("--chunk-overlap", type=int, default=17)
    u.add_argument("--grid-rows", type=int, default=1)
    u.add_argument("--grid-cols", type=int, default=2)
    u.add_argument("--overlap-w", type=int, default=256)
    u.add_argument("--overlap-h", type=int, default=128)
    u.set_defaults(func=cmd_upscale)

    args = p.parse_args()
    if args.json_only:
        globals()["DRY_RUN"] = True
        args.wait = False
    args.func(args)


if __name__ == "__main__":
    main()
