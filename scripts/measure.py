#!/usr/bin/env python3
"""
Texture stability metric used to compare H3 outputs.

For a region (crop) it reports, in H.264 8-bit luma:

  amp     mean |frame - gaussian(frame, sigma)|   -> how much fine detail exists
  change  mean |HF[t+1] - HF[t]|                   -> how much that detail moves
  ratio   change / amp                             -> relative shimmer

Lower ratio = calmer texture. amp alone only says "sharper".
Compare clips at the SAME pixel size: pass --ref 832x480 to resample both.

  python measure.py base.mp4 --crop 700,300,100,100 --ref 832x480
  python measure.py up.mp4   --crop 1400,600,200,200 --ref 832x480
"""
import argparse

import cv2
import numpy as np


def load(path, size=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if size:
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        out.append(gray)
    cap.release()
    return out


def stats(frames, crop, sigma):
    x, y, w, h = crop
    hf = []
    for f in frames:
        patch = f[y:y + h, x:x + w]
        hf.append(patch - cv2.GaussianBlur(patch, (0, 0), sigma))
    amp = float(np.mean([np.mean(np.abs(v)) for v in hf]))
    change = float(np.mean([np.mean(np.abs(hf[i + 1] - hf[i])) for i in range(len(hf) - 1)]))
    return amp, change, change / amp if amp else float("nan")


def parse_crop(text, frames):
    if not text:
        h, w = frames[0].shape
        return (w // 8, h // 4, w // 4, h // 4)
    x, y, w, h = (int(v) for v in text.split(","))
    return (x, y, w, h)


def parse_size(text):
    if not text:
        return None
    w, h = text.lower().split("x")
    return (int(w), int(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--crop", help="x,y,w,h in the (resampled) frame")
    ap.add_argument("--ref", help="resample every clip to WxH before measuring, e.g. 832x480")
    ap.add_argument("--sigma", type=float, default=1.2)
    args = ap.parse_args()

    size = parse_size(args.ref)
    print(f"{'clip':<44}{'frames':>7}{'amp':>9}{'change':>9}{'ratio':>8}")
    for path in args.videos:
        frames = load(path, size)
        crop = parse_crop(args.crop, frames)
        amp, change, ratio = stats(frames, crop, args.sigma)
        print(f"{path[-43:]:<44}{len(frames):>7}{amp:>9.2f}{change:>9.2f}{ratio:>8.2f}")


if __name__ == "__main__":
    main()
