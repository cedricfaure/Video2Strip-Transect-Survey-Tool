#!/usr/bin/env python3
"""Make a synthetic transect video with known geometry, to test the tool
without real footage.

    python tests/make_synthetic.py OUT.mp4 --line orange|white [--torch]

The seabed is a random texture 1000 px per metre. The camera swims along the
line with uneven speed, heading wobble, sideways drift and a height change.
Ground truth (length, mark positions) is written next to the video as JSON.
"""
import argparse
import json

import cv2
import numpy as np

PPM = 600  # texture px per metre


def seabed(length_m, width_m, rng):
    h, w = int(length_m * PPM), int(width_m * PPM)
    img = np.zeros((h, w, 3), np.float32)
    for scale, amp in ((200, 60), (60, 45), (15, 35), (4, 25)):
        n = rng.normal(0, 1, (h // scale + 2, w // scale + 2, 3)).astype(np.float32)
        img += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    base = np.array([120, 140, 150], np.float32)  # sandy, BGR
    img = img + base
    # some "coral" blobs
    for _ in range(int(length_m * 25)):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        r = int(rng.uniform(10, 70))
        col = tuple(float(x) for x in rng.uniform(40, 220, 3))
        cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
        cv2.circle(img, c, max(2, r // 3), tuple(x * 0.6 for x in col), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_line(img, kind, x_of_y, mark_every=1.0):
    h = img.shape[0]
    ys = np.arange(h)
    marks = []
    if kind == "orange":
        th = max(2, int(0.004 * PPM))  # 4 mm line
        pts = np.stack([x_of_y(ys), ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, (20, 110, 245), th, cv2.LINE_AA)
        for m in np.arange(0.5, h / PPM, mark_every):
            y = int(m * PPM)
            x = int(x_of_y(y))
            cv2.rectangle(img, (x - th, y - int(0.02 * PPM)),
                          (x + th, y + int(0.02 * PPM)), (15, 15, 15), -1)
            marks.append(float(m))
    else:
        tw = 0.013 * PPM  # 13 mm tape
        for y in range(h):
            x = x_of_y(y)
            x0, x1 = int(round(x - tw / 2)), int(round(x + tw / 2))
            img[y, x0:x1] = (235, 238, 240)
        for cm in range(int(h / PPM * 100)):
            y = int(cm / 100 * PPM)
            x = x_of_y(y)
            L = tw * (0.9 if cm % 10 == 0 else 0.4)
            cv2.line(img, (int(x - tw / 2), y), (int(x - tw / 2 + L), y),
                     (20, 20, 20), 1)
    return marks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--line", choices=("orange", "white"), default="orange")
    ap.add_argument("--torch", action="store_true")
    ap.add_argument("--length", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--clutter", action="store_true",
                    help="add pale branching coral (white strokes and blobs)")
    ap.add_argument("--rocks", action="store_true",
                    help="add dark rocks beside the line")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    width_m = 2.4
    tex = seabed(a.length + 2, width_m, rng)
    cx = tex.shape[1] / 2
    x_of_y = lambda y: cx + 0.03 * PPM * np.sin(np.asarray(y) / PPM * 0.9)
    if a.rocks:
        # dark rocks and shadows right next to the line (false-mark bait)
        for _ in range(int(a.length * 4)):
            y = int(rng.uniform(0, tex.shape[0]))
            side = rng.choice([-1, 1])
            x = int(x_of_y(y) + side * rng.uniform(0.006, 0.02) * PPM)
            cv2.circle(tex, (x, y), int(rng.uniform(0.01, 0.03) * PPM),
                       (25, 30, 30), -1, cv2.LINE_AA)
    if a.clutter:
        # pale branching coral: many short bright colourless strokes and
        # blobs, some right next to the line (confuses a white-tape finder)
        for _ in range(int(a.length * 120)):
            y = int(rng.uniform(0, tex.shape[0]))
            x = int(rng.uniform(0, tex.shape[1]))
            if rng.random() < 0.3:
                x = int(x_of_y(y) + rng.normal(0, 0.08) * PPM)
            c = float(rng.uniform(200, 245))
            col = (c, c + rng.uniform(-8, 8), c - rng.uniform(0, 12))
            if rng.random() < 0.5:
                L = rng.uniform(0.02, 0.12) * PPM
                th = rng.uniform(-np.pi, np.pi)
                p2 = (int(x + L * np.cos(th)), int(y + L * np.sin(th)))
                cv2.line(tex, (x, y), p2, col, max(2, int(rng.uniform(0.004, 0.012) * PPM)), cv2.LINE_AA)
            else:
                cv2.circle(tex, (x, y), int(rng.uniform(0.005, 0.03) * PPM), col, -1, cv2.LINE_AA)
    marks = draw_line(tex, a.line, x_of_y)

    W, H = 1280, 720
    fps = 30
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    # camera along-track position (m), uneven speed
    y_m = 1.0
    t = 0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.hypot((xx - W / 2) / W, (yy - H / 2) / W)
    torch_field = np.clip(1.25 - 2.2 * rr ** 1.5, 0.25, 1.3)[..., None]
    start_m = y_m
    while y_m < a.length + 0.6:
        speed = 0.25 + 0.15 * np.sin(t / fps * 0.7)       # m/s
        heading = 0.12 * np.sin(t / fps * 0.5)            # rad
        drift = 0.08 * np.sin(t / fps * 0.33)             # m sideways
        height = 1.0 if y_m < a.length / 2 else 0.8       # relative height
        frame_w_m = 1.5 * height
        s = W / (frame_w_m * PPM)                          # frame px per tex px
        c, sn = np.cos(heading), np.sin(heading)
        # frame -> texture: centre at (cx+drift, y_m), rotated, scaled
        # swim direction = up the frame (decreasing frame y)
        A = np.array([[c / s, -sn / s], [sn / s, c / s]])
        ctr = np.array([cx + drift * PPM, y_m * PPM])
        # flip y so that moving forward = content moves down the frame
        F = A @ np.array([[1, 0], [0, -1]])
        t_ = ctr - F @ np.array([W / 2, H / 2])
        M = np.hstack([F, t_[:, None]])
        mapx = (M[0, 0] * xx + M[0, 1] * yy + M[0, 2]).astype(np.float32)
        mapy = (M[1, 0] * xx + M[1, 1] * yy + M[1, 2]).astype(np.float32)
        fr = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
        if a.torch:
            x = fr.astype(np.float32) * torch_field
            x *= np.array([1.15, 1.05, 0.6], np.float32)  # blue/green cast
            fr = np.clip(x, 0, 255).astype(np.uint8)
        vw.write(fr)
        y_m += speed / fps
        t += 1
    vw.release()
    gt = {"line": a.line, "frames": t, "camera_start_m": start_m,
          "camera_end_m": y_m, "marks_m": marks}
    with open(a.out + ".json", "w") as fh:
        json.dump(gt, fh, indent=1)
    print(gt)


if __name__ == "__main__":
    main()
