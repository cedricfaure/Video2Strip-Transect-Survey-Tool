#!/usr/bin/env python3
"""
transect_strip.py - turn a downward-facing GoPro transect video into one long
strip mosaic ("video ribbon"), using the transect line as the guide.

Method (automates the manual "central band" collage):
  1. Read every frame (or every Nth frame) of the video.
  2. Optionally correct residual lens distortion.
  3. Find the orange transect line in each frame and rotate/shift the frame so
     the line is vertical and centred (removes heading and sideways drift).
  4. Register each frame to the previous one (feature matching + RANSAC) to get
     the along-line movement and the change of scale (height changes).
  5. Paste only a narrow central band of each frame onto the strip, blending
     neighbouring bands smoothly.
  6. Find the black 1 m tape marks on the line and stretch each 1 m segment so
     the marks are exactly 1 m apart, at a fixed number of pixels per metre.

Outputs (in the output folder):
  <name>_strip.jpg        the mosaic, horizontal, start of transect on the left
  <name>_strip_scaled.jpg the mosaic resampled so marks are exactly 1 m apart
                          (only when enough marks are found)
  <name>_preview.jpg      small preview with metre ticks drawn
  <name>_marks.csv        position of each detected mark

Usage:  python transect_strip.py VIDEO.mp4 [options]
        python transect_strip.py --help
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def log(msg):
    print(msg, flush=True)


def make_undistort(w, h, k1):
    """Simple one-parameter radial correction (k1). 0 = off."""
    if abs(k1) < 1e-9:
        return None
    f = float(w)  # rough focal length for GoPro Linear (~ 90 deg HFOV)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    D = np.array([k1, 0, 0, 0], np.float64)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
    return m1, m2


def detect_line(img_small, min_contrast):
    """Find the orange line. Returns (x_at_centre_row, angle_rad, quality)
    in the coordinates of img_small, or None. angle = dx/dy slope as atan."""
    h, w = img_small.shape[:2]
    lab = cv2.cvtColor(img_small, cv2.COLOR_BGR2Lab).astype(np.float32)
    a = lab[:, :, 1]
    a = a - cv2.blur(a, (31, 31))  # local redness
    ys = np.arange(2, h - 2, 3)
    xs = a[ys].argmax(1)
    vals = a[ys, xs]
    keep = vals > min_contrast
    ys, xs = ys[keep], xs[keep]
    if len(ys) < 20:
        return None
    # RANSAC fit x = m*y + b
    rng = np.random.default_rng(0)
    best = None
    best_n = 0
    for _ in range(150):
        i, j = rng.choice(len(ys), 2, replace=False)
        if ys[i] == ys[j]:
            continue
        m = (xs[j] - xs[i]) / (ys[j] - ys[i])
        b = xs[i] - m * ys[i]
        n = np.sum(np.abs(xs - (m * ys + b)) < 3)
        if n > best_n:
            best_n, best = n, (m, b)
    if best is None:
        return None
    m, b = best
    inl = np.abs(xs - (m * ys + b)) < 3
    if inl.sum() < 20:
        return None
    m, b = np.polyfit(ys[inl], xs[inl], 1)
    cover = (ys[inl].max() - ys[inl].min()) / h
    if cover < 0.5:
        return None
    return m * (h / 2) + b, np.arctan(m), inl.sum() / len(np.arange(2, h - 2, 3))


def rect_matrix(xc, ang, w, h):
    """2x3 matrix that rotates the frame about (xc, h/2) so the line is
    vertical and moves the line to x = w/2."""
    cy = h / 2
    c, s = np.cos(ang), np.sin(ang)
    # line direction (sin a, cos a) in (x, y) -> want (0, 1): rotate by +ang
    R = np.array([[c, -s], [s, c]])
    t = np.array([w / 2, cy]) - R @ np.array([xc, cy])
    return np.hstack([R, t[:, None]])


def to3(M):
    return np.vstack([M, [0, 0, 1]])


def register(prev, cur, orb, bf):
    """Similarity transform mapping cur -> prev. Returns (M 2x3, n_inliers)."""
    k1, d1 = orb.detectAndCompute(prev, None)
    k2, d2 = orb.detectAndCompute(cur, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    matches = bf.match(d2, d1)
    if len(matches) < 10:
        return None, 0
    p2 = np.float32([k2[m.queryIdx].pt for m in matches])
    p1 = np.float32([k1[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(p2, p1, method=cv2.RANSAC,
                                         ransacReprojThreshold=1.5,
                                         maxIters=3000, confidence=0.995)
    if M is None:
        return None, 0
    return M, int(inl.sum())


def smooth(x, win):
    if win <= 1 or len(x) < 3:
        return x
    k = np.ones(win) / win
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, k, mode="same")[pad:pad + len(x)]


def interp_nans(v):
    v = v.copy()
    bad = ~np.isfinite(v)
    if bad.all():
        return v
    idx = np.arange(len(v))
    v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
    return v


# ----------------------------------------------------------------------------
# tape marks
# ----------------------------------------------------------------------------
def find_marks(strip, line_x, ppm_guess, half=8):
    """Black tape marks on the line. strip is vertical (along-track = rows),
    line at column line_x. A mark = the line gets darker AND loses its orange
    colour. Returns a sorted list of (row, score)."""
    col = strip[:, max(0, line_x - half):line_x + half + 1]
    v = cv2.cvtColor(col, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32).min(1)
    a = cv2.cvtColor(col, cv2.COLOR_BGR2Lab)[:, :, 1].astype(np.float32).max(1)

    def hp(x):
        k = int(ppm_guess * 0.25) | 1
        y = x - cv2.blur(x[:, None], (1, k))[:, 0]
        return y / (np.median(np.abs(y)) * 1.4826 + 1e-6)

    score = -hp(v) - hp(a)
    score = cv2.GaussianBlur(score[:, None], (1, 15), 0)[:, 0]
    gap = int(0.45 * ppm_guess)
    # all local maxima, strongest first, with a minimum gap
    order = np.argsort(-score)
    cand = []
    for y in order[:5000]:
        if score[y] < 2:
            break
        if all(abs(y - c) > gap for c, _ in cand):
            cand.append((int(y), float(score[y])))
    if not cand:
        return []
    top = np.median(sorted([c[1] for c in cand], reverse=True)[:4])
    thr = max(4.0, 0.45 * top)
    marks = sorted([c for c in cand if c[1] >= thr])
    # fill gaps of about 2x the usual spacing with the best weaker candidate
    if len(marks) >= 3:
        sp = np.median(np.diff([m[0] for m in marks]))
        out = [marks[0]]
        for m in marks[1:]:
            g = m[0] - out[-1][0]
            n = int(round(g / sp)) if g > 1.7 * sp else 1
            for j in range(1, n):
                exp = out[-1][0] + g * j / n
                near = [c for c in cand if abs(c[0] - exp) < 0.2 * sp
                        and c[1] >= 2.5]
                if near:
                    out.append(max(near, key=lambda c: c[1]))
            out.append(m)
        marks = sorted(out)
    return marks


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Build a strip mosaic from a downward GoPro transect video.")
    ap.add_argument("video", help="input video (e.g. GX010252.MP4)")
    ap.add_argument("-o", "--out", default=None,
                    help="output folder (default: next to the video)")
    ap.add_argument("--start", type=float, default=0,
                    help="start time in seconds (default 0)")
    ap.add_argument("--end", type=float, default=None,
                    help="end time in seconds (default: end of video)")
    ap.add_argument("--step", type=int, default=2,
                    help="use every Nth frame (default 2; 1 = every frame)")
    ap.add_argument("--band", type=float, default=0.12,
                    help="height of the central band used from each frame, "
                         "as a fraction of frame height (default 0.12)")
    ap.add_argument("--width", type=float, default=1.0,
                    help="fraction of frame width kept across the line "
                         "(default 1.0 = full width)")
    ap.add_argument("--k1", type=float, default=0.0,
                    help="radial lens correction, e.g. -0.05 (default 0 = off)")
    ap.add_argument("--ppm", type=int, default=1000,
                    help="pixels per metre of the scaled strip (default 1000 = 1 mm per pixel)")
    ap.add_argument("--line-contrast", type=float, default=12.0,
                    help="sensitivity of orange line detection (lower = more "
                         "sensitive, default 12)")
    ap.add_argument("--no-line", action="store_true",
                    help="do not use the line to straighten the strip")
    ap.add_argument("--no-marks", action="store_true",
                    help="skip the 1 m mark scaling")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        sys.exit(f"Video not found: {args.video}")
    name = os.path.splitext(os.path.basename(args.video))[0]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.video)),
                                   name + "_mosaic")
    os.makedirs(out, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit("Could not open the video (codec not supported?).")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(args.start * fps)
    f1 = nfr if args.end is None else min(nfr, int(args.end * fps))
    log(f"Video {W}x{H} @ {fps:.2f} fps, {nfr} frames; using {f0}-{f1} "
        f"every {args.step}")

    und = make_undistort(W, H, args.k1)
    SM = 0.5  # analysis scale
    ws, hs = int(W * SM), int(H * SM)

    def read_frames():
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        idx = f0
        while idx < f1:
            ok, fr = cap.read()
            if not ok:
                break
            if (idx - f0) % args.step == 0:
                if und is not None:
                    fr = cv2.remap(fr, und[0], und[1], cv2.INTER_LINEAR)
                yield idx, fr
            idx += 1
        cap.release()

    # ---------------- pass 1a: line detection ----------------
    t0 = time.time()
    log("Pass 1/3: finding the line in each frame ...")
    ids, xcs, angs = [], [], []
    for idx, fr in read_frames():
        small = cv2.resize(fr, (ws, hs), interpolation=cv2.INTER_AREA)
        r = None if args.no_line else detect_line(small, args.line_contrast)
        ids.append(idx)
        if r is None:
            xcs.append(np.nan)
            angs.append(np.nan)
        else:
            xcs.append(r[0] / SM)
            angs.append(r[1])
    if len(ids) < 10:
        sys.exit("Could not read frames from the video. If it is a GoPro HEVC "
                 "(H.265) file, see the README for converting it to H.264.")
    ids = np.array(ids)
    xcs = np.array(xcs, float)
    angs = np.array(angs, float)
    found = np.isfinite(xcs).mean() if len(xcs) else 0
    log(f"  line found in {found*100:.0f}% of {len(ids)} frames")
    if args.no_line or found < 0.2:
        if not args.no_line:
            log("  line rarely found: straightening disabled")
        xcs[:] = W / 2
        angs[:] = 0
    else:
        xcs = interp_nans(xcs)
        angs = interp_nans(angs)
        # robust smoothing (median then mean)
        win = max(3, int(round(0.5 * fps / args.step)) | 1)
        from numpy.lib.stride_tricks import sliding_window_view as swv
        p = win // 2
        xcs = np.median(swv(np.pad(xcs, p, mode="edge"), win), 1)
        angs = np.median(swv(np.pad(angs, p, mode="edge"), win), 1)
        xcs = smooth(xcs, win)
        angs = smooth(angs, win)

    # ---------------- pass 1b: registration ----------------
    log("Pass 2/3: registering consecutive frames ...")
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    S = np.ones(len(ids))      # cumulative scale (canvas px per rectified px)
    Y = np.zeros(len(ids))     # canvas row of frame centre
    X = np.zeros(len(ids))     # canvas sideways offset of frame centre
    ninl = np.zeros(len(ids), int)
    prev = None
    k = 0
    bad = 0
    for idx, fr in read_frames():
        Rm = rect_matrix(xcs[k], angs[k], W, H)
        Rs = Rm.copy()
        Rs[:, 2] *= SM
        small = cv2.resize(fr, (ws, hs), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        g = cv2.warpAffine(g, Rs, (ws, hs), borderMode=cv2.BORDER_REFLECT)
        g = clahe.apply(g)
        if prev is not None:
            M, n = register(prev, g, orb, bf)
            ok = M is not None and n >= 25
            if ok:
                s = np.hypot(M[0, 0], M[1, 0])
                ok = 0.9 < s < 1.1
            if not ok:
                # fallback: phase correlation (pure translation)
                (dx, dy), resp = cv2.phaseCorrelate(np.float32(g), np.float32(prev))
                M = np.array([[1, 0, dx], [0, 1, dy]], float)
                s = 1.0
                bad += 1
            ninl[k] = n
            # centre of cur in prev's rectified (small) coords
            cxy = M @ np.array([ws / 2, hs / 2, 1])
            d = (cxy - np.array([ws / 2, hs / 2])) / SM  # full-res px
            S[k] = S[k - 1] * s
            Y[k] = Y[k - 1] + S[k - 1] * d[1]
            X[k] = X[k - 1] + S[k - 1] * d[0]
        prev = g
        k += 1
        if k % 200 == 0:
            log(f"  {k}/{len(ids)} frames")
    log(f"  done ({bad} frames used fallback matching)")

    if not args.no_line:
        X[:] = 0  # the line defines the centre: no sideways drift
    else:
        X = smooth(X, 9)

    # direction: make Y increase along the swim
    if Y[-1] < Y[0]:
        Y = -Y
        flip = True
    else:
        flip = False

    # remove frames where the diver goes backwards / stops (keep monotone)
    order_ok = np.ones(len(ids), bool)
    ymax = -1e18
    for i in range(len(ids)):
        if Y[i] <= ymax:
            order_ok[i] = False
        else:
            ymax = Y[i]
    use = np.where(order_ok)[0]
    log(f"  {len(use)} frames move forward along the line")

    # ---------------- pass 2: render ----------------
    log("Pass 3/3: building the strip ...")
    band_h = args.band * H  # rows taken from each frame (full res, rect.)
    keepw = args.width * W
    Smax = S[use].max()
    cw = int(np.ceil(keepw * Smax)) + 4
    y_lo = Y[use].min() - H * Smax
    y_hi = Y[use].max() + H * Smax
    ch = int(np.ceil(y_hi - y_lo)) + 4
    if cw * ch > 400e6:
        sys.exit("Strip would be too large; use --start/--end or --width.")
    log(f"  raw strip size {cw} x {ch} px")
    acc = np.zeros((ch, cw, 3), np.float32)
    wsum = np.zeros((ch, cw), np.float32)

    # triangular weight profile along the band, full width across
    useset = set(use.tolist())
    k = 0
    for idx, fr in read_frames():
        if k not in useset:
            k += 1
            continue
        Rm = to3(rect_matrix(xcs[k], angs[k], W, H))
        # rectified -> canvas: scale about frame centre, then place
        s = S[k]
        sgn = -1.0 if flip else 1.0
        # (when the swim runs towards the top of the frame, turn frames 180
        # degrees so the strip is not mirrored)
        A = np.array([[sgn * s, 0, cw / 2 + sgn * X[k] - sgn * s * W / 2],
                      [0, sgn * s, (Y[k] - y_lo) - sgn * s * H / 2],
                      [0, 0, 1]])
        T = A @ Rm  # original -> canvas
        half = band_h * s / 2
        first, last = k == use[0], k == use[-1]
        # the first and last frames also give everything before / after them
        lo = H * s / 2 if first else half
        hi = H * s / 2 if last else half
        r0 = int(np.floor(Y[k] - y_lo - lo))
        r1 = int(np.ceil(Y[k] - y_lo + hi)) + 1
        r0, r1 = max(0, r0), min(ch, r1)
        if r1 <= r0:
            k += 1
            continue
        Troi = T.copy()
        Troi[1, 2] -= r0
        patch = cv2.warpAffine(fr, Troi[:2], (cw, r1 - r0),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpAffine(np.ones((H, W), np.uint8), Troi[:2],
                               (cw, r1 - r0), flags=cv2.INTER_NEAREST)
        rows = np.arange(r0, r1) - (Y[k] - y_lo)
        wr = np.clip(1.0 - np.abs(rows) / max(half, 1), 0, 1)
        if first:
            wr[rows < 0] = np.maximum(wr[rows < 0], 1e-2)
        if last:
            wr[rows > 0] = np.maximum(wr[rows > 0], 1e-2)
        wr = wr.astype(np.float32)
        cols = np.arange(cw) - cw / 2
        wc = (np.abs(cols) <= keepw * s / 2).astype(np.float32)
        wgt = wr[:, None] * wc[None, :] * valid
        acc[r0:r1] += patch.astype(np.float32) * wgt[..., None]
        wsum[r0:r1] += wgt
        k += 1
        if k % 200 == 0:
            log(f"  {k}/{len(ids)} frames")

    strip = np.zeros_like(acc, np.uint8)
    m = wsum > 1e-3
    strip[m] = np.clip(acc[m] / wsum[m][:, None], 0, 255).astype(np.uint8)
    # trim empty rows/cols
    rr = np.where(m.any(1))[0]
    cc = np.where(m.any(0))[0]
    strip = strip[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
    line_x = int(cw / 2 - cc[0])
    del acc, wsum

    horiz = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
    # after CCW rotation, the end of the strip (bottom) goes to the right
    # and the line ends up horizontal
    p_raw = os.path.join(out, f"{name}_strip.jpg")
    cv2.imwrite(p_raw, horiz, [cv2.IMWRITE_JPEG_QUALITY, 92])
    log(f"Saved {p_raw}")

    # ---------------- scale with 1 m marks ----------------
    marks = []
    if not args.no_marks and not args.no_line:
        ppm_guess = W * np.median(S[use]) / 1.6  # frame ~1.6 m wide (guess)
        marks = find_marks(strip, line_x, ppm_guess)
        # refine guess from the median spacing and redo
        if len(marks) >= 3:
            sp = np.median(np.diff([m_[0] for m_ in marks]))
            marks = find_marks(strip, line_x, sp)
        ys_m = np.array([m_[0] for m_ in marks], float)
        log(f"  found {len(ys_m)} dark marks on the line")
        with open(os.path.join(out, f"{name}_marks.csv"), "w", newline="") as fh:
            wr_ = csv.writer(fh)
            wr_.writerow(["mark", "position_px_raw_strip", "gap_px", "strength"])
            for i, (y_, s_) in enumerate(marks):
                gap = "" if i == 0 else y_ - marks[i - 1][0]
                wr_.writerow([i, y_, gap, round(s_, 1)])
        if len(ys_m) >= 3:
            gaps = np.diff(ys_m)
            med = np.median(gaps)
            ok = np.all((gaps > 0.5 * med) & (gaps < 2.0 * med))
            log(f"  mark spacing px: {gaps.astype(int).tolist()}")
            if not ok:
                log("  WARNING: uneven mark spacing (a mark may be missed or a "
                    "false one found); check the marks CSV and preview.")
            # piecewise-linear resample: mark i -> i metres
            L = strip.shape[0]
            # extend before first and after last mark with local spacing
            pos = np.concatenate([[ys_m[0] - gaps[0] * (ys_m[0] / gaps[0])],
                                  ys_m,
                                  [L - 1]])
            met = np.concatenate([[-(ys_m[0] / gaps[0])],
                                  np.arange(len(ys_m)),
                                  [len(ys_m) - 1 + (L - 1 - ys_m[-1]) / gaps[-1]]])
            out_len = int((met[-1] - met[0]) * args.ppm)
            m_out = met[0] + np.arange(out_len) / args.ppm
            src_rows = np.interp(m_out, met, pos).astype(np.float32)
            # local raw px per metre for each output row (along-track
            # derivative), also used across the line so tiles keep their
            # true shape even where the height above the bottom changed
            local = np.gradient(src_rows) * args.ppm  # raw px per metre
            local = np.clip(local, 0.3 * med, 3 * med)
            half_w = int(max(line_x, strip.shape[1] - line_x) *
                         args.ppm / local.min())
            out_w = 2 * half_w
            u = (np.arange(out_w, dtype=np.float32) - half_w) / args.ppm
            mapx = (line_x + u[None, :] * local[:, None]).astype(np.float32)
            mapy = np.repeat(src_rows[:, None], out_w, 1).astype(np.float32)
            scaled = cv2.remap(strip, mapx, mapy, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            del mapx, mapy
            # trim empty columns
            cols = np.where(scaled.max(axis=(0, 2)) > 0)[0]
            scaled = scaled[:, cols[0]:cols[-1] + 1]
            sh = cv2.rotate(scaled, cv2.ROTATE_90_COUNTERCLOCKWISE)
            p_sc = os.path.join(out, f"{name}_strip_scaled.jpg")
            cv2.imwrite(p_sc, sh, [cv2.IMWRITE_JPEG_QUALITY, 92])
            log(f"Saved {p_sc}  ({args.ppm} px per metre, first mark = 0 m)")
            # preview with ticks
            x0 = int(-met[0] * args.ppm)
            pv = sh.copy()
            for i in range(len(ys_m)):
                x = x0 + i * args.ppm
                cv2.line(pv, (x, 0), (x, pv.shape[0] - 1), (0, 255, 255), 3)
                cv2.putText(pv, f"{i} m", (x + 8, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            2, (0, 255, 255), 4)
            f = 2400 / pv.shape[1] if pv.shape[1] > 2400 else 1
            pv = cv2.resize(pv, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(out, f"{name}_preview.jpg"), pv)
        else:
            log("  not enough marks found for 1 m scaling; raw strip only")
    if not os.path.exists(os.path.join(out, f"{name}_preview.jpg")):
        f = 2400 / horiz.shape[1] if horiz.shape[1] > 2400 else 1
        pv = cv2.resize(horiz, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out, f"{name}_preview.jpg"), pv)

    log(f"Finished in {time.time()-t0:.0f} s. Results in: {out}")


if __name__ == "__main__":
    main()
