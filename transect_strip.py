#!/usr/bin/env python3
"""
transect_strip.py - turn a downward-facing GoPro transect video into one long
strip mosaic ("video ribbon"), using the transect line as the guide.

Works with two kinds of line:
  * orange line (e.g. SMB reel line) with black tape marks every metre
  * white measuring tape (e.g. a 30 m fibreglass survey tape)

Method (automates the manual "central band" collage):
  1. Read every frame (or every Nth frame) of the video.
  2. Optional corrections: lens distortion, uneven torch lighting, colour cast.
  3. Find the line in each frame and rotate/shift the frame so the line is
     vertical and centred (removes heading and sideways drift).
  4. Register each frame to the previous one (feature matching + RANSAC) to get
     the along-line movement and the change of scale (height changes).
  5. Paste only a narrow central band of each frame onto the strip, blending
     neighbouring bands smoothly.
  6. Scale the strip to a fixed number of pixels per metre:
       orange line: stretch each segment between black marks to 1 m;
       white tape:  even scale from the tape readings at start and end;
                    without them, the 1 cm graduations (sliding FFT) or
                    the apparent tape width, kept within gentle limits.
  7. Add a header with the dive information (site, depth, date...) and a
     metre scale on labelled copies of the outputs.

Usage:  python transect_strip.py VIDEO.mp4 [options]
        python transect_strip.py --help
        python transect_gui.py          (simple window)
"""
import argparse
import csv
import datetime as dt
import json
import os
import struct
import sys
import time

import cv2
import numpy as np

LINE_TYPES = ("auto", "orange", "white")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
DEFAULT_CONTRAST = {"orange": 12.0, "white": 18.0}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def make_undistort(w, h, k1):
    """Simple one-parameter radial correction (k1). 0 = off."""
    if abs(k1) < 1e-9:
        return None
    f = float(w)  # rough focal length for GoPro Linear (~ 90 deg HFOV)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    D = np.array([k1, 0, 0, 0], np.float64)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
    return m1, m2


def mp4_creation_time(path):
    """Recording time stored in the MP4 header (mvhd box), or None.
    GoPro cameras write their own clock time here."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            end = f.tell()
            f.seek(0)

            def boxes(stop):
                while f.tell() + 8 <= stop:
                    start = f.tell()
                    size, kind = struct.unpack(">I4s", f.read(8))
                    hdr = 8
                    if size == 1:
                        size = struct.unpack(">Q", f.read(8))[0]
                        hdr = 16
                    elif size == 0:
                        size = stop - start
                    if size < hdr:
                        return
                    yield kind, start, hdr, size
                    f.seek(start + size)

            for kind, start, hdr, size in boxes(end):
                if kind != b"moov":
                    continue
                for k2, s2, h2, z2 in boxes(start + size):
                    if k2 == b"mvhd":
                        f.seek(s2 + h2)
                        ver = f.read(4)[0]
                        secs = (struct.unpack(">Q", f.read(8))[0] if ver == 1
                                else struct.unpack(">I", f.read(4))[0])
                        if secs == 0:
                            return None
                        return dt.datetime(1904, 1, 1) + dt.timedelta(seconds=secs)
                return None
    except (OSError, struct.error, IndexError, OverflowError):
        return None
    return None


def video_local_time(path, utc_offset=None):
    """Recording time of the video in local time. Recent GoPros store UTC in
    the MP4 header; it is shifted by utc_offset hours, or by this computer's
    time zone when utc_offset is None."""
    ct = mp4_creation_time(path)
    if ct is None:
        return None
    ct = ct.replace(tzinfo=dt.timezone.utc)
    if utc_offset is None:
        return ct.astimezone().replace(tzinfo=None)
    return (ct + dt.timedelta(hours=utc_offset)).replace(tzinfo=None)


def line_score(img_small, kind):
    """Map where the line is bright. orange: local redness. white: local
    lightness of low-colour pixels."""
    lab = cv2.cvtColor(img_small, cv2.COLOR_BGR2Lab).astype(np.float32)
    if kind == "orange":
        a = lab[:, :, 1]
        return a - cv2.blur(a, (31, 31))
    L = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    w_ = L - 0.7 * np.maximum(0, chroma - cv2.blur(chroma, (61, 61)))
    # a tape is long, thin and straight: average along the frame's height
    # (the tape runs roughly top to bottom), then keep only what is
    # brighter than BOTH sides a few px away. Pale coral patches, which are
    # short or wide, score low.
    wv = cv2.blur(w_, (1, 15))
    best = None
    for d in (3, 6, 10):
        lft = np.roll(wv, d, axis=1)
        rgt = np.roll(wv, -d, axis=1)
        r = wv - np.maximum(lft, rgt)
        best = r if best is None else np.maximum(best, r)
    return cv2.blur(best, (3, 1))


def detect_line(img_small, kind, min_contrast, prior=None):
    """Find the line. Returns (x_at_centre_row, angle_rad, quality) in the
    coordinates of img_small, or None. angle = atan(dx/dy).
    prior: (x_at_centre_row, angle) from a recent frame; the search is then
    limited to a band around where the line should be."""
    h, w = img_small.shape[:2]
    a = line_score(img_small, kind)
    ys = np.arange(2, h - 2, 3)
    if prior is not None:
        px = prior[0] + np.tan(prior[1]) * (ys - h / 2)
        win = 0.12 * w
        cols = np.arange(w)[None, :]
        out = np.abs(cols - px[:, None]) > win
        a = a[ys].copy()
        a[out] = -1e9
        xs = a.argmax(1)
        vals = a[np.arange(len(ys)), xs]
    else:
        xs = a[ys].argmax(1)
        vals = a[ys, xs]
    keep = vals > min_contrast
    ys, xs = ys[keep], xs[keep]
    if len(ys) < 20:
        return None
    tol = max(3.0, 0.006 * w)
    rng = np.random.default_rng(0)
    best, best_n = None, 0
    for _ in range(150):
        i, j = rng.choice(len(ys), 2, replace=False)
        if ys[i] == ys[j]:
            continue
        m = (xs[j] - xs[i]) / (ys[j] - ys[i])
        b = xs[i] - m * ys[i]
        n = np.sum(np.abs(xs - (m * ys + b)) < tol)
        if n > best_n:
            best_n, best = n, (m, b)
    if best is None:
        return None
    m, b = best
    inl = np.abs(xs - (m * ys + b)) < tol
    if inl.sum() < 20:
        return None
    m, b = np.polyfit(ys[inl], xs[inl], 1)
    if abs(m) > 1.0:  # more than 45 degrees: not our line
        return None
    cover = (ys[inl].max() - ys[inl].min()) / h
    if cover < 0.5:
        return None
    return m * (h / 2) + b, np.arctan(m), inl.sum() / len(np.arange(2, h - 2, 3))


def straighten_on_line(strip, line_x, kind, ppm_guess, min_contrast, log,
                       centres=None):
    """Shift each row of the raw strip sideways so the line/tape is exactly
    straight. Neighbouring photos that are a few cm out of line then join
    on the tape without a step. Returns the corrected strip."""
    L, Wd = strip.shape[:2]
    search = int(max(20, 0.10 * ppm_guess))          # look +-10 cm
    pad = 40
    x0, x1 = max(0, line_x - search - pad), min(Wd, line_x + search + pad + 1)
    score = line_score(strip[:, x0:x1], kind)
    c = line_x - x0
    a, b = max(0, c - search), min(score.shape[1], c + search + 1)
    sub = score[:, a:b]
    xs = sub.argmax(1).astype(float)
    vals = sub[np.arange(L), xs.astype(int)]
    i = xs.astype(int)
    ok = (vals > min_contrast) & (i > 0) & (i < sub.shape[1] - 1)
    # sub-pixel peak
    r = np.where(ok)[0]
    y0, y1, y2 = sub[r, i[r] - 1], sub[r, i[r]], sub[r, i[r] + 1]
    xs[r] += 0.5 * (y0 - y2) / np.where(np.abs(y0 - 2 * y1 + y2) > 1e-6,
                                        y0 - 2 * y1 + y2, -1e-6)
    off = np.where(ok, xs + a - c, np.nan)
    if np.isfinite(off).mean() < 0.3:
        log(f"  line found on only {np.isfinite(off).mean()*100:.0f}% of the "
            f"strip rows: not straightened")
        return strip
    # drop isolated wrong picks (coral edges): far from the running median
    cm = ppm_guess / 100.0
    med = median_filter1d(interp_nans(off), int(3 * cm) | 1)
    off[np.abs(off - med) > max(3.0, 1.0 * cm)] = np.nan
    cover = np.isfinite(off).mean()
    if centres is not None and len(centres) > 1:
        # each photo is moved as a whole: one sideways shift per photo
        # (the median over the rows it supplies), so noise cannot bend it
        centres = np.sort(np.asarray(centres, float))
        cuts = np.concatenate([[0], (centres[1:] + centres[:-1]) / 2, [L]])
        # each photo is moved as a whole, but may be slightly turned: fit
        # offset + tilt of the tape over the rows it supplies (robust), so
        # noise cannot bend it and the tape ends meet at the joins
        fits = [None] * len(centres)
        for j in range(len(centres)):
            r0, r1 = int(max(0, cuts[j])), int(min(L, cuts[j + 1]))
            rr_ = np.arange(r0, r1)
            v = off[r0:r1]
            g = np.isfinite(v)
            if r1 - r0 < 5 or g.mean() < 0.3:
                continue
            x_, y_ = rr_[g] - centres[j], v[g]
            m_, b_ = 0.0, float(np.median(y_))
            for _ in range(3):            # trimmed least squares
                res = np.abs(y_ - (m_ * x_ + b_))
                keep = res <= max(2.0, np.percentile(res, 70))
                if keep.sum() < 5:
                    break
                m_, b_ = np.polyfit(x_[keep], y_[keep], 1)
            m_ = float(np.clip(m_, -0.05, 0.05))   # at most ~3 degrees
            fits[j] = (m_, b_)
        if all(f_ is None for f_ in fits):
            log("  line not clear enough in any photo: not straightened")
            return strip
        known = [j for j, f_ in enumerate(fits) if f_ is not None]
        off = np.empty(L)
        for j in range(len(centres)):
            r0, r1 = int(max(0, cuts[j])), int(min(L, cuts[j + 1]))
            if fits[j] is None:   # borrow the nearest photo's shift, no tilt
                jn = min(known, key=lambda q: abs(q - j))
                m_, b_ = 0.0, fits[jn][1]
            else:
                m_, b_ = fits[j]
            off[r0:r1] = m_ * (np.arange(r0, r1) - centres[j]) + b_
        off = smooth(off, max(3, int(1.0 * cm)) | 1)  # 1 cm ramp at joins
    else:
        off = interp_nans(off)
        off = median_filter1d(off, int(0.5 * cm) | 1)
        off = smooth(off, max(3, int(0.3 * cm)) | 1)
    off = np.clip(off, -search, search)
    log(f"  line straightened on {cover*100:.0f}% of rows (sideways "
        f"corrections up to {np.percentile(np.abs(off), 99)/cm:.1f} cm)")
    out = np.empty_like(strip)
    cols = np.arange(Wd, dtype=np.float32)
    for r0 in range(0, L, 8000):
        r1 = min(L, r0 + 8000)
        mapx = (cols[None, :] + off[r0:r1, None]).astype(np.float32)
        mapy = np.repeat(np.arange(r1 - r0, dtype=np.float32)[:, None], Wd, 1)
        out[r0:r1] = cv2.remap(strip[r0:r1], mapx, mapy, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out


def rect_matrix(xc, ang, w, h):
    """2x3 matrix that rotates the frame about (xc, h/2) so the line is
    vertical and moves the line to x = w/2."""
    cy = h / 2
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]])
    t = np.array([w / 2, cy]) - R @ np.array([xc, cy])
    return np.hstack([R, t[:, None]])


def to3(M):
    return np.vstack([M, [0, 0, 1]])


def register_sift(prev, cur, sift):
    """Similarity transform cur -> prev with SIFT + ratio test; tolerant of
    large shifts and lens distortion (photos 1 s apart)."""
    k1, d1 = sift.detectAndCompute(prev, None)
    k2, d2 = sift.detectAndCompute(cur, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d2, d1, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 10:
        return None, 0
    p2 = np.float32([k2[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(p2, p1, method=cv2.RANSAC,
                                         ransacReprojThreshold=4.0,
                                         maxIters=5000, confidence=0.995)
    if M is None:
        return None, 0
    return M, int(inl.sum())


def jpeg_time(path):
    """Photo time from the EXIF date (camera clock), or None."""
    import re
    try:
        with open(path, "rb") as f:
            head = f.read(131072)
    except OSError:
        return None
    m = re.search(rb"(20\d\d):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)", head)
    if not m:
        return None
    try:
        return dt.datetime(*[int(x) for x in m.groups()])
    except ValueError:
        return None


def register(prev, cur, orb, bf, mask=None):
    """Similarity transform mapping cur -> prev. Returns (M 2x3, n_inliers).
    mask: only use features there (e.g. the central zone the strip uses)."""
    k1, d1 = orb.detectAndCompute(prev, mask)
    k2, d2 = orb.detectAndCompute(cur, mask)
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


def median_filter1d(x, win):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    win = max(1, int(win) | 1)
    if win == 1 or len(x) < win:
        return x
    p = win // 2
    return np.median(swv(np.pad(x, p, mode="edge"), win), 1)


def steady_scale(ppm_rows, smooth_m=2.0, limit=0.25):
    """Make a per-row px-per-metre profile change only gently: the diver's
    height above the line changes slowly, so sudden scale changes are
    measurement noise. Outliers are removed with a running median, the
    profile is kept within +-limit of its median and smoothed over
    smooth_m metres."""
    v = interp_nans(np.asarray(ppm_rows, float))
    if not np.isfinite(v).any():
        return v
    med = float(np.median(v))
    n = len(v)
    dec = max(1, int(med / 100))            # work on ~1 cm steps (faster)
    idx = np.arange(0, n, dec)
    # smooth metres per row (not px per metre): keeps the total length
    w = 1.0 / v[idx]
    win = max(3, int(smooth_m * med / dec))
    w = median_filter1d(w, win // 2)
    if limit is not None and limit > 0:
        w = np.clip(w, 1 / (med * (1 + limit)), (1 + limit) / med)
    w = smooth(smooth(w, win), win)         # twice: no corners
    out = 1.0 / np.interp(np.arange(n), idx, w)
    # keep the total length measured before steadying
    return out * (np.sum(1.0 / out) / np.sum(1.0 / v))


def interp_nans(v):
    v = v.copy()
    bad = ~np.isfinite(v)
    if bad.all():
        return v
    idx = np.arange(len(v))
    v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
    return v


# ----------------------------------------------------------------------------
# lighting and colour
# ----------------------------------------------------------------------------
class Corrector:
    """Optional per-video corrections applied to every frame:
    flat field (uneven torch / vignetting) and fixed colour gains."""

    def __init__(self, field=None, gains=None):
        self.field = field    # float32 HxWx1, mean 1
        self.gains = gains    # float32 (3,) BGR

    def __call__(self, fr):
        if self.field is None and self.gains is None:
            return fr
        x = fr.astype(np.float32)
        if self.field is not None:
            x /= self.field
        if self.gains is not None:
            x *= self.gains
        return np.clip(x, 0, 255).astype(np.uint8)


def estimate_corrections(frames, flatfield, color, log):
    """frames: list of sample frames (BGR uint8)."""
    if not frames or not (flatfield or color):
        return Corrector()
    field = None
    if flatfield:
        acc = None
        for fr in frames:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g = cv2.resize(g, (g.shape[1] // 8, g.shape[0] // 8),
                           interpolation=cv2.INTER_AREA)
            acc = g if acc is None else acc + g
        acc /= len(frames)
        acc = cv2.GaussianBlur(acc, (0, 0), acc.shape[1] / 10)
        acc = np.maximum(acc / acc.mean(), 0.25)
        h, w = frames[0].shape[:2]
        field = cv2.resize(acc, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        log(f"  lighting correction: brightest/darkest area ratio "
            f"{acc.max() / acc.min():.1f}")
    gains = None
    if color:
        means = []
        for fr in frames:
            x = fr.astype(np.float32)
            if field is not None:
                x /= field
            means.append(x.reshape(-1, 3).mean(0))
        m = np.mean(means, 0)
        gains = (m.mean() / np.maximum(m, 1)).astype(np.float32)
        # limit the boost: a strong red gain turns white tape and sand pink
        gains = np.clip(gains, 0.6, 1.35)
        log(f"  colour correction gains B,G,R = "
            f"{', '.join(f'{g:.2f}' for g in gains)}")
    return Corrector(field, gains)


# ----------------------------------------------------------------------------
# scale: black marks (orange line)
# ----------------------------------------------------------------------------
def mark_score(strip, line_x, ppm_guess):
    """Score along the raw strip (rows) for a black mark ON the line.
    Only the line's own pixels count, so dark rocks or shadows beside the
    line are ignored: the line loses its orange colour and gets darker."""
    half = int(max(8, 0.012 * ppm_guess))
    x0 = max(0, line_x - half)
    col = strip[:, x0:line_x + half + 1]
    a = cv2.cvtColor(col, cv2.COLOR_BGR2Lab)[:, :, 1].astype(np.float32)
    v = cv2.cvtColor(col, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    amax = a.max(1)
    # where the line is, row by row (smoothed long enough to bridge a mark)
    xc = median_filter1d(a.argmax(1).astype(float), 5)  # follows seams
    xc = np.clip(np.round(xc).astype(int), 1, a.shape[1] - 2)
    rows = np.arange(len(xc))
    vline = (v[rows, xc - 1] + v[rows, xc] + v[rows, xc + 1]) / 3

    def hp(x):
        k = int(ppm_guess * 0.25) | 1
        y = x - cv2.blur(x[:, None], (1, k))[:, 0]
        return y / (np.median(np.abs(y)) * 1.4826 + 1e-6)

    score = -hp(amax) - 0.5 * hp(vline)
    k = max(5, int(0.02 * ppm_guess)) | 1
    score = cv2.GaussianBlur(score[:, None], (1, k), 0)[:, 0]
    edge = int(0.05 * ppm_guess) + k  # filters are unreliable at the ends
    score[:edge] = 0
    score[-edge:] = 0
    return score


def find_marks(strip, line_x, ppm_guess, max_cand=80):
    """Black tape marks on the line. strip is vertical (along-track = rows),
    line at column line_x. Picks the chain of candidate marks with the best
    total strength whose spacing stays consistent (it may change slowly with
    the camera height, and a mark may be missed).
    Returns a sorted list of (row, score, metre_index)."""
    score = mark_score(strip, line_x, ppm_guess)
    sep = int(0.25 * ppm_guess)
    order = np.argsort(-score)
    cand = []
    taken = np.zeros(len(score), bool)
    for y in order:
        if score[y] < 2.5 or len(cand) >= max_cand:
            break
        if taken[max(0, y - sep):y + sep + 1].any():
            continue
        taken[y] = True
        cand.append((int(y), float(score[y])))
    if len(cand) < 3:
        return [(y, sc, i) for i, (y, sc) in enumerate(sorted(cand))]
    cand.sort()
    ys = np.array([c[0] for c in cand], float)
    ss = np.array([c[1] for c in cand], float)
    # pass 1, strict: a reliable chain that tells the usual metre spacing
    chain = _mark_chain(ys, ss, ppm_guess, 3.0, 3.0, 12.5, None)
    if len(chain) >= 3:
        u = np.array([c[1] for c in chain], float)
        y_ = ys[[c[0] for c in chain]]
        sp_ = np.diff(y_) / np.diff(u)
        mid_ = (y_[1:] + y_[:-1]) / 2
        sp_ = median_filter1d(sp_, 3)

        def p_ref(y):  # usual spacing near row y (spacing drifts with height)
            return float(np.interp(y, mid_, sp_))
        # pass 2, lenient on spacing changes and missed marks, but held
        # near the local spacing so dense dark spots cannot form a chain
        # (only candidates of strength 3+, so a faint dark spot cannot stand
        # in for a missed mark)
        keep = np.where(ss >= 3.0)[0]
        ch2 = _mark_chain(ys[keep], ss[keep], ppm_guess, 2.5, 1.5, 6.0, p_ref)
        chain = [(int(keep[i]), un) for i, un in ch2]
    return [(int(ys[i]), float(ss[i]), int(un)) for i, un in chain]


def _mark_chain(ys, ss, ppm_guess, TAU, MISS, LAM, p_ref, LAM_REF=4.0):
    """Best chain of candidate marks (dynamic programming).
    TAU: strength a mark needs to be worth adding; MISS: cost of bridging a
    missed mark; LAM: cost of a change of spacing between neighbours (log
    ratio squared); p_ref/LAM_REF: optional pull towards a usual spacing.
    Returns [(candidate index, metre index)]."""
    N = len(ys)
    pmin, pmax = 0.3 * ppm_guess, 3.0 * ppm_guess

    def ref_cost(p, y):
        if not p_ref:
            return 0.0
        r = p / p_ref(y)
        if r < 0.5 or r > 2.0:
            return np.inf
        return LAM_REF * np.log(r) ** 2

    best, back = {}, {}
    ending = [[] for _ in range(N)]  # states whose last mark is i
    for j in range(N):
        for i in range(j):
            g = ys[j] - ys[i]
            for n in (1, 2, 3):
                p = g / n
                if p < pmin or p > pmax:
                    continue
                rc = ref_cost(p, (ys[i] + ys[j]) / 2)
                if not np.isfinite(rc):
                    continue
                bv = ss[i] + ss[j] - 2 * TAU - MISS * (n - 1) - rc
                bk = None
                for st in ending[i]:
                    h, _, n2 = st
                    p2 = (ys[i] - ys[h]) / n2
                    v1 = (best[st] + ss[j] - TAU - MISS * (n - 1) - rc
                          - LAM * np.log(p / p2) ** 2)
                    if v1 > bv:
                        bv, bk = v1, st
                best[(i, j, n)] = bv
                back[(i, j, n)] = bk
                ending[j].append((i, j, n))
    if not best:
        return []
    key = max(best, key=best.get)
    states = []
    while key is not None:
        states.append(key)
        key = back[key]
    states.reverse()
    idx = [states[0][0]] + [st[1] for st in states]
    units = np.cumsum([0] + [st[2] for st in states])
    return list(zip(idx, units.tolist()))


def metres_from_marks(marks, L, spacing):
    """Raw-strip row -> metres, piecewise linear through the marks.
    Returns (pos, met) control points or None."""
    if len(marks) < 3:
        return None
    ys_m = np.array([m[0] for m in marks], float)
    un = np.array([m[2] for m in marks], float)
    p0 = (ys_m[1] - ys_m[0]) / (un[1] - un[0])     # px per unit at the start
    p1 = (ys_m[-1] - ys_m[-2]) / (un[-1] - un[-2])  # and at the end
    pos = np.concatenate([[0.0], ys_m, [L - 1.0]])
    met = np.concatenate([[un[0] - ys_m[0] / p0], un,
                          [un[-1] + (L - 1 - ys_m[-1]) / p1]])
    return pos, met * spacing


# ----------------------------------------------------------------------------
# scale: tape width (white tape)
# ----------------------------------------------------------------------------
def tape_width_profile(strip, line_x, ppm_guess, tape_mm):
    """Apparent width (px) of the white tape along the raw strip.
    Returns array (rows,) with NaN where it could not be measured."""
    exp_w = ppm_guess * tape_mm / 1000.0
    half = int(max(12, 4 * exp_w))
    x0, x1 = max(0, line_x - half), min(strip.shape[1], line_x + half + 1)
    roi = strip[:, x0:x1]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    s = L - 0.7 * chroma
    # bridge the black graduations printed on the tape: max over a few rows
    k = max(3, int(exp_w * 0.8)) | 1
    s = cv2.dilate(s, np.ones((k, 1), np.uint8))
    s = cv2.blur(s, (1, 3))
    c = line_x - x0
    widths = np.full(strip.shape[0], np.nan)
    for r in range(strip.shape[0]):
        p = s[r]
        bg = np.median(np.concatenate([p[:max(3, c // 3)], p[-max(3, c // 3):]]))
        pk = p[max(0, c - 3):c + 4].max()
        if pk - bg < 12:
            continue
        thr = (pk + bg) / 2
        if p[c] < thr:
            jj = np.argmax(p[max(0, c - 3):c + 4])
            cc = max(0, c - 3) + jj
        else:
            cc = c
        lo = cc
        while lo > 0 and p[lo - 1] >= thr:
            lo -= 1
        hi = cc
        while hi < len(p) - 1 and p[hi + 1] >= thr:
            hi += 1
        if lo == 0 or hi == len(p) - 1:
            continue  # merged with a bright background
        # sub-pixel edges
        fl = lo - 1 + (thr - p[lo - 1]) / max(p[lo] - p[lo - 1], 1e-6)
        fh = hi + (p[hi] - thr) / max(p[hi] - p[hi + 1], 1e-6)
        widths[r] = fh - fl
    return widths


def tape_tick_ppm(strip, line_x, ppm_width):
    """Local px per metre from the 1 cm graduations printed on the tape.
    ppm_width: rough px-per-metre per row (from the tape width).
    Returns array (rows,) with NaN where the graduations are not clear."""
    L = strip.shape[0]
    med_ppm = float(np.nanmedian(ppm_width))
    tw = med_ppm * 0.013
    half = max(2, int(tw * 0.45))
    g = cv2.cvtColor(strip[:, max(0, line_x - half):line_x + half + 1],
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    sig = np.percentile(g, 20, axis=1)  # dark graduations, wherever across
    win = int(2 ** np.ceil(np.log2(max(64, 0.3 * med_ppm))))
    hop = win // 4
    out = np.full(L, np.nan)
    centres, vals = [], []
    hann = np.hanning(win)
    nfft = win * 8
    for a in range(0, L - win, hop):
        seg = sig[a:a + win]
        seg = seg - cv2.blur(seg[:, None], (1, max(3, int(med_ppm / 100 * 2.5)) | 1))[:, 0]
        spec = np.abs(np.fft.rfft(seg * hann, nfft))
        f = np.fft.rfftfreq(nfft)            # cycles per px
        exp_period = np.nanmedian(ppm_width[a:a + win]) / 100.0   # px per cm
        # search close to the period the tape width predicts: a wider search
        # locks onto 5 cm / 10 cm marks or digits on real tapes
        band = (f > 1 / (exp_period * 1.2)) & (f < 1 / (exp_period / 1.2))
        if band.sum() < 3:
            continue
        idx = np.where(band)[0]
        i = idx[np.argmax(spec[idx])]
        ref = np.median(spec[(f > 0.02) & (f < 0.5)]) + 1e-6
        if spec[i] / ref < 6 or i <= 0 or i >= len(spec) - 1:
            continue
        y0, y1, y2 = spec[i - 1], spec[i], spec[i + 1]
        di = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-9)
        period = 1.0 / (f[1] * (i + di))
        centres.append(a + win / 2)
        vals.append(period * 100.0)          # px per metre
    if len(vals) < 3:
        return out, 0.0
    centres, vals = np.array(centres), np.array(vals)
    # a 2 cm or 5 mm pattern taken for 1 cm gives ~0.5x or ~2x: drop
    # readings far from the typical one
    good = np.abs(np.log(vals / np.median(vals))) < np.log(1.35)
    if good.sum() >= 3:
        centres, vals = centres[good], vals[good]
    vals = median_filter1d(vals, 5)
    cover = len(vals) * hop / L
    rows = np.arange(L)
    inside = (rows >= centres[0]) & (rows <= centres[-1])
    out[inside] = np.interp(rows[inside], centres, vals)
    return out, min(1.0, cover)


def tape_ends(widths, ppm_guess):
    """Raw-strip rows where the tape starts and ends (e.g. at the spool and
    at the tape's end loop). An end must have tape on most rows before it
    and almost none over the next ~25 cm, so stray detections on white
    coral after the end do not extend it. Strip edges when not found."""
    ok = np.isfinite(widths).astype(float)
    L = len(ok)
    win = max(5, int(0.05 * ppm_guess))
    far = max(win * 2, int(0.25 * ppm_guess))
    cs = np.concatenate([[0.0], np.cumsum(ok)])
    r = np.arange(L)
    lo = np.clip(r - far, 0, L)
    hi = np.clip(r + far, 0, L)
    before = (cs[r] - cs[lo]) / np.maximum(1, r - lo)
    after = (cs[hi] - cs[r]) / np.maximum(1, hi - r)
    room = (r - lo >= far // 2) & (hi - r >= far // 2)   # >= ~12 cm each side
    # search only near the strip ends (the spool and the end loop are in
    # the first / last photos); a real end: solid tape on one side, clearly
    # less on the other (stray hits on white coral can stay near 50%)
    drop = np.where(room & (before > 0.8) & (after < 0.7 * before),
                    before - after, -1)
    rise = np.where(room & (after > 0.8) & (before < 0.7 * after),
                    after - before, -1)
    r0, r1 = 0, L - 1
    n_end = min(L // 3, int(1.5 * ppm_guess))
    n_start = min(L // 3, int(0.5 * ppm_guess))
    if n_end > 0 and drop[L - n_end:].max() > 0.25:
        r1 = int(L - n_end + np.argmax(drop[L - n_end:]))
    if n_start > 0 and rise[:n_start].max() > 0.25:
        r0 = int(np.argmax(rise[:n_start]))
    if r1 - r0 < 0.7 * L:      # implausible: keep the strip edges
        return 0, L - 1
    return r0, r1


def metres_from_readings(widths, L, ppm_guess, tape_start, tape_end, log):
    """Even scale set only by the two tape readings (the tape twists, so its
    apparent width is no reference; the diver's height changes slowly).
    The readings are placed where the tape starts and ends in the strip,
    e.g. at the spool and at the tape's end, when these are found."""
    ends = tape_ends(widths, ppm_guess)
    margin = max(5, 0.05 * ppm_guess)      # 5 cm
    r0, r1 = 0.0, L - 1.0
    where = "the strip ends"
    if ends is not None:
        a, b = ends
        # use a detected end only if the tape clearly stops inside the strip
        if a > margin:
            r0 = float(a)
        if b < L - 1 - margin:
            r1 = float(b)
        if r0 > 0 or r1 < L - 1:
            where = ("where the tape starts/ends in the strip "
                     f"(rows {r0:.0f} and {r1:.0f} of {L})")
    true_len = abs(tape_end - tape_start)
    ppm = (r1 - r0) / true_len                    # raw px per metre
    pos = np.arange(L, dtype=float)
    met = (pos - r0) / ppm                         # metres from tape_start
    log(f"  scale from the tape readings only ({tape_start:g} -> "
        f"{tape_end:g} m, placed at {where}): even scale, "
        f"{ppm:.0f} raw px per metre")
    info = {"scale_source": "tape readings",
            "reading_rows": [round(r0), round(r1)],
            "length_scaled_m": round(float(met[-1] - met[0]), 2)}
    sign = -1.0 if tape_end < tape_start else 1.0
    return pos, met, info, float(tape_start), sign


def metres_from_tape(widths, tape_mm, L, ppm_guess, tape_start, tape_end, log,
                     strip=None, line_x=None, smooth_m=2.0, limit=0.25):
    """Raw-strip row -> metres for a white tape. Uses the 1 cm graduations
    where they are readable, else the apparent tape width.
    Returns (pos, met, info, origin, sign) or None."""
    if tape_start is not None and tape_end is not None and tape_start != tape_end:
        return metres_from_readings(widths, L, ppm_guess, tape_start,
                                    tape_end, log)
    ok = np.isfinite(widths)
    if ok.mean() < 0.3:
        log(f"  tape width measured on only {ok.mean()*100:.0f}% of the strip")
        return None
    w = interp_nans(widths)
    win = int(max(31, 0.3 * ppm_guess))
    w = smooth(median_filter1d(w, win), win)
    ppm_local = w / (tape_mm / 1000.0)            # raw px per metre per row
    med = np.median(ppm_local)
    ppm_local = np.clip(ppm_local, 0.5 * med, 2.0 * med)
    met_w = np.concatenate([[0.0], np.cumsum(1.0 / ppm_local[:-1])])
    info = {"tape_width_coverage": round(float(ok.mean()), 2),
            "length_from_tape_width_m": round(float(met_w[-1]), 2)}
    log(f"  tape width measured on {ok.mean()*100:.0f}% of the strip; "
        f"length from tape width = {met_w[-1]:.2f} m")
    if strip is not None:
        tick, cover = tape_tick_ppm(strip, line_x, ppm_local)
        info["graduation_coverage"] = round(float(cover), 2)
        if cover >= 0.3:
            good = np.isfinite(tick)
            # where the reader disagrees with the tape width by more than
            # 20% it has likely locked onto something else (e.g. the inch
            # side of a flipped tape): use the tape width there
            # (the tape width is noisy: compare with its 1 m trend)
            ref = smooth(median_filter1d(ppm_local, int(med) | 1), int(med) | 1)
            # allow a small error in --tape-width (+-10%), no more: an inch
            # pattern reads 1.27x or 2.54x
            r0 = float(np.clip(np.median(tick[good] / ref[good]), 0.9, 1.1))
            agree = good.copy()
            agree[good] = np.abs(np.log(tick[good] / (r0 * ref[good]))) < np.log(1.15)
            n_off = int(good.sum() - agree.sum())
            ratio_all = float(np.median(tick[good] / ref[good]))
            if agree.sum() < 0.1 * len(agree) or abs(np.log(ratio_all)) > np.log(1.1):
                log(f"  1 cm graduations disagree with the tape width "
                    f"(x{ratio_all:.2f} on average: misread ticks, or wrong "
                    f"--tape-width): scale from the tape width only")
                info["graduation_coverage"] = 0.0
            else:
                good = agree
                ratio = np.median(tick[good] / ppm_local[good])
                # rejected stretches: short ones bridged from the good
                # readings either side, long ones from the tape width
                rows_ = np.arange(len(good))
                fused = ppm_local * ratio
                gi = np.where(good)[0]
                fused[gi] = tick[gi]
                gaps = np.diff(gi)
                for g0, gl in zip(gi[:-1][gaps > 1], gaps[gaps > 1]):
                    if gl < 0.5 * med:
                        a_, b_ = g0, g0 + gl
                        fused[a_:b_ + 1] = np.interp(rows_[a_:b_ + 1], [a_, b_],
                                                     [tick[a_], tick[b_]])
                ppm_local = smooth(fused, win)
                info["graduation_coverage"] = round(float(good.mean()), 2)
                log(f"  1 cm graduations used on {good.mean()*100:.0f}% of "
                    f"the strip (tape width was off by "
                    f"{(1/ratio-1)*100:+.0f}%)"
                    + (f"; {n_off*100/len(good):.0f}% of rows rejected "
                       f"(disagreed with the tape width: misread ticks)"
                       if n_off else ""))
        else:
            log("  1 cm graduations not readable: scale from tape width only "
                "(less precise)")
    raw_ppm = ppm_local
    ppm_local = steady_scale(ppm_local, smooth_m, limit)
    dev = np.abs(raw_ppm / ppm_local - 1)
    log(f"  scale kept steady: within +-{limit*100:.0f}% of the median, "
        f"changes spread over {smooth_m:g} m (largest local correction "
        f"{np.percentile(dev, 99)*100:.0f}%)")
    met = np.concatenate([[0.0], np.cumsum(1.0 / ppm_local[:-1])])
    info["length_scaled_m"] = round(float(met[-1]), 2)
    if strip is not None and info.get("graduation_coverage", 0) >= 0.3:
        log(f"  length from graduations = {met[-1]:.2f} m")
    if tape_start is not None and tape_end is not None:
        true_len = abs(tape_end - tape_start)
        if true_len > 0:
            f = true_len / met[-1]
            log(f"  tape readings give {true_len:.2f} m: correction x{f:.3f}")
            info["tape_reading_correction"] = round(float(f), 4)
            met = met * f
    origin = tape_start if tape_start is not None else 0.0
    sign = -1.0 if (tape_start is not None and tape_end is not None
                    and tape_end < tape_start) else 1.0
    pos = np.arange(L, dtype=float)
    return pos, met, info, origin, sign


# ----------------------------------------------------------------------------
# resample a raw strip to fixed px per metre
# ----------------------------------------------------------------------------
def save_jpg(path, img, log, quality=92):
    """JPEG cannot store images over 65535 px: reduce if needed."""
    big = max(img.shape[:2])
    if big > 65000:
        f = 65000 / big
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        log(f"  {os.path.basename(path)} reduced to {f*100:.0f}% (JPEG size "
            f"limit 65535 px)")
    if not cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        log(f"  WARNING: could not write {path}")
    return f if big > 65000 else 1.0


def resample_strip(strip, line_x, pos, met, ppm, smooth_m=2.0, limit=0.25):
    """Resample the vertical raw strip so 1 m = ppm px along and across the
    line. pos/met: monotone control points raw row -> metres.
    Returns (scaled_vertical, metre_at_row0)."""
    out_len = int((met[-1] - met[0]) * ppm)
    m_out = met[0] + np.arange(out_len) / ppm
    src_rows = np.interp(m_out, met, pos).astype(np.float32)
    local = np.gradient(src_rows) * ppm  # raw px per metre for each out row
    med = np.median(local)
    local = np.clip(local, 0.3 * med, 3 * med)
    # across the line, change the scale gradually (no width jumps at marks,
    # no bulges): same limits as along the line
    local = steady_scale(local, smooth_m * ppm / med, limit)
    half_w = int(max(line_x, strip.shape[1] - line_x) * ppm / local.min())
    out_w = 2 * half_w
    u = (np.arange(out_w, dtype=np.float32) - half_w) / ppm
    # remap in pieces: OpenCV cannot remap images longer than 32767 px
    scaled = np.zeros((out_len, out_w, 3), np.uint8)
    # pieces of at most 8000 output rows and 30000 source rows (close-up
    # footage can have several raw rows per output row)
    a = 0
    while a < out_len:
        b = min(out_len, a + 8000)
        while b - a > 1 and src_rows[b - 1] - src_rows[a] > 30000:
            b = a + max(1, (b - a) // 2)
        r0 = max(0, int(np.floor(src_rows[a:b].min())) - 2)
        r1 = min(strip.shape[0], int(np.ceil(src_rows[a:b].max())) + 3)
        mapx = (line_x + u[None, :] * local[a:b, None]).astype(np.float32)
        mapy = np.repeat((src_rows[a:b] - r0)[:, None], out_w, 1).astype(np.float32)
        scaled[a:b] = cv2.remap(strip[r0:r1], mapx, mapy, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = b
    del mapx, mapy
    cols = np.where(scaled.max(axis=(0, 2)) > 0)[0]
    scaled = scaled[:, cols[0]:cols[-1] + 1]
    return scaled, met[0]


# ----------------------------------------------------------------------------
# labels
# ----------------------------------------------------------------------------
def info_lines(meta, args, line_kind, scale_note):
    parts = []
    for key, label in (("site", "Site"), ("transect", "Transect"),
                       ("depth", "Depth"), ("date", "Date"), ("time", "Time"),
                       ("surveyor", "Surveyor")):
        v = (meta.get(key) or "").strip()
        if v:
            if key == "depth" and v.replace(".", "", 1).isdigit():
                v += " m"
            parts.append(f"{label}: {v}")
    line2 = [f"Line: {'orange line + 1 m marks' if line_kind == 'orange' else 'white tape'}",
             scale_note]
    if args.torch:
        line2.append("torch")
    notes = (meta.get("notes") or "").strip()
    out = [" | ".join(parts) if parts else "", " | ".join(p for p in line2 if p)]
    if notes:
        out.append(notes)
    return [x for x in out if x]


def add_header(img, lines, ppm=None, m0=0.0, sign=1.0, max_text_h=None):
    """Add a white header with text lines and, if ppm is given, a metre
    ruler aligned with the image below. img is horizontal (along = x)."""
    H, W = img.shape[:2]
    th = int(np.clip(H * 0.045, 22, 70)) if max_text_h is None else max_text_h
    fs = th / 30.0
    thick = max(1, int(round(th / 14)))
    ruler_h = int(th * 1.6) if ppm else 0
    hh = int(th * 1.5 * len(lines) + th * 0.6) + ruler_h
    head = np.full((hh, W, 3), 255, np.uint8)
    y = int(th * 1.3)
    for t in lines:
        cv2.putText(head, t, (int(th * 0.5), y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (30, 43, 47), thick, cv2.LINE_AA)
        y += int(th * 1.5)
    if ppm:
        base = hh - 4
        cv2.line(head, (0, base), (W - 1, base), (30, 43, 47), thick)
        # every metre a long tick + number; every 10 cm a short tick
        mstart = np.ceil(m0 * 10) / 10 if sign > 0 else np.floor(m0 * 10) / 10
        n = int(W / ppm * 10) + 2
        for i in range(n):
            mv = mstart + sign * i / 10
            x = int(round((mv - m0) * sign * ppm))
            if x < 0 or x >= W:
                continue
            whole = abs(mv - round(mv)) < 1e-6
            L = int(ruler_h * (0.75 if whole else 0.3))
            cv2.line(head, (x, base), (x, base - L), (30, 43, 47), thick)
            if whole:
                cv2.putText(head, f"{int(round(mv))} m", (x + 6, base - L + th),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (11, 122, 117),
                            thick, cv2.LINE_AA)
    return np.vstack([head, img])


# ----------------------------------------------------------------------------
# main processing
# ----------------------------------------------------------------------------
def tape_reading(text):
    """A tape reading in metres. Plain numbers are metres; add ft (or ')
    for a number read on the feet side of the tape, e.g. 49.2ft, and in
    for inches, e.g. 590in."""
    t = str(text).strip().lower().replace(" ", "").replace(",", ".")
    for suf, f in (("ft", 0.3048), ("'", 0.3048), ("in", 0.0254),
                   ('"', 0.0254), ("cm", 0.01), ("m", 1.0)):
        if t.endswith(suf):
            return float(t[:-len(suf)]) * f
    return float(t)


def build_parser():
    ap = argparse.ArgumentParser(
        description="Build a strip mosaic from a downward GoPro transect video.")
    ap.add_argument("video", help="input video (e.g. GX010252.MP4), or a "
                    "folder of photos taken along the line (sorted by name)")
    ap.add_argument("-o", "--out", default=None,
                    help="output folder (default: next to the video)")
    g = ap.add_argument_group("line and scale")
    g.add_argument("--line", choices=LINE_TYPES, default="auto",
                   help="orange = line with black 1 m marks; white = measuring "
                        "tape; auto = detect (default)")
    g.add_argument("--mark-spacing", type=float, default=1.0,
                   help="distance between black marks on the orange line, m "
                        "(default 1)")
    g.add_argument("--tape-width", type=float, default=13.0,
                   help="width of the white tape in mm (default 13). Measure "
                        "yours: the scale depends on it")
    g.add_argument("--tape-start", type=tape_reading, default=None,
                   help="tape reading at the start of the strip, in m; add ft for a "
                        "number read on the feet side (e.g. 49.2ft)")
    g.add_argument("--tape-end", type=tape_reading, default=None,
                   help="tape reading (m) at the end of the strip, optional; "
                        "with --tape-start it fixes the total length")
    g.add_argument("--line-contrast", type=float, default=None,
                   help="line detection sensitivity (lower = more sensitive; "
                        "default 12 orange, 18 white)")
    g.add_argument("--no-line", action="store_true",
                   help="do not use a line to straighten the strip")
    g.add_argument("--no-scale", "--no-marks", dest="no_scale",
                   action="store_true", help="skip the metre scaling")
    g.add_argument("--scale-smooth", type=float, default=2.0,
                   help="scale changes along the tape are spread over this "
                        "many metres (default 2): no sudden stretching")
    g.add_argument("--scale-limit", type=float, default=0.25,
                   help="the local scale may differ from the median by at "
                        "most this fraction (default 0.25 = 25%%)")
    g.add_argument("--ppm", type=int, default=1000,
                   help="pixels per metre of the scaled strip "
                        "(default 1000 = 1 mm per pixel)")
    g = ap.add_argument_group("frames")
    g.add_argument("--start", type=float, default=0,
                   help="start time in seconds (default 0)")
    g.add_argument("--end", type=float, default=None,
                   help="end time in seconds (default: end of video)")
    g.add_argument("--step", type=int, default=2,
                   help="use every Nth frame (default 2; 1 = every frame)")
    g.add_argument("--band", type=float, default=0.12,
                   help="height of the central band used from each frame, "
                        "as a fraction of frame height (default 0.12)")
    g.add_argument("--width", type=float, default=1.0,
                   help="fraction of frame width kept across the line "
                        "(default 1.0 = full width)")
    g.add_argument("--crop", type=float, default=None,
                   help="keep only this central fraction of each frame, along "
                        "and across the line (the least distorted part). "
                        "Default 0.6 for photos, 1.0 for video. Grows only "
                        "where photos are too far apart to join")
    g.add_argument("--straighten", dest="straighten", action="store_true",
                   default=None,
                   help="move each photo sideways so the line is straight "
                        "(experimental; on real photos it made steps worse, "
                        "default off)")
    g.add_argument("--no-straighten", dest="straighten", action="store_false")
    g.add_argument("--match-zone", type=float, default=0.4,
                   help="height of the central zone used to measure the "
                        "motion, as a fraction of the frame (default 0.4; "
                        "1 = whole frame)")
    g.add_argument("--blend", choices=("feather", "sharp"), default="sharp",
                   help="sharp = each row mostly from the nearest frame, "
                        "fewer ghost copies over tall corals (default); "
                        "feather = smooth blend of overlapping bands")
    g.add_argument("--max-width", type=int, default=1920,
                   help="reduce wider frames (e.g. 4K) to this width before "
                        "processing; much faster (default 1920, 0 = full size)")
    g.add_argument("--k1", type=float, default=0.0,
                   help="radial lens correction, e.g. -0.05 (default 0 = off)")
    g = ap.add_argument_group("lighting")
    g.add_argument("--torch", action="store_true",
                   help="even out uneven torch lighting / dark corners")
    g.add_argument("--color", action="store_true",
                   help="remove the blue/green colour cast (simple grey-world)")
    g = ap.add_argument_group("dive information (printed on the images)")
    for k, h in (("site", "dive site"), ("transect", "transect name or number"),
                 ("depth", "depth in metres"), ("date", "date, e.g. 2026-12-13 "
                 "(default: from the video file)"),
                 ("time", "time, e.g. 09:40 (default: from the video file)"),
                 ("surveyor", "surveyor name(s)"), ("notes", "free text")):
        g.add_argument(f"--{k}", default="", help=h)
    g.add_argument("--utc-offset", type=float, default=None,
                   help="hours to add to the video's UTC recording time "
                        "(e.g. 8 for Bali). Default: this computer's time zone")
    g.add_argument("--no-labels", action="store_true",
                   help="do not write labelled copies")
    return ap


def run(args, log=print, progress=None):
    """Run the whole pipeline. args: namespace from build_parser().
    log: function(str). progress: optional function(fraction 0..1).
    Returns dict with output paths and info."""
    def P(x):
        if progress:
            progress(min(1.0, max(0.0, x)))

    images = None
    if os.path.isdir(args.video):
        # a folder of photos (e.g. GoPro burst / time-lapse): sorted by name
        images = sorted(os.path.join(args.video, f) for f in os.listdir(args.video)
                        if f.lower().endswith(IMAGE_EXT))
        if len(images) < 3:
            raise RuntimeError(f"Fewer than 3 photos found in {args.video}")
    elif not os.path.isfile(args.video):
        raise RuntimeError(f"Video not found: {args.video}")
    name = os.path.splitext(os.path.basename(os.path.normpath(args.video)))[0]
    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(os.path.normpath(args.video))),
        name + "_mosaic")
    os.makedirs(out, exist_ok=True)

    if images:
        im0 = cv2.imread(images[0])
        if im0 is None:
            raise RuntimeError(f"Could not read {images[0]}")
        H, W = im0.shape[:2]
        fps, nfr = 1.0, len(images)
        if args.step != 1:
            log("  photos: using every photo (step 1)")
            args.step = 1
        f0 = min(nfr, int(args.start))
        f1 = nfr if args.end is None else min(nfr, int(args.end))
        log(f"Photos {W}x{H}, {nfr} files; using photos {f0 + 1}-{f1} "
            f"(start/end count photos, not seconds)")
    else:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError("Could not open the video (codec not supported?). "
                               "See the README for converting GoPro HEVC to "
                               "H.264.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        f0 = int(args.start * fps)
        f1 = nfr if args.end is None else min(nfr, int(args.end * fps))
        log(f"Video {W}x{H} @ {fps:.2f} fps, {nfr} frames; using {f0}-{f1} "
            f"every {args.step}")
    fscale = 1.0
    if args.max_width and W > args.max_width:
        fscale = args.max_width / W
        W, H = int(round(W * fscale)), int(round(H * fscale))
        log(f"  frames reduced to {W}x{H} for processing (--max-width)")
    Wp, Hp = W, H  # processing size before any 90 degree turn

    # dive info: fill date/time from the video file when empty
    meta = {k: getattr(args, k, "") or "" for k in
            ("site", "transect", "depth", "date", "time", "surveyor", "notes")}
    ct = (jpeg_time(images[f0]) if images
          else video_local_time(args.video, args.utc_offset))
    if ct is not None:
        if not images:
            ct = ct + dt.timedelta(seconds=args.start)
        if not meta["date"]:
            meta["date"] = ct.strftime("%Y-%m-%d")
        if not meta["time"]:
            meta["time"] = ct.strftime("%H:%M")

    und = make_undistort(W, H, args.k1)
    corr = Corrector()
    rot = [False]  # rotate frames 90 deg (line across the frame)

    def prep(fr):
        if fr.shape[1] != Wp or fr.shape[0] != Hp:
            fr = cv2.resize(fr, (Wp, Hp), interpolation=cv2.INTER_AREA)
        if und is not None:
            fr = cv2.remap(fr, und[0], und[1], cv2.INTER_LINEAR)
        return fr

    def raw_frames(step=args.step, a=f0, b=f1):
        if images:
            for idx in range(a, b, step):
                fr = cv2.imread(images[idx])
                if fr is None:
                    log(f"  could not read {images[idx]}, skipped")
                    continue
                yield idx, prep(fr)
            return
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        idx = a
        while idx < b:
            if (idx - a) % step != 0:
                # skipped frame: grab only (no colour conversion, faster)
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, fr = cap.read()
            if not ok:
                break
            yield idx, prep(fr)
            idx += 1
        cap.release()

    def read_frames():
        for idx, fr in raw_frames():
            fr = corr(fr)
            if rot[0]:
                fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
            yield idx, fr

    t0 = time.time()
    # ---------------- pass 0: sample frames ----------------
    nsamp = 24
    sstep = max(1, (f1 - f0) // nsamp)
    log("Reading sample frames ...")
    samples = []
    for j in range(nsamp):
        a_ = f0 + j * sstep
        if a_ >= f1:
            break
        for _, fr in raw_frames(step=1, a=a_, b=a_ + 1):
            samples.append(fr)
    if len(samples) < 3:
        raise RuntimeError("Could not read frames from the video. If it is a "
                           "GoPro HEVC (H.265) file, see the README for "
                           "converting it to H.264.")
    corr = estimate_corrections(samples, args.torch, args.color, log)
    samples = [corr(s) for s in samples]

    # choose line type and frame orientation on the samples
    SM = 0.5
    line_kind = args.line
    if not args.no_line:
        kinds = ["orange", "white"] if line_kind == "auto" else [line_kind]
        best = (-1, None, False)
        for kd in kinds:
            thr = args.line_contrast or DEFAULT_CONTRAST[kd]
            for r in (False, True):
                n = 0
                for s in samples:
                    im = cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE) if r else s
                    im = cv2.resize(im, None, fx=SM, fy=SM,
                                    interpolation=cv2.INTER_AREA)
                    res = detect_line(im, kd, thr)
                    if res is not None:
                        n += res[2]
                if n > best[0] + 1e-9:
                    best = (n, kd, r)
        score, line_kind, rot[0] = best
        log(f"  line type: {line_kind}"
            f"{' (auto-detected)' if args.line == 'auto' else ''}; "
            f"line seen in sample frames: {score / len(samples) * 100:.0f}%"
            f"{'; frames turned 90 deg' if rot[0] else ''}")
    else:
        line_kind = "orange" if line_kind == "auto" else line_kind
    thr_line = args.line_contrast or DEFAULT_CONTRAST[line_kind]
    if rot[0]:
        W, H = H, W
    ws, hs = int(W * SM), int(H * SM)
    nuse = max(1, (f1 - f0 + args.step - 1) // args.step)
    P(0.02)

    # ---------------- pass 1: line detection ----------------
    log("Pass 1/3: finding the line in each frame ...")
    ids, xcs, angs = [], [], []
    last, since = None, 99   # follow the line from frame to frame
    tape_px = []
    for idx, fr in read_frames():
        small = cv2.resize(fr, (ws, hs), interpolation=cv2.INTER_AREA)
        r = None
        if not args.no_line:
            if ((line_kind == "white" or images) and last is not None
                    and since <= 15):
                r = detect_line(small, line_kind, thr_line, prior=last)
            else:
                r = detect_line(small, line_kind, thr_line)
            if r is not None:
                last, since = (r[0], r[1]), 0
                if args.color and line_kind == "white" and len(ids) % 3 == 0:
                    # sample the tape itself for white balance
                    yy = np.arange(4, hs - 4, 4)
                    xx = np.round(r[0] + np.tan(r[1]) * (yy - hs / 2)).astype(int)
                    okp = (xx >= 0) & (xx < ws)
                    px = small[yy[okp], xx[okp]].astype(np.float32)
                    if len(px) > 10:
                        lum = px.sum(1)
                        tape_px.append(px[lum >= np.median(lum)])
            else:
                since += 1
        ids.append(idx)
        if r is None:
            xcs.append(np.nan)
            angs.append(np.nan)
        else:
            xcs.append(r[0] / SM)
            angs.append(r[1])
        if len(ids) % 50 == 0:
            P(0.02 + 0.25 * len(ids) / nuse)
        if len(ids) % max(1, nuse // 10) == 0:
            log(f"  {len(ids)}/{nuse} frames ({time.time() - t0:.0f} s)")
    if len(ids) < 3:
        raise RuntimeError("Too few frames read from the video.")
    ids = np.array(ids)
    xcs = np.array(xcs, float)
    angs = np.array(angs, float)
    found = np.isfinite(xcs).mean() if len(xcs) else 0
    log(f"  line found in {found*100:.0f}% of {len(ids)} frames")
    if tape_px:
        # the tape is white: make it neutral (on top of the grey-world gains)
        tm = np.concatenate(tape_px).mean(0)
        extra = np.clip(tm.mean() / np.maximum(tm, 1), 0.7, 1.4)
        base_g = corr.gains if corr.gains is not None else np.ones(3, np.float32)
        corr.gains = np.clip(base_g * extra, 0.5, 2.5).astype(np.float32)
        log(f"  white balance on the tape: gains B,G,R = "
            f"{', '.join(f'{g:.2f}' for g in corr.gains)}")
    use_line = not args.no_line and found >= 0.2
    if not use_line:
        if not args.no_line:
            log("  line rarely found: straightening and scaling disabled "
                "(try --line-contrast lower, or check the line type)")
        xcs[:] = W / 2
        angs[:] = 0
    else:
        xcs = interp_nans(xcs)
        angs = interp_nans(angs)
        win = max(3, int(round(0.5 * fps / args.step)) | 1)
        xcs = smooth(median_filter1d(xcs, win), win)
        angs = smooth(median_filter1d(angs, win), win)

    # ---------------- pass 2: registration ----------------
    log("Pass 2/3: registering consecutive frames ...")
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    sift = cv2.SIFT_create(nfeatures=4000) if images else None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    n_ids = len(ids)
    # match features in the central zone the strip is built from: with
    # tall corals (parallax) the motion there differs from the frame edges
    zmask = np.zeros((hs, ws), np.uint8)
    zh = int(hs * args.match_zone / 2)
    zw = int(ws * min(1.0, args.width + 0.2) / 2)
    zmask[hs // 2 - zh:hs // 2 + zh, ws // 2 - zw:ws // 2 + zw] = 255
    Dx = np.zeros(n_ids)    # per-frame motion (full-res px) and log scale
    Dy = np.zeros(n_ids)
    LS = np.zeros(n_ids)
    fb = np.zeros(n_ids, bool)
    S = np.ones(n_ids)      # cumulative scale (canvas px per rectified px)
    Y = np.zeros(n_ids)     # canvas row of frame centre
    X = np.zeros(n_ids)     # canvas sideways offset of frame centre
    prev = None
    k = 0
    bad = 0
    for idx, fr in read_frames():
        if k >= n_ids:
            break
        Rs = rect_matrix(xcs[k], angs[k], W, H)
        Rs[:, 2] *= SM
        small = cv2.resize(fr, (ws, hs), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        g = cv2.warpAffine(g, Rs, (ws, hs), borderMode=cv2.BORDER_REFLECT)
        g = clahe.apply(g)
        if prev is not None:
            ok = False
            if images:
                # photos: big steps and lens distortion -> SIFT, whole frame
                M, n = register_sift(prev, g, sift)
                ok = M is not None and n >= 15
                if ok:
                    s = np.hypot(M[0, 0], M[1, 0])
                    ok = 0.8 < s < 1.25
            for msk in (() if (images and ok) else
                        (zmask, None) if args.match_zone < 1 else (None,)):
                M, n = register(prev, g, orb, bf, msk)
                ok = M is not None and n >= 25
                if ok:
                    s = np.hypot(M[0, 0], M[1, 0])
                    ok = 0.9 < s < 1.1
                if ok:
                    break
            if not ok:
                (dx, dy), _ = cv2.phaseCorrelate(np.float32(g), np.float32(prev))
                M = np.array([[1, 0, dx], [0, 1, dy]], float)
                s = 1.0
                bad += 1
                fb[k] = True
            cxy = M @ np.array([ws / 2, hs / 2, 1])
            d = (cxy - np.array([ws / 2, hs / 2])) / SM
            Dx[k], Dy[k], LS[k] = d[0], d[1], np.log(s)
        prev = g
        k += 1
        if k % 50 == 0:
            P(0.27 + 0.35 * k / n_ids)
        if k % max(1, n_ids // 10) == 0:
            log(f"  {k}/{n_ids} frames ({time.time() - t0:.0f} s)")
    log(f"  done ({bad} frames used fallback matching)")
    # repair jumps: the motion between frames changes smoothly, so a step
    # that is far from its neighbours (or a fallback) is replaced
    win = 9
    fixed = 0
    for arr, floor in ((Dy, 2.0), (Dx, 2.0), (LS, 0.01)):
        med = median_filter1d(arr, win)
        dev = np.abs(arr - med)
        mad = median_filter1d(dev, 31) * 1.4826 + 1e-9
        floor_ = np.maximum(floor, 0.25 * np.abs(med)) if arr is not LS else floor
        if images:  # photos: big, uneven steps are normal; fix fallbacks only
            badm = fb.copy()
        else:
            badm = ((dev > np.maximum(4 * mad, floor_)) | fb)
        badm[0] = False
        arr[badm] = med[badm]
        fixed += int(badm.sum())
    if fixed:
        log(f"  {fixed} jumpy motion values smoothed")
    if images:
        # photo-to-photo scale estimates are noisy and add up (the strip
        # shrank); keep the scale constant, the metre scaling fixes it
        LS[:] = 0
    for k in range(1, n_ids):
        S[k] = S[k - 1] * np.exp(LS[k])
        Y[k] = Y[k - 1] + S[k - 1] * Dy[k]
        X[k] = X[k - 1] + S[k - 1] * Dx[k]

    if use_line:
        X[:] = 0
    else:
        X = smooth(X, 9)
    flip = Y[-1] < Y[0]
    if flip:
        Y = -Y
    order_ok = np.ones(n_ids, bool)
    ymax = -1e18
    for i in range(n_ids):
        if Y[i] <= ymax:
            order_ok[i] = False
        else:
            ymax = Y[i]
    use = np.where(order_ok)[0]
    log(f"  {len(use)} frames move forward along the line")
    if len(use) < 3:
        raise RuntimeError("The camera hardly moves along the line in this clip.")

    # ---------------- pass 3: render ----------------
    log("Pass 3/3: building the strip ...")
    band_h = args.band * H
    crop = (args.crop if args.crop is not None
            else 0.6 if images and line_kind == "white" else 1.0)
    crop = float(np.clip(crop, 0.1, 1.0))
    # --width (across) wins over --crop when given; else crop both ways
    keepw = (args.width if args.width < 1.0 else crop) * W
    if crop < 1:
        log(f"  using the central {crop*100:.0f}% of each frame (less lens "
            f"distortion at the joins)")
    grown = 0
    # the cumulative scale can drift on long clips: keep it within reason
    Smed = np.median(S[use])
    Sc = np.clip(S, 0.6 * Smed, 1.6 * Smed)
    if np.any(Sc[use] != S[use]):
        log(f"  scale drift limited on {(Sc[use] != S[use]).sum()} frames")
    S = Sc
    Smax = S[use].max()
    cw = int(np.ceil(keepw * Smax)) + 4
    y_lo = Y[use].min() - H * Smax / 2 - 2
    y_hi = Y[use].max() + H * Smax / 2 + 2
    ch = int(np.ceil(y_hi - y_lo)) + 4
    log(f"  raw strip size {cw} x {ch} px")
    if cw * ch > 1.0e9:
        raise RuntimeError(
            f"Strip would be too large ({cw} x {ch} px, over 1 billion "
            f"pixels, about {cw * ch * 3 / 1e9:.0f} GB of memory). Use "
            f"--max-width 1920 (default) or smaller, a shorter start/end, or "
            f"a smaller width.")
    # finished rows go straight to the 8-bit strip; only a rolling window
    # of rows is kept in floating point (much less memory)
    strip = np.zeros((ch, cw, 3), np.uint8)
    filled = np.zeros(ch, bool)
    colmask = np.zeros(cw, bool)
    B = int(H * Smax + band_h * Smax) + 8
    acc = np.zeros((B, cw, 3), np.float32)
    wsum = np.zeros((B, cw), np.float32)
    base = [0]

    def flush(upto):
        """Write rows [base, upto) to the strip and slide the window."""
        n = min(max(0, upto - base[0]), B, ch - base[0])
        if n <= 0:
            return
        w = wsum[:n]
        m = w > 0
        out_ = np.zeros((n, cw, 3), np.uint8)
        out_[m] = np.clip(acc[:n][m] / w[m][:, None], 0, 255).astype(np.uint8)
        strip[base[0]:base[0] + n] = out_
        filled[base[0]:base[0] + n] = m.any(1)
        colmask[m.any(0)] = True
        acc[:B - n] = acc[n:]
        acc[B - n:] = 0
        wsum[:B - n] = wsum[n:]
        wsum[B - n:] = 0
        base[0] += n
    useset = set(use.tolist())
    sgn = -1.0 if flip else 1.0
    adv = np.median(np.diff(Y[use])) if len(use) > 1 else 10.0
    sharp_sigma = max(1.5, 0.6 * adv)
    k = 0
    for idx, fr in read_frames():
        if k >= n_ids:
            break
        if k not in useset:
            k += 1
            continue
        Rm = to3(rect_matrix(xcs[k], angs[k], W, H))
        s = S[k]
        A = np.array([[sgn * s, 0, cw / 2 + sgn * X[k] - sgn * s * W / 2],
                      [0, sgn * s, (Y[k] - y_lo) - sgn * s * H / 2],
                      [0, 0, 1]])
        T = A @ Rm
        # the band must at least bridge the gap to the neighbouring frames
        # (photos taken 1 s apart can be far apart)
        i_ = np.searchsorted(use, k)
        nb = [Y[use[j]] - Y[use[j - 1]] for j in (i_, i_ + 1)
              if 0 < j < len(use)]
        gap = max(nb, default=0)
        half = max(band_h * s / 2, 0.75 * gap)
        if crop < 1:
            # central part only, unless the next photo is too far away to
            # meet it: then just enough to close the gap
            need = 0.55 * gap
            if need > crop * H * s / 2:
                grown += 1
            half = min(half, max(crop * H * s / 2, need))
        half = min(H * s / 2, half)
        first, last = k == use[0], k == use[-1]
        lo = H * s / 2 * crop if first else half
        hi = H * s / 2 * crop if last else half
        r0 = max(0, int(np.floor(Y[k] - y_lo - lo)))
        r1 = min(ch, int(np.ceil(Y[k] - y_lo + hi)) + 1)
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
        if args.blend == "sharp":
            # each row comes mostly from the nearest frame: no ghost copies
            # when the alignment is not perfect, but seams can show
            # sigma follows the local spacing between frames, and a tiny
            # floor keeps rows between two distant frames from staying empty
            i_ = np.searchsorted(use, k)
            gaps_ = [Y[use[j]] - Y[use[j - 1]] for j in (i_, i_ + 1)
                     if 0 < j < len(use)]
            sig = max(1.5, 0.6 * max(gaps_)) if gaps_ else sharp_sigma
            wr = np.maximum(np.exp(-0.5 * (rows / sig) ** 2), 1e-30)
            wr[np.abs(rows) > half] = 0
        else:
            wr = np.clip(1.0 - np.abs(rows) / max(half, 1), 0, 1)
        if first:
            wr[rows < 0] = np.maximum(wr[rows < 0], 1e-2)
        if last:
            wr[rows > 0] = np.maximum(wr[rows > 0], 1e-2)
        cols = np.arange(cw) - cw / 2
        wc = (np.abs(cols) <= keepw * s / 2).astype(np.float32)
        wgt = wr.astype(np.float32)[:, None] * wc[None, :] * valid
        while r1 - base[0] > B:
            before = base[0]
            flush(min(r0, r1 - B))
            if base[0] == before:
                break
        r1 = min(r1, base[0] + B)
        patch, wgt = patch[:r1 - r0], wgt[:r1 - r0]
        a0 = r0 - base[0]
        if a0 < 0:  # should not happen (frames move forward); clip
            patch, wgt, r0, a0 = patch[-a0:], wgt[-a0:], base[0], 0
        acc[a0:a0 + (r1 - r0)] += patch.astype(np.float32) * wgt[..., None]
        wsum[a0:a0 + (r1 - r0)] += wgt
        k += 1
        if k % 50 == 0:
            P(0.62 + 0.3 * k / n_ids)
        if k % max(1, n_ids // 10) == 0:
            log(f"  {k}/{n_ids} frames ({time.time() - t0:.0f} s)")

    while base[0] < ch:
        flush(base[0] + B)
    if grown:
        log(f"  {grown} frames were too far apart for the central "
            f"{crop*100:.0f}%: more of the frame used there (shoot more often "
            f"or swim slower)")
    rr = np.where(filled)[0]
    cc = np.where(colmask)[0]
    strip = strip[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
    line_x = int(cw / 2 - cc[0])
    straighten = bool(args.straighten)   # off unless asked
    if use_line and straighten:
        strip = straighten_on_line(strip, line_x, line_kind,
                                   W * np.median(S[use]) / 1.6, thr_line, log,
                                   Y[use] - y_lo - rr[0])

    results = {"line_type": line_kind, "outputs": {}}
    horiz = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
    p_raw = os.path.join(out, f"{name}_strip.jpg")
    save_jpg(p_raw, horiz, log)
    results["outputs"]["raw"] = p_raw
    log(f"Saved {p_raw}")
    P(0.93)

    # ---------------- scale ----------------
    ctrl = None          # (pos, met) raw row -> metres
    m_origin, m_sign = 0.0, 1.0
    scale_note = "not scaled"
    ppm_guess = W * np.median(S[use]) / 1.6  # frame ~1.6 m wide (guess)
    if use_line and not args.no_scale and line_kind == "orange":
        marks = find_marks(strip, line_x, ppm_guess)
        if len(marks) >= 3:
            sp = np.median(np.diff([m_[0] for m_ in marks]) /
                           np.diff([m_[2] for m_ in marks]))
            if not 0.67 < sp / ppm_guess < 1.5:  # first guess was far off
                marks = find_marks(strip, line_x, sp)
        ys_m = np.array([m_[0] for m_ in marks], float)
        nmiss = (marks[-1][2] - marks[0][2] + 1 - len(marks)) if marks else 0
        log(f"  found {len(ys_m)} black marks on the line"
            f"{f' ({nmiss} missed mark(s) bridged)' if nmiss else ''}")
        with open(os.path.join(out, f"{name}_marks.csv"), "w", newline="") as fh:
            w_ = csv.writer(fh)
            w_.writerow(["mark", "metre", "position_px_raw_strip", "gap_px",
                         "strength"])
            for i, (y_, s_, u_) in enumerate(marks):
                gap = "" if i == 0 else y_ - marks[i - 1][0]
                w_.writerow([i, u_ * args.mark_spacing, y_, gap, round(s_, 1)])
        if len(ys_m) >= 3:
            gaps = np.diff(ys_m) / np.diff([m_[2] for m_ in marks])
            med = np.median(gaps)
            log(f"  mark spacing px: {gaps.astype(int).tolist()}")
            if not np.all((gaps > 0.5 * med) & (gaps < 2.0 * med)):
                log("  WARNING: uneven mark spacing (a mark may be missed or a "
                    "false one found); check the marks CSV and preview.")
            ctrl = metres_from_marks(marks, strip.shape[0], args.mark_spacing)
            for side, extra in (("start", ys_m[0] / gaps[0]),
                                ("end", (strip.shape[0] - ys_m[-1]) / gaps[-1])):
                if extra > 1.3:
                    log(f"  WARNING: no mark found in the {extra:.1f} m at the "
                        f"{side}: the scale there is extrapolated")
            scale_note = f"scaled on black marks every {args.mark_spacing:g} m"
            results["marks"] = len(ys_m)
        else:
            log("  not enough marks found for scaling; raw strip only")
    elif use_line and not args.no_scale and line_kind == "white":
        widths = tape_width_profile(strip, line_x, ppm_guess, args.tape_width)
        r = metres_from_tape(widths, args.tape_width, strip.shape[0], ppm_guess,
                             args.tape_start, args.tape_end, log, strip, line_x,
                             args.scale_smooth, args.scale_limit)
        if r is not None:
            pos, met, info, m_origin, m_sign = r
            ctrl = (pos, met)
            results.update(info)
            if info.get("scale_source") == "tape readings":
                scale_note = (f"scaled on tape readings {args.tape_start:g}-"
                              f"{args.tape_end:g} m (even scale)")
            elif info.get("graduation_coverage", 0) >= 0.3:
                scale_note = "scaled on tape 1 cm graduations"
            else:
                scale_note = f"scaled on tape width ({args.tape_width:g} mm)"
            if "tape_reading_correction" in info:
                scale_note += (f" + tape readings {args.tape_start:g}-"
                               f"{args.tape_end:g} m")
            elif "readings" not in scale_note:
                scale_note += ", approx. - enter the tape readings"
            with open(os.path.join(out, f"{name}_tape_width.csv"), "w",
                      newline="") as fh:
                w_ = csv.writer(fh)
                w_.writerow(["row_raw_strip", "metres", "tape_width_px"])
                for i in range(0, strip.shape[0], 10):
                    w_.writerow([i, round(float(met[i]), 4),
                                 "" if not np.isfinite(widths[i])
                                 else round(float(widths[i]), 2)])
        else:
            log("  tape not measured well enough for scaling; raw strip only")

    labelled_src = horiz
    ppm_lab, m0_lab = None, 0.0
    if ctrl is not None:
        pos, met = ctrl
        scaled, m0 = resample_strip(strip, line_x, pos, met, args.ppm,
                                    args.scale_smooth, args.scale_limit)
        sh = cv2.rotate(scaled, cv2.ROTATE_90_COUNTERCLOCKWISE)
        p_sc = os.path.join(out, f"{name}_strip_scaled.jpg")
        save_jpg(p_sc, sh, log)
        results["outputs"]["scaled"] = p_sc
        results["length_m"] = round(float(met[-1] - met[0]), 2)
        log(f"Saved {p_sc}  ({args.ppm} px per metre, "
            f"length {met[-1] - met[0]:.2f} m)")
        labelled_src = sh
        ppm_lab = args.ppm
        m0_lab = m_origin + m_sign * m0
        if line_kind == "orange":
            scale_note += ", first mark = 0 m"

    lines = info_lines(meta, args, line_kind, scale_note)
    if not args.no_labels:
        lab = add_header(labelled_src, lines, ppm_lab, m0_lab, m_sign)
        p_lab = os.path.join(out, f"{name}_strip_labelled.jpg")
        save_jpg(p_lab, lab, log)
        results["outputs"]["labelled"] = p_lab
        log(f"Saved {p_lab}")
    # preview: small, always labelled
    f = 2400 / labelled_src.shape[1] if labelled_src.shape[1] > 2400 else 1
    pv = cv2.resize(labelled_src, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    pv = add_header(pv, lines, ppm_lab * f if ppm_lab else None, m0_lab, m_sign,
                    max_text_h=24)
    p_pv = os.path.join(out, f"{name}_preview.jpg")
    cv2.imwrite(p_pv, pv, [cv2.IMWRITE_JPEG_QUALITY, 90])
    results["outputs"]["preview"] = p_pv

    info = {"video": os.path.basename(args.video), "dive": meta,
            "line_type": line_kind, "scale": scale_note,
            "settings": {k: getattr(args, k) for k in
                         ("start", "end", "step", "band", "width", "k1", "ppm",
                          "max_width", "match_zone", "blend", "crop", "straighten",
                          "scale_smooth", "scale_limit",
                          "torch", "color", "tape_width", "tape_start",
                          "tape_end", "mark_spacing")},
            "results": {k: v for k, v in results.items() if k != "outputs"},
            "created": dt.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(out, f"{name}_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    log(f"Finished in {time.time()-t0:.0f} s. Results in: {out}")
    P(1.0)
    results["out"] = out
    return results


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args, log=lambda m: print(m, flush=True))
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
