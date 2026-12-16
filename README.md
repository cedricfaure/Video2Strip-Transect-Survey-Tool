# GoPro transect strip mosaic

**From one downward-facing GoPro pass along a benthic transect line to a single,
continuous, metre-referenced orthographic strip of the seabed, at 1 mm per pixel.**

![15 m of white survey tape at Sidem, Amed, built from GoPro video GX010467](docs/img/hero_GX010467_strip.jpg)

*GX010467, Sidem (Amed, Bali), 14 Dec 2026: a 15 m white fibreglass survey tape, filmed
at 1080p 30 fps in an 88.6 s swim and built from 1,328 line-locked frames.*

`transect_strip.py` is a free, offline, open-source Python/OpenCV pipeline
(about 1,750 lines, MIT licence). It uses the **transect line as a geometric
prior** and the **marks on that line as an in-situ ruler**. It turns nadir
video, or a folder of burst photos, into a 1-D "video ribbon" mosaic. The mosaic
is resampled to a fixed ground sampling distance (GSD), so it can be scored
point by point (point-intercept on the image) or fed to a computer-vision model.
It runs on an ordinary Windows, macOS or Linux laptop, from a small window (GUI)
or from the command line.

The tool supports two kinds of transect reference:

- an **orange line** (for example SMB reel line) with a **black tape band every metre**;
- a **white measuring tape** (for example a 15 or 30 m fibreglass survey tape),
  scaled from the tape readings at both ends of the swim.

> This project was developed during a December 2026 volunteer experience with
> [Big Fins](https://www.bigfins.asia/) and [Dive Culture](https://www.diveculturebali.com/)
> in Amed, Bali. See [Acknowledgements](#acknowledgements).

---

## Contents

1. [Reading guide](#reading-guide)
2. [At a glance](#at-a-glance)
3. [Why a continuous strip: scientific context](#why-a-continuous-strip-scientific-context)
4. [In-water protocol](#in-water-protocol)
5. [Processing pipeline in detail](#processing-pipeline-in-detail)
6. [Outputs and quality control](#outputs-and-quality-control)
7. [Field validation, 12 to 14 December 2026](#field-validation-12-to-14-december-2026)
8. [Error sources and known limits](#error-sources-and-known-limits)
9. [Using the strips downstream (scoring and ML)](#using-the-strips-downstream-scoring-and-ml)
10. [Installation](#installation) · [Usage](#usage) · [Options](#options)
11. [Testing without real footage](#testing-without-real-footage)
12. [Acknowledgements](#acknowledgements) · [References](#references) · [Licence](#licence)

## Reading guide

| You are a... | Start with |
|---|---|
| **Technical diver / survey team** | [In-water protocol](#in-water-protocol), [Usage](#usage), [Error sources](#error-sources-and-known-limits) (parallax and filming height) |
| **Marine researcher** | [Scientific context](#why-a-continuous-strip-scientific-context), [Field validation](#field-validation-12-to-14-december-2026), [Error sources](#error-sources-and-known-limits) |
| **Conservation practitioner** | [At a glance](#at-a-glance), [Outputs](#outputs-and-quality-control), [Using the strips downstream](#using-the-strips-downstream-scoring-and-ml) |
| **AI engineer / data scientist** | [Processing pipeline](#processing-pipeline-in-detail), [Using the strips downstream](#using-the-strips-downstream-scoring-and-ml), [Testing](#testing-without-real-footage) |

## At a glance

| | |
|---|---|
| **Input** | GoPro MP4 (H.264; HEVC if your OpenCV build decodes it), 1080p or 4K, or a folder of JPEG/PNG/TIFF stills (burst or time-lapse) |
| **Geometry** | Camera pointing straight down (nadir), moving along a straight transect line, with the line in frame |
| **Output** | One continuous strip, resampled to **1000 px per metre (GSD 1 mm/px)** along and across the line, plus a labelled copy, a preview, a CSV of scale control points and a JSON run record |
| **Scale reference** | Black 1 m marks on the line, or the tape readings at both ends of the swim (fallbacks: 1 cm graduations, apparent tape width) |
| **Typical swim** | About 90 s per 15 m at constant height |
| **Processing time** | 1.5 min (67 burst photos) to 13 min (1,328 video frames) per 15 m on a laptop CPU; no GPU |
| **Dependencies** | Python 3.9+, `opencv-python`, `numpy` (`tkinter` for the GUI) |
| **Status** | Field-tested in a pool and on two reef sites; a research prototype, not yet validated against in-situ cover estimates |

## Why a continuous strip: scientific context

Most volunteer reef monitoring, including at Big Fins today, is recorded
in situ on a slate: lifeform codes and colony counts along a line or belt. The
record cannot be re-checked after the dive. Differences between observers stay
hidden, and a new question (bleaching stage, marine debris, a new taxon) needs a
new dive.

![3 m of the GX010467 strip at 1 mm per pixel](docs/img/strip_3m_GX010467.jpg)

*The same transect as a permanent image record: 3 m of the GX010467 strip, every
colony kept on file and open to rescoring by another observer or by software.*

Image-based benthic surveys solve this, and they are the recommended practice
for percent cover:

| Programme | Images | How cover is scored |
|---|---|---|
| GCRMN Wider Caribbean, Annex D ([PDF](https://icriforum.org/wp-content/uploads/2019/12/Annex_D_-_Proposed_data_methods.pdf)) | 0.9 x 0.6 m photo-quadrats, 15 per transect line, 75 per site | Points per image, classified into standard benthic categories |
| AIMS Long-Term Monitoring Program, SOP 10 ed. 2, 2020 ([PDF](https://www.aims.gov.au/sites/default/files/2020-11/AIMS_LTMP_SOP10v2_Benthic-surveys-photography_2020_DOI.pdf)) | About 75 photos per 50 m transect (section 3.3.2) | 40 images picked at random per transect, fixed points on each (section 3.6.4) |
| Big Fins today | None | Colony counts by lifeform and health status on a slate |

Both programmes score **discrete, non-overlapping frames**. A single scaled
strip adds information that separate frames do not carry:

| | Separate photos | One scaled strip (this tool) |
|---|---|---|
| Position along the line | Approximate, from frame order | Every pixel row has a metre value referenced to the line |
| Coverage | Gaps between frames by design | Continuous, so no colony is counted twice or missed between frames |
| Scoring grid | Random or fixed points per frame | Points at a fixed along-line spacing (for example every 0.5 m), or a belt of fixed width |
| Colonies across frame edges | Often cut | Seen whole, so colony size and counts in a 1 m belt are possible |
| Repeat surveys | Hard to match frame to frame | The same metre can be compared between surveys (change detection) |

The approach is close to [CorStitch](https://arxiv.org/abs/2505.00462)
(Maypa, Manalang, Licuanan and Soriano, 2025), which also builds mosaics from the
central strips of consecutive video frames. This tool differs in using the
**physical transect line** for rectification and metric scaling, which general
panorama stitchers lack. Those stitchers assume a camera rotating about its centre
(a homography between views), not a camera translating along a line at varying
speed and altitude over a 3-D surface.

## In-water protocol

![Left: pool test, orange SMB line with a black tape band every metre. Right: sea test, white 15 m survey tape and reel, first video frame](docs/img/setup_pool_and_sea.jpg)

*Left: pool test, 12 Dec 2026, orange SMB line with black 1 m bands. Right: Sidem, 14 Dec 2026, white 15 m survey tape.*

| | Recommendation | Why |
|---|---|---|
| **Camera** | GoPro in nadir orientation, **Linear** digital lens (not Wide or SuperView), video 1080p 30 fps (4K 60 fps also works) | Linear reduces barrel distortion at the frame edges; 1080p cut file size to about 200 MB per minute against about 500 MB for 4K |
| **Reference line** | Orange line with **wide** black bands every 1 m (preferred), or a white tape kept **flat, taut, centimetre side up** | The orange line contrasts with pale coral and has a constant width; the white tape blends with white coral and twists to its inch side |
| **Line rigging** | Anchor both ends; add weights every 2 to 3 m | A light line drifts in surge and bends the strip |
| **Swim** | Line near the frame centre, roughly parallel to one frame side; steady speed, about 90 s per 15 m; **constant height**; no pitch or roll | The strip is built from the frame centre; speed changes are corrected, but tilt and height changes add error |
| **Height** | Swim higher over high-relief reef (about 2 m above 40 cm colonies rather than 1 m) | Parallax grows with relief divided by camera altitude |
| **Lighting** | Natural light at shallow depth; below about 20 m, wide-angle video lights angled in, kept in a fixed position relative to the camera | The flat-field correction assumes the light pattern stays fixed in the frame |
| **Records** | Start and stop recording over the line; keep the reel and the end loop in the first and last frames; write down the tape readings at both ends, site, transect, depth and surveyor | The readings set the scale for a white tape; dive details go into the labelled strip and the JSON record |

A planned **survey rig** (rigid 25 mm PVC frame, centred flat GoPro mount, bubble
level, soft-tipped feeler rod touching the bottom, two lights, foam float for
neutral trim) should hold verticality and altitude. That would reduce parallax
and keep the scale steadier. In the pool test, a tape measure was too flexible as
a standoff. Note this is optional - Tests were performed without a rig.

## Processing pipeline in detail

The script runs a sampling pass and three passes over the clip. Frames are
streamed and never all held in memory.

```mermaid
flowchart LR
    A[Video or photo folder] --> B["Pass 0: 24 sample frames<br/>flat field, grey-world gains,<br/>line type and orientation"]
    B --> C["Pass 1: line detection<br/>per frame + RANSAC fit,<br/>temporal smoothing"]
    C --> D["Pass 2: registration<br/>line-locked ORB/SIFT +<br/>RANSAC similarity,<br/>outlier repair"]
    D --> E["Pass 3: rendering<br/>central-band compositing,<br/>sharp or feather weights"]
    E --> F["Metric scaling<br/>black-mark chain (DP) or<br/>tape readings / graduations"]
    F --> G["Resampling to 1000 px/m<br/>labels, ruler, CSV, JSON"]
```

### Step 1. Frame decoding and decimation

- Video: every 2nd frame by default (`--step 2`), between optional `--start` and
  `--end` times. Skipped frames are only grabbed, not decoded to BGR, which saves time.
- Photos: every file in name order (`--start`/`--end` count photos). Capture time
  comes from the EXIF date.
- Frames wider than 1920 px are downsampled first with area interpolation
  (`--max-width`). This is 3 to 4 times faster on 4K footage, with little loss of
  useful detail after the band compositing.
- Recording date and time come from the MP4 `mvhd` box (seconds since 1904, UTC
  on recent GoPros) and are converted with `--utc-offset` (8 for Bali, WITA) or the
  computer's time zone.

### Step 2. Optional geometric correction

`--k1` applies a one-parameter radial distortion model through
`cv2.initUndistortRectifyMap`, with focal length approximated as the image width
(about 90 degrees horizontal field of view, Linear lens). It is off by default.
Only the least distorted central part of each frame reaches the strip (step 6),
and the in-situ scale (step 7) absorbs the remaining radial and refraction
effects at the plane of the line.

### Step 3. Radiometric correction (pass 0)

Estimated once per clip from 24 evenly spaced sample frames, then applied
identically to every frame, so colours do not drift along the strip:

- **Flat-field / vignetting correction** (`--torch`): mean luminance of the
  samples at 1/8 resolution, Gaussian low-pass (sigma = 1/10 of the width),
  normalised to mean 1 with a floor of 0.25. Each frame is divided by it. This
  evens out the hot spot and the dark corners of a torch or video light.
- **Colour-cast removal** (`--color`): grey-world white balance. Per-channel gains
  are the mean intensity over the channel mean, clipped to 0.6 to 1.35 so red is
  not over-amplified into noise. On a white tape the gains are then refined on the
  tape's own brightest pixels (sampled along the detected line), which act as a
  neutral reference.

![Raw frame from GX010467 and the colour-corrected strip of the same clip](docs/img/colour_correction.jpg)

*Left: raw frame, GX010467 (natural light). Right: first 4.5 m of the
corrected strip. Grey-world gains B 0.84, G 0.93, R 1.35, then white balance on the tape.
A residual green tint remains on some strips.*

### Step 4. Line detection and rectification (pass 1)

Every frame is searched for the line at half resolution, using a per-pixel
**line score** map:

- **Orange line:** local redness, the a\* channel of CIELAB minus its 31 x 31 px
  box mean (a high-pass filter, robust to the general blue-green cast).
- **White tape:** lightness L\* penalised by local excess chroma, box-filtered
  15 px along the line direction, then a **thin-ridge (top-hat style) response**:
  each pixel must be brighter than *both* neighbours 3, 6 or 10 px to either side.
  A tape is long, thin and straight; pale coral patches are short or wide, so they
  score low.

![Frame as filmed, line detected with its RANSAC fit, and frame rectified on the line](docs/img/line_lock.jpg)

*GX010467 at 30 s: (a) as filmed, (b) line found and fitted, (c) rotated and
shifted so the line is vertical and centred (line-locked frame).*

On every 3rd row, the maximum of the score above a contrast threshold (12 for
orange, 18 for white, `--line-contrast`) is kept as a candidate. A **RANSAC**
line fit (150 iterations, inlier tolerance max(3 px, 0.6% of the width)),
refined by least squares on the inliers, gives the line's position at the
central row and its angle. A fit is rejected if it is more than 45 degrees from
the along-track axis or if its inliers span less than half the frame. For a
white tape and for photos, the search is restricted to ±12% of the width around
the previous detection (tracking), for up to 15 frames after the last success.

In pass 0, both line types and both frame orientations (0 and 90 degrees) are
tried on the samples with `--line auto`, and the combination with the highest
summed inlier fraction wins. If the line is found in fewer than 20% of frames,
line locking and scaling are disabled and the strip is built from image
registration only.

Line positions and angles are gap-filled, median-filtered and box-smoothed over
about 0.5 s. Each frame is then mapped by a rigid transform (rotation about the
line's central point, translation to the frame centre), which removes heading
changes (yaw) and lateral drift (sway).

![Frame as filmed, luminance only, and thin-ridge score](docs/img/white_tape_ridge.jpg)

*Why the thin-ridge score matters (GX010467): (a) frame, (b) brightness alone,
where white coral lights up as much as the tape, (c) thin-ridge score, where only the
tape stands out. The tape was found in 39% of frames before this detector and in 100%
after it. Below, the v1 strip bends wherever the detector jumped to pale coral.*

![GX010467 v1 strip before the thin-line tracker](docs/img/white_tape_failure_v1.jpg)

### Step 5. Inter-frame registration (pass 2)

Each line-locked frame is registered to the previous one, in grayscale at half
resolution after **CLAHE** ([contrast-limited adaptive histogram
equalisation](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html),
clip 2.0, 8 x 8 tiles), which recovers texture in low-contrast water.

- **Video:** [ORB](https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html)
  keypoints (3,000 features, FAST threshold 10) and binary descriptors, matched
  by brute-force Hamming distance with cross-check. A **4-DoF similarity
  transform** (translation, rotation, uniform scale; `cv2.estimateAffinePartial2D`)
  is fitted by RANSAC (1.5 px reprojection threshold). It is accepted with at
  least 25 inliers and a scale change between 0.9 and 1.1.
- Features are taken only from a **central matching zone** (`--match-zone 0.4`,
  40% of the frame height). Over high-relief reef the frame edges move differently
  from the central band the strip is built from (parallax). If the zone fails, the
  whole frame is tried.
- **Photos:** SIFT (4,000 features), Lowe ratio test 0.75, RANSAC at 4 px, at least
  15 inliers, scale 0.8 to 1.25. SIFT tolerates the large displacements (about a
  third of a frame) and the lens distortion between photos taken 1 s apart.
- **Fallback:** if no transform is accepted, FFT **phase correlation** gives a pure
  translation.

From each transform the script keeps the displacement of the frame centre
(along-track and cross-track) and the log scale change, which is a change of
camera altitude. These motion series are cleaned with a robust outlier test
(running median over 9 frames, threshold max(4 x MAD, a floor), MAD over 31
frames). Outliers and all fallback estimates are replaced by the running median.
For photos only fallbacks are replaced, because large uneven steps are normal,
and the scale change is set to zero (the metric scaling recovers it).

The camera trajectory is then integrated:

$$S_k = S_{k-1}\,e^{\Delta\log s_k}, \qquad Y_k = Y_{k-1} + S_{k-1}\,\Delta y_k$$

where $S$ is the cumulative scale (canvas px per frame px), clipped to 0.6 to
1.6 times its median against long-clip drift, and $Y$ is the along-track canvas
position. With a line, the cross-track position is zero by construction. If the
swim runs "backwards" in image coordinates, the axis is flipped. Frames that do
not advance beyond the furthest position so far (the diver stops or backs up) are
dropped, which keeps the mapping monotonic.

### Step 6. Central-band compositing (pass 3)

Each kept frame is warped onto the canvas with its rectification and placement
transform. Only a **narrow central band** of it contributes (`--band 0.12`, 12%
of the frame height, widened as needed to bridge the gap to its neighbours).
The centre of a wide-angle frame has the least distortion and the most
perpendicular view, so this is a discrete approximation of a push-broom
(line-scan) sensor.

![A line-locked frame with its 12% central band, and bands from successive frames laid end to end](docs/img/blend_modes_GX010269.jpg)

*Same branching coral on GX010269 (13 Dec): v2 (top), v3 with feather blending
(middle, ghosting), v3 with sharp blending (bottom).*

Two weighting schemes are available (`--blend`):

- **`sharp` (default):** Gaussian weight in the row distance to the frame centre,
  with sigma = 0.6 x the local frame spacing. Each output row comes almost entirely
  from the nearest frame: a tall colony appears once, at the cost of visible seams.
- **`feather`:** triangular (tent) weight over the whole band. Many frames are
  averaged, which hides seams and averages out caustics (moving sunlight patterns),
  but misregistered 3-D structure becomes ghosted.

For photos on a white tape, only the central 60% of each photo is used
(`--crop`), enlarged only where consecutive photos are too far apart to meet.
`--width` keeps only the central part across the line.

Accumulation is a weighted average in a rolling float32 window. Finished rows
are flushed to the 8-bit strip, so memory stays bounded on long transects
(guard: 10⁹ pixels).

![Manual central-band collage from GX010252 and the first script version](docs/img/pool_manual_vs_script.jpg)

*Where the idea came from (pool, GX010252): panorama software returned a single 16:9
frame. A manual collage of 20 central bands (top) stayed straight. The first script
version (bottom) automated it and stretched each 1 m segment to the black marks.*

### Step 7. Metric scaling

The raw strip has a non-uniform scale: swim speed, frame decimation and camera
altitude all change the number of raw pixels per metre. On GX010269 it ranged
from **627 to 2,172 px per metre**, a 3.5-fold variation as the diver rose and
sank. The scale is therefore taken from the reference line itself, as a monotone
piecewise mapping from raw row to metres.

![Raw strip pixels per metre between consecutive black marks, GX010269 v4](docs/img/chart_raw_ppm_per_metre_GX010269.jpg)

*Raw strip pixels per metre between consecutive black marks, GX010269 v4 (17 marks,
19.87 m). Each bar is one 1 m segment that the resampling brings back to 1000 px.*

**Orange line, black marks.**

1. A **mark score** is computed along the line's own pixels only (a ±1.2 cm
   corridor that follows the line's redness peak row by row), so dark rocks or
   shadows beside the line are ignored. The score is the drop in a\* (the line
   loses its orange) plus half the drop in HSV value (it gets darker). Both are
   high-pass filtered over 25 cm, normalised to robust z-scores (MAD x 1.4826)
   and Gaussian-smoothed over about 2 cm.
2. Candidates are local maxima with z ≥ 2.5, with non-maximum suppression over
   25 cm.
3. The marks are selected as the best **chain** by **dynamic programming**. A chain
   maximises the summed candidate strength minus a cost per mark, a cost per
   bridged (missed) mark (a gap may span up to 3 mark intervals), and a penalty
   λ·(log of the ratio of successive spacings)² that allows the spacing to drift
   slowly with altitude. Spacing is limited to 0.3 to 3 times the expected value.
   A strict first pass estimates the local metre spacing; a lenient second pass,
   pulled towards that local spacing and restricted to strong candidates,
   recovers faint marks without letting clusters of dark spots form a chain.
4. Each inter-mark segment is mapped linearly to `--mark-spacing` (1 m). The
   segments before the first and after the last mark are extrapolated with the
   nearest gap, with a warning if that is more than 1.3 m.

**White tape.** Three scale sources, in order of reliability:

1. **Tape readings at both ends** (`--tape-start`, `--tape-end`; metres or
   `ft`/`in`, because the tape can flip to its imperial side). When both are
   given, they alone set an **even scale**. The tape's start (reel) and end (end
   loop) are located in the strip from where tape detections rise or drop sharply
   in 25 cm windows near the strip ends, and the readings are pinned there.
2. **1 cm graduations**, read by a **sliding short-time Fourier transform** along
   the tape. Hann-windowed segments of about 0.3 m with 75% overlap, zero-padded 8
   times; the spectral peak is searched within ±20% of the period predicted by the
   tape width and kept if it is 6 times the median spectrum, with parabolic
   sub-bin interpolation. Readings more than 35% off the median, or 15% off the
   tape-width trend (an inch pattern reads 1.27 or 2.54 times off), are rejected.
3. **Apparent tape width** (`--tape-width`, 13 mm by default; measure yours):
   per-row half-maximum width with sub-pixel edges, after vertical dilation to
   bridge the printed graduations. It is the least reliable, because a tilted tape
   looks narrower.

In cases 2 and 3 the scale profile is **regularised** (`steady_scale`). It works
on metres per row, so total length is preserved: median filtering, clipping to
±25% of the median (`--scale-limit`), double box smoothing over 2 m
(`--scale-smooth`), then renormalisation to the measured length. Camera altitude
changes slowly, so a scale that jumps between neighbouring frames is measurement
noise, not signal.

![Free scale vs steady scale on burst photos Test1](docs/img/scale_regularisation.jpg)

*Test1 (63 burst photos): without regularisation each photo pair sets its own scale
and the strip swells and pinches (top); with the default limits it does not (bottom).*

### Step 8. Resampling, labelling and export

The raw strip is resampled with `cv2.remap` (bilinear) to exactly `--ppm`
pixels per metre (1000 by default, GSD 1 mm). The inverse map comes from
interpolating the metre control points. The **cross-track scale follows the local
along-track scale** (regularised with the same limits), so pixels stay close to square and a colony keeps its true
aspect ratio. Remapping runs in tiles, because OpenCV cannot remap images longer
than 32,767 px, and any JPEG longer than 65,535 px is downscaled to fit the
format limit.

The labelled copy adds a header (site, transect, depth, date, time, surveyor,
notes, line type, scale source) and a metre ruler with 10 cm ticks. The ruler
counts in the tape's own direction when readings are given (for example 15 to 0 m).

## Outputs and quality control

| File | Content |
|---|---|
| `*_strip_scaled.jpg` | Strip at 1000 px per metre, no overlay. **The analysis product**: use it for scoring or ML |
| `*_strip_labelled.jpg` | Same strip with header and metre ruler, for reports and archives |
| `*_strip.jpg` | Raw strip before metric resampling |
| `*_preview.jpg` | Small labelled copy (2,400 px wide) for a quick check |
| `*_info.json` | Dive metadata, every setting, line type, scale source, coverage statistics and length: the run's provenance record |
| `*_marks.csv` | Orange line: each mark's metre index, raw-strip row, gap and strength ([sample](docs/sample_marks.csv)) |
| `*_tape_width.csv` | White tape: raw row, metres and apparent tape width every 10 rows |

**Quality-control checklist**

- Open the preview. On an orange line, every whole metre of the ruler should sit on a black band.
  On a white tape, the ruler should match the numbers printed on the tape.
- Read the log for `WARNING: uneven mark spacing`. A gap outside 0.5 to 2 times the
  median means a missed or a spurious mark; check `*_marks.csv`.
- Check the line detection rate (`line found in N% of frames`) and the number of
  fallback matches. In our tests, good runs had 100% detection and 0 fallbacks on video.
- For a white tape without readings, the log tells whether the graduations or only
  the width were used. Treat width-only lengths as approximate (5 to 10% error, or worse).

## Field validation, 12 to 14 December 2026

Three days of tests drove four versions of the code. All figures below come from
the run logs.

| Date | Site | Footage | Main finding | Code change |
|---|---|---|---|---|
| 12 Dec | Pool | GX010252, 8 m orange line, 1 m marks | Panorama software (Microsoft ICE) failed; a manual central-band collage worked | Initial version: line-locked central bands, ORB, mark scaling |
| 13 Dec | Jemeluk Bay | GX010269, 4K 60 fps, 17 to 77 s | Breaks, missed marks, repeated tall corals, 38 min run time | PR 1: sharp seams, 4K downsampling, GUI, torch and colour correction, white tape support |
| 14 Dec | Sidem | GX010467 video and two burst runs (Test1, Test2), 15 m white tape | White coral confused with the tape; tape twists to its inch side | PR 2: two-pass mark chain, thin-ridge tape tracker. PR 3: photo input, central crop, scale regularisation, scale from tape readings |

**Orange line at sea (GX010269).** From v1 to v4, the strip went from broken
sections (11 marks found, 11.0 m) to a continuous 19.87 m strip with 17 marks.
In v4, all 1,799 frames registered without fallback and 88 jumpy motion values
were repaired. The true line length was not measured on that dive.

![GX010269 strips, versions 1 to 4](docs/img/versions_GX010269.jpg)

**Parallax.** A branching colony crossed by seams in v3 (top) and after the
central-zone matching and motion repair fixes in v4 (bottom):

![Branching coral 14.7 to 16.7 m, v3 sharp and v4](docs/img/parallax_fix_GX010269.jpg)

**Video against burst photos, same 15 m white-tape transect (Sidem).**

![Video GX010467 and burst photos Test2 on the same transect](docs/img/video_vs_burst.jpg)

| Measure | Video GX010467 | Burst photos Test2 |
|---|---|---|
| Input | 1080p 30 fps, 88.6 s, 1,328 frames used | 67 photos at 1 per second, 5568 x 4872 reduced to 1920 x 1680 |
| Frames that failed to register (fallback) | **0 of 1,328** | 17 of 67 (25%) |
| Raw along-track resolution | **3,775 px per metre** | 898 px per metre |
| Processing time | 13 min | **1.5 min** |
| Tape at the joins | Continuous | Doubled or stepped in places |
| Positional agreement between the two strips | about 0.5 m | |

![Close-ups: burst photos (top) and video (bottom)](docs/img/video_vs_burst_closeup.jpg)

*Left: plate coral at the 0 m end. Right: tube sponges, 13 to 14.5 m. In each pair,
burst photos on top and video below.*

**White tape scale sources (Test1, GX010467).** The 1 cm graduations read 1.3 to
1.55 times short on Test1 photos (10.3 to 13.1 m for a 15 m tape). The tape width
gave 20.61 m against 14.85 m from graduations on GX010467 v1. With the tape readings
only (Test1 v12), the end loop landed at 0 m within 5 cm. Readings are therefore the
default scale source for a white tape.

![Test1 photos: tape twisted to its feet-and-inch side (left), centimetre side up (middle and right)](docs/img/white_tape_twist.jpg)

**Synthetic data.** On synthetic videos with known geometry (uneven speed, heading
wobble, an altitude step, optional torch and colour cast), strip length came out
within 0.3% of the true 7.36 m, for the orange line (also with dark distractor
rocks) and for the white tape read from its graduations.

**Recommendation from the tests:** 2 passes : 1 for video, second for burst photos; use Video to generate a mosaic strip
and photo burst - 1m interval or 1s frequency as back up or to upload to ReefCloud. Use the orange line with
wide black bands rather than the white tape; a rig that holds altitude and
verticality; and paired transects against the slate method before adoption.

## Error sources and known limits

- **Parallax and the 2.5-D assumption.** The strip is a mosaic on one reference
  plane, the plane of the line. Anything that stands up from it (coral heads,
  sponges, sea fans, walls) moves across the frame faster than the substrate, and
  can be repeated, stretched or cut at seams. The error grows with relief over
  camera altitude. Mitigations: swim higher, use the Linear lens, keep the line
  under the frame centre, sharp blending (default), `--width 0.7`. True 3-D
  reconstruction needs structure-from-motion photogrammetry, which this tool does
  not do.
- **Scale is exact only at the line.** It is measured on the line and applied
  across the strip. A sloping bottom, or a line lifted off the substrate, biases
  cross-track distances.
- **Altitude and tilt.** Pitch and roll are not modelled; the similarity model
  assumes the camera stays roughly nadir.
- **Refraction.** Behind a flat port the effective field of view narrows in water.
  Calibrating the scale on the line absorbs this at the plane of the line; nothing
  else corrects for it.
- **Extrapolated ends.** Distance before the first and after the last mark uses the nearest gap.
- **Colour.** One set of gains per clip: no depth- or distance-dependent attenuation
  model. A residual green tint can remain. Do not use pixel colour as a
  quantitative bleaching index without a colour reference card in the frame.
- **Direction.** Strips are written in their own filming direction; reversing one is not yet supported.
- **Codecs.** Some PCs cannot decode GoPro H.265 (HEVC) in OpenCV. The script stops
  with a message; re-export the clip as H.264 MP4.
- **Line types.** Only an orange/red line and a white tape are detected; other colours need a code change.
- **Validation status.** Tested on one pool clip, two reef sites and synthetic
  videos. Cover estimates from strips have **not yet** been compared with in-situ
  slate surveys (planned: 5 to 10 paired transects, strip and slate on the same line).

## Using the strips downstream (scoring and ML)

- **Point-intercept on the image.** At a fixed GSD of 1 mm/px, a point every 0.5 m
  along the line is simply every 500 px along the strip; a 1 m belt is ±500 px
  across the line. Upload `*_strip_scaled.jpg`, or tiles cut from it, to an
  annotation platform such as [ReefCloud](https://reefcloud.ai/) (run by the
  Australian Institute of Marine Science) for human or model-assisted point
  classification.
- **Tiling for computer vision.** Very long strips (15 m is 15,000 px) exceed the
  input size of most models and some web uploaders. Cut fixed-size tiles (for
  example 1 x 1 m, 1000 x 1000 px), keeping the metre offset of each tile as
  metadata so predictions map back to positions on the line.
- **Dataset hygiene.** Tiles from one transect are spatially autocorrelated.
  Split train, validation and test sets **by transect or site**, not by tile, to
  avoid leakage. Expect domain shift between sites, depths, lighting and seasons.
- **Artefacts a model will see.** Seams, ghosting (feather mode), black padding at
  the strip edges, and the line itself. Mask the padding and decide whether the line
  pixels are a class or are excluded from scoring.
- **Provenance.** Keep `*_info.json` next to every strip: it records the settings,
  scale source and coverage needed to reproduce or audit the run.

## Installation

You need Python 3.9 or newer.

**Windows:** install Python from python.org (64-bit installer) and tick **"Add
python.exe to PATH"** on the first screen.

Then, in a terminal (Command Prompt on Windows), from this folder:

```
pip install -r requirements.txt
```

This installs [opencv-python](https://pypi.org/project/opencv-python/) and
[numpy](https://pypi.org/project/numpy/). The window uses tkinter, which comes with
the standard Python installers for Windows and macOS (on Linux you may need the
`python3-tk` package).

## Usage

### Window (easiest)

Double-click `run_gui.bat` (Windows) or run `python transect_gui.py`.

![The strip mosaic window](docs/gui.png)

1. Pick the video, or a folder of photos with **Photos...**. Date and time are filled in from the file.
2. Choose the line type, or leave it on automatic.
3. Tick **Torch used** if you filmed with a dive light, and **Remove colour
   cast** for blue-green footage. Set start and end times to skip the descent.
4. Type the tape readings (white tape) and the dive information, which is
   printed on the labelled image.
5. Press **Make strip**, then **Open results**, and check the preview.

The window remembers your settings (except video, date, time and tape readings)
for next time.

### Photos instead of video

The tool also takes a **folder of photos** taken along the line, for example
GoPro burst or time-lapse at 1 photo per second:

```
python transect_strip.py "Photo transect\Test1" --line white --color --tape-start 15 --tape-end 0
```

Photos are used in file-name order (start and end count photos). Each photo must
overlap the next one by at least about a third along the line. Only the central
60% of each photo is used (`--crop`). For a white tape, enter the readings at the
start and end; for a number read on the feet side, type for example `49.2ft`.
Video gave better results in our tests (see [Field validation](#field-validation-12-to-14-december-2026)).

### Drag and drop (Windows)

Drag the GoPro video onto `make_strip.bat`: it runs with default settings and
automatic line detection. Results go to a new folder next to the video called
`<video name>_mosaic`. A 60-second clip takes roughly 5 to 15 minutes on a laptop
(`--step 4` halves the time for 60 fps footage).

### Command line

```
python transect_strip.py GX010252.MP4
python transect_strip.py GX010252.MP4 --start 3 --end 70
python transect_strip.py GX010300.MP4 --line white --tape-start 0 --tape-end 30 \
       --torch --color --site "Jemeluk Bay" --depth 12 --transect T1
python transect_strip.py --help
```

## Options

| Option | Default | When to change it |
|---|---|---|
| `--line auto` | auto | `orange` (line with black marks), `white` (measuring tape) or `auto`. |
| `--mark-spacing 1` | 1 | Distance between the black marks on the orange line (m). |
| `--tape-width 13` | 13 | Width of the white tape in mm. Only used where the graduations can't be read. |
| `--tape-start 0 --tape-end 30` | none | Tape readings (m, or `ft`/`in`) at the start and end of the strip. Set an even scale and number the ruler. |
| `--torch` | off | Flat-field correction for uneven torch lighting and dark corners. |
| `--color` | off | Grey-world removal of the blue-green colour cast. |
| `--site --transect --depth --date --time --surveyor --notes` | empty | Dive information printed on the labelled image. Date and time default to the recording time. |
| `--utc-offset 8` | computer's time zone | GoPros store the recording time in UTC; this converts it to local time (8 = Bali). |
| `--start S --end S` | whole video | Cut the descent and turnaround (seconds; photo numbers for a folder). |
| `--band 0.12` | 0.12 | Height of the central band taken from each frame. Smaller = less lens distortion but more sensitive to bad frames. Larger = smoother, blurrier. |
| `--step 2` | 2 | Use every 2nd frame. `1` = every frame (slower, a bit more precise). |
| `--width 0.6` | 1.0 | Keep only the middle 60% across the line (narrower belt, less edge distortion and parallax). |
| `--crop 0.6` | 0.6 photos on white tape, else 1.0 | Use only the central part of each frame, along and across the line. Grows only where photos are too far apart to meet. |
| `--scale-limit 0.25` | 0.25 | The metre scale may vary at most ±25% along the strip. Stops the "balloon" stretching. |
| `--scale-smooth 2` | 2 | Scale changes are spread over this many metres (altitude changes slowly). |
| `--straighten` | off | Experimental: shift each photo sideways so the tape is straight. Made joins worse on real photos. |
| `--ppm 1000` | 1000 | Pixels per metre of the scaled strip (1000 = 1 mm GSD). |
| `--blend feather` | sharp | `sharp`: each row comes mostly from the nearest frame, so tall corals appear once. `feather`: smooth blend of many frames, softer seams but ghosting over tall corals. |
| `--match-zone 0.4` | 0.4 | Central fraction of the frame height used for feature matching. Smaller follows the strip's own content better over rough reef; `1` = whole frame. |
| `--max-width 1920` | 1920 | 4K frames are reduced to this width first (3 to 4 times faster, less memory). `0` = full resolution. |
| `--k1 -0.03` | 0 | Extra radial lens correction if straight edges still curve. Try small values. |
| `--line-contrast 8` | 12 orange, 18 white | Lower it if the line is not found (turbid water, red light lost at depth). |
| `--no-line` | off | Videos without a line (registration only, no line locking or scaling). |
| `--no-scale` | off | Skip the metric scaling. |
| `--no-labels` | off | Don't write the labelled copy. |
| `-o FOLDER` | next to video | Output folder. |

## Testing without real footage

`tests/make_synthetic.py` renders a synthetic transect video with known length
(uneven speed, heading wobble, an altitude step, optional torch hot spot, colour
cast and dark distractor rocks):

```
python tests/make_synthetic.py /tmp/orange.mp4 --line orange
python tests/make_synthetic.py /tmp/white.mp4 --line white --torch
python transect_strip.py /tmp/white.mp4 --torch --color
```

## Acknowledgements

This project was developed during a December 2026 diving and volunteer
experience with **[Big Fins](https://www.bigfins.asia/)** and
**[Dive Culture](https://www.diveculturebali.com/)** in Amed, Bali, Indonesia.
The pool test and the sea tests at Jemeluk Bay and Sidem took place during
that stay.

Many thanks to **Regan Holub** and **Gopaal G Jeyaram** for their support,
their assistance in and out of the water, and their expert training and patience.

## References

- AIMS (2020). *Surveys of benthic reef communities using underwater digital
  photography and counts of juvenile corals.* Long-Term Monitoring of the Great
  Barrier Reef, SOP 10, edition 2.
  [PDF](https://www.aims.gov.au/sites/default/files/2020-11/AIMS_LTMP_SOP10v2_Benthic-surveys-photography_2020_DOI.pdf)
- GCRMN Wider Caribbean Region. *Annex D: Biophysical baseline monitoring methods.*
  [PDF](https://icriforum.org/wp-content/uploads/2019/12/Annex_D_-_Proposed_data_methods.pdf)
- Maypa, J. C. L., Manalang, J. R., Licuanan, W. Y., Soriano, M. N. (2025).
  *CorStitch: Accessible video stitching for coral monitoring.* arXiv:2505.00462.
  [arxiv.org/abs/2505.00462](https://arxiv.org/abs/2505.00462)
- Rublee, E., Rabaud, V., Konolige, K., Bradski, G. (2011). *ORB: An efficient
  alternative to SIFT or SURF.* ICCV 2011, 2564-2571. See the
  [OpenCV ORB tutorial](https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html).
- OpenCV, [Histogram equalisation and CLAHE tutorial](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html).
- [ReefCloud](https://reefcloud.ai/), AI-assisted coral reef monitoring platform.

## Licence

MIT, see [LICENSE](LICENSE).
