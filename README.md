# GoPro transect strip mosaic

Turn a downward-facing GoPro video of a reef transect into **one long, straight,
metre-scaled strip image** of the seabed under the line. Free, open source, runs
offline on an ordinary laptop (Windows, macOS or Linux).

![Sample strip from a pool test, metre ticks drawn on the black 1 m marks](docs/sample_preview.jpg)

*Pool test GX010252: 8 m of line with a black tape mark every metre. The yellow
ticks show the marks the script found; the scaled strip is then resampled so every
tick is exactly 1 m apart.*

## Why this exists

The tool was built for volunteer reef surveys with
[Big Fins Asia](https://www.bigfins.asia/) in Bali (December 2026). Classic
in-water methods (line or point intercept on a slate) depend on the diver's
eye and leave no record you can re-check. A **photo transect** keeps an image of
every metre of the survey, so cover can be scored later point by point, by a
human or by an AI annotation platform such as [ReefCloud](https://reefcloud.ai/), and checked again by
someone else.

Taking one photo per metre by hand is slow and easy to get wrong underwater. It is
much simpler to swim the line once with a GoPro pointing straight down and let
software build the transect image afterwards. General panorama stitchers do this
badly on transect video: the camera moves along a line rather than rotating, the
speed and height above the bottom change all the time, and sunlight ripples move
across the scene. This script uses the **transect line itself** as the guide and
the **1 m marks on the line** as the ruler.

## How it works

The idea came from a manual workaround: taking only a **narrow central band from
many frames** and laying them side by side gives a much straighter result than
stitching whole frames, because the centre of a wide-angle frame is the least
distorted part. The script automates that and adds scaling:

1. **Read frames.** Every 2nd frame by default, between optional start and end
   times.
2. **Optional lens correction.** A one-parameter radial correction (`--k1`) for
   residual barrel distortion.
3. **Lock onto the line.** In each frame the orange line is found (local redness in
   Lab colour space, then a robust RANSAC line fit). The frame is rotated and
   shifted so the line is vertical and centred. This removes heading changes and
   sideways drift. Line positions are smoothed over about half a second.
4. **Measure the motion.** Each line-locked frame is matched to the previous one
   (ORB features, RANSAC similarity transform; phase correlation as a fallback).
   This gives how far the camera moved along the line and any change of scale,
   which is a change of height above the bottom. Frames where the diver stops or
   backs up are dropped.
5. **Blend central bands.** Only a narrow band (`--band`, 12% of frame height by
   default) around the centre of each frame is pasted on the strip, with a
   triangular weight so neighbouring bands blend smoothly. Many overlapping bands
   also average out moving sunlight patterns.
6. **Scale with the 1 m marks.** The black tape marks are found along the line
   (the line gets darker and loses its orange colour). Each 1 m segment is then
   stretched to exactly 1 m, along and across the line, at a fixed resolution
   (1000 px per metre by default, so 1 mm per pixel). This corrects uneven swim
   speed and height, including a sudden depth change.

## Installation

You need Python 3.9 or newer.

**Windows:** install Python from https://www.python.org/downloads/windows/ (64-bit
installer) and tick **"Add python.exe to PATH"** on the first screen.

Then, in a terminal (Command Prompt on Windows), from this folder:

```
pip install -r requirements.txt
```

This installs [opencv-python](https://pypi.org/project/opencv-python/) and
[numpy](https://pypi.org/project/numpy/).

## Usage

**Easiest (Windows):** drag the GoPro video onto `make_strip.bat`. A window shows
progress (about 2 to 5 minutes for a 75-second clip). Results go to a new folder
next to the video called `<video name>_mosaic`.

**Command line:**

```
python transect_strip.py GX010252.MP4
python transect_strip.py GX010252.MP4 --start 3 --end 70
python transect_strip.py --help
```

### Outputs

| File | What it is |
|---|---|
| `*_strip_scaled.jpg` | Strip resampled so the marks are exactly 1 m apart (1000 px per metre by default). First mark found = 0 m. **Use this one for scoring.** |
| `*_strip.jpg` | Raw strip before the 1 m correction. |
| `*_preview.jpg` | Small preview with the metre ticks drawn, to check the marks were found. |
| `*_marks.csv` | Position of each mark in the raw strip and the gap to the previous one ([sample](docs/sample_marks.csv)). |

Always open the preview. If a tick is not on a black mark, use the raw strip or
re-film. The console also prints the mark spacing: very uneven numbers mean a mark
was missed or a dark spot was taken for a mark.

### Options

| Option | Default | When to change it |
|---|---|---|
| `--start S --end S` | whole video | Cut the descent and turnaround (seconds). |
| `--band 0.12` | 0.12 | Height of the central band taken from each frame. Smaller = less lens warping but more sensitive to bad frames. Larger = smoother, blurrier. |
| `--step 2` | 2 | Use every 2nd frame. `1` = every frame (slower, a bit more precise). |
| `--width 0.6` | 1.0 | Keep only the middle 60% across the line (narrower belt, less edge warping). |
| `--ppm 1000` | 1000 | Pixels per metre of the scaled strip. |
| `--k1 -0.03` | 0 | Extra lens straightening if straight edges still curve. Try small values. |
| `--line-contrast 8` | 12 | Lower it if the orange line is not found (murky water, red light lost at depth). |
| `--no-line` | off | Videos without a line (straightening then uses image matching only). |
| `--no-marks` | off | Skip the 1 m scaling. |
| `-o FOLDER` | next to video | Output folder. |

## Filming tips

- Keep the line in frame the whole time, near the centre, roughly along one side
  of the frame.
- Put a clearly visible black mark on the line every 1 m (a wider band of tape
  helps in murky water).
- Swim slowly and steadily. Stops are fine; backing up is ignored.
- Start and stop recording over the line, not during the descent.
- A light line drifts: anchor both ends and add weights every 2 to 3 m.

## Known limits

- Tested so far on one pool video (Linux). Sea footage, depth colour loss and
  Windows decoding still need testing.
- Objects with height (coral heads, walls) show some parallax smearing; the strip
  is accurate for the surface the line lies on.
- Distance before the first mark and after the last mark uses the nearest 1 m gap.
- Some PCs cannot decode GoPro H.265 (HEVC) video in OpenCV. The script then stops
  with a message. Workaround: re-export the clip as H.264 MP4 and run the script on
  that.
- The orange line detector assumes a reddish/orange line. Other colours need a
  code change.

## Licence

MIT, see [LICENSE](LICENSE).
