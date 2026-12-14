# GoPro transect strip mosaic

Turn a downward-facing GoPro video of a reef transect into **one long, straight,
metre-scaled strip image** of the seabed under the line. Free, open source, runs
offline on an ordinary laptop (Windows, macOS or Linux), with a simple window
or from the command line.

Works with two kinds of transect line:

- an **orange line** (e.g. SMB reel line) with a **black tape mark every metre**;
- a **white measuring tape** (e.g. a 30 m fibreglass survey tape).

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
the **marks on the line** (black tape marks, or the printed graduations of a
measuring tape) as the ruler.

## How it works

The idea came from a manual workaround: taking only a **narrow central band from
many frames** and laying them side by side gives a much straighter result than
stitching whole frames, because the centre of a wide-angle frame is the least
distorted part. The script automates that and adds scaling:

1. **Read frames.** Every 2nd frame by default, between optional start and end
   times.
2. **Optional lens correction.** A one-parameter radial correction (`--k1`) for
   residual barrel distortion.
3. **Optional lighting fixes.** `--torch` evens out the bright spot and dark
   corners of a dive torch (a flat field averaged over the clip). `--color`
   removes the overall blue/green cast (fixed grey-world gains for the clip).
4. **Lock onto the line.** In each frame the line is found (orange: local
   redness in Lab colour space; white tape: locally bright, colourless pixels),
   then fitted with a robust RANSAC line. With `--line auto` the script tries
   both on sample frames and picks the better one; it also turns the frames 90
   degrees if the line runs across the frame. Each frame is rotated and shifted
   so the line is vertical and centred, which removes heading changes and
   sideways drift. Line positions are smoothed over about half a second.
5. **Measure the motion.** Each line-locked frame is matched to the previous one
   (ORB features, RANSAC similarity transform; phase correlation as a fallback).
   This gives how far the camera moved along the line and any change of scale,
   which is a change of height above the bottom. Frames where the diver stops or
   backs up are dropped.
6. **Blend central bands.** Only a narrow band (`--band`, 12% of frame height by
   default) around the centre of each frame is pasted on the strip, with a
   triangular weight so neighbouring bands blend smoothly. Many overlapping bands
   also average out moving sunlight patterns.
7. **Scale to true metres.** The strip is resampled at a fixed resolution
   (1000 px per metre by default, so 1 mm per pixel), along and across the line.
   This corrects uneven swim speed and height, including a sudden depth change.
   - *Orange line:* the black marks are found on the line itself (the line's
     own pixels lose their orange colour and get darker, so dark rocks or
     shadows beside the line are ignored). Among the candidates, the script
     keeps the chain of marks with the best total strength whose spacing stays
     consistent (it may change slowly with the camera height; a missed mark
     is bridged). Each segment between marks is then stretched to exactly 1 m
     (`--mark-spacing`).
   - *White tape:* the 1 cm graduations printed on the tape are read with a
     sliding Fourier transform along the tape, which gives the local pixels per
     metre. Where they are not readable, the apparent tape width (`--tape-width`,
     13 mm by default; measure yours) is used instead, which is less precise. If
     you give the tape readings at the start and end of the strip
     (`--tape-start`, `--tape-end`), the total length is forced to match them and
     the ruler shows the tape's own numbers.
8. **Label.** A labelled copy gets a header with the dive information (site,
   transect, depth, date, time, surveyor, notes), the line type and scale method,
   and a metre ruler with 10 cm ticks. Date and time are read from the video file
   when you leave them empty.

## Installation

You need Python 3.9 or newer.

**Windows:** install Python from https://www.python.org/downloads/windows/ (64-bit
installer) and tick **"Add python.exe to PATH"** on the first screen.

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

1. Pick the video. Date and time are filled in from the file.
2. Choose the line type, or leave it on automatic.
3. Tick **Torch used** if you filmed with a dive torch, and **Remove colour
   cast** for blue/green footage. Set start and end times to skip the descent.
4. Type the dive information. It is printed on the labelled image.
5. Press **Make strip**, then **Open results**.

The window remembers your settings (except video, date, time and tape readings)
for next time.

### Photos instead of video

The tool also takes a **folder of photos** taken along the line, for example
GoPro burst or time-lapse at 1 photo per second. Pick the folder with
**Photos...** in the window, or give the folder instead of a video:

```
python transect_strip.py "Photo transect\Test1" --line white --color
```

Photos are used in file-name order, every photo (start/end count photos). Each
photo must overlap the next one by at least about a third along the line:
swim slower, or take more photos per second, if the strip shows gaps or jumps.
With photos, the line is followed from photo to photo, and only failed matches
are repaired (big, uneven steps between photos are normal). Only the central 60% of each
photo is used (`--crop`), and the scale changes only gently along the strip
(the total length is kept). For a white tape, enter the tape
readings at the start and end (`--tape-start 15 --tape-end 0`, or the two
fields in the window; the tape can twist to its feet side, so for a number
read there type e.g. `49.2ft`): the scale then comes only from them, even along the
strip, with the readings placed where the tape starts and ends in the strip.
Without readings the scale from the 1 cm marks or tape width is only
approximate (the tape twists, and the marks can be misread).

### Drag and drop (Windows)

Drag the GoPro video onto `make_strip.bat`: it runs with default settings and
automatic line detection. Results go to a new folder next to the video called
`<video name>_mosaic`. A 60-second clip takes roughly 5 to 15 minutes on a laptop (4K is reduced to 1080p first; `--step 4` halves the time for 60 fps footage).

**Command line:**

```
python transect_strip.py GX010252.MP4
python transect_strip.py GX010252.MP4 --start 3 --end 70
python transect_strip.py GX010300.MP4 --line white --tape-start 0 --tape-end 30 \
       --torch --color --site "Jemeluk Bay" --depth 12 --transect T1
python transect_strip.py --help
```

### Outputs

| File | What it is |
|---|---|
| `*_strip_scaled.jpg` | Strip resampled to true metres (1000 px per metre by default), no text on it. **Use this one for scoring** (e.g. upload to ReefCloud). |
| `*_strip_labelled.jpg` | Same strip with the dive information header and a metre ruler. For reports and archives. |
| `*_strip.jpg` | Raw strip before scaling. |
| `*_preview.jpg` | Small labelled preview, to check the result quickly. |
| `*_info.json` | Dive information, settings used, line type, scale method and length. |
| `*_marks.csv` | Orange line: position of each mark in the raw strip and the gap to the previous one ([sample](docs/sample_marks.csv)). |
| `*_tape_width.csv` | White tape: apparent tape width and metres along the raw strip. |

Always open the preview. With the orange line, the ruler's whole metres should sit
on the black marks; very uneven mark spacing in the log means a mark was missed
or a dark spot was taken for a mark. With the white tape, compare the ruler with
the numbers printed on the tape; the log says whether the 1 cm graduations could
be read or only the tape width was used.

### Options

| Option | Default | When to change it |
|---|---|---|
| `--line auto` | auto | `orange` (line with black marks), `white` (measuring tape) or `auto`. |
| `--mark-spacing 1` | 1 | Distance between the black marks on the orange line (m). |
| `--tape-width 13` | 13 | Width of the white tape in mm. Only used where the graduations can't be read. |
| `--tape-start 0 --tape-end 30` | none | Tape readings (m) at the start and end of the strip. Fixes the total length and numbers the ruler. |
| `--torch` | off | Even out uneven torch lighting and dark corners. |
| `--color` | off | Remove the blue/green colour cast. |
| `--site --transect --depth --date --time --surveyor --notes` | empty | Dive information printed on the labelled image. Date and time default to the video's recording time. |
| `--utc-offset 8` | computer's time zone | GoPros store the recording time in UTC; this converts it to local time (8 = Bali). |
| `--start S --end S` | whole video | Cut the descent and turnaround (seconds). |
| `--band 0.12` | 0.12 | Height of the central band taken from each frame. Smaller = less lens warping but more sensitive to bad frames. Larger = smoother, blurrier. |
| `--step 2` | 2 | Use every 2nd frame. `1` = every frame (slower, a bit more precise). |
| `--width 0.6` | 1.0 | Keep only the middle 60% across the line (narrower belt, less edge warping). |
| `--crop 0.6` | 0.6 photos on white tape, else 1.0 | Use only the central part of each frame, along and across the line (least lens distortion). Grows only where photos are too far apart to meet. |
| `--scale-limit 0.25` | 0.25 | The metre scale may vary at most ±25% along the strip. Stops the "balloon" stretching. |
| `--scale-smooth 2` | 2 | Scale changes are spread over this many metres (the diver's height changes slowly). |
| `--straighten` | off | Experimental: move each photo sideways so the tape is straight. Made joins worse on real photos. |
| `--ppm 1000` | 1000 | Pixels per metre of the scaled strip. |
| `--blend feather` | sharp | `sharp`: each row comes mostly from the nearest frame, so tall corals appear once. `feather`: smooth blend of many frames, softer seams but ghost copies over tall corals. |
| `--match-zone 0.4` | 0.4 | Part of the frame (centre, fraction of height) used to measure the motion. Smaller follows the strip's own content better over rough reef; `1` = whole frame. |
| `--max-width 1920` | 1920 | 4K frames are reduced to this width first (3 to 4 times faster, less memory). `0` = full resolution. |
| `--k1 -0.03` | 0 | Extra lens straightening if straight edges still curve. Try small values. |
| `--line-contrast 8` | 12 orange, 18 white | Lower it if the line is not found (murky water, red light lost at depth). |
| `--no-line` | off | Videos without a line (straightening then uses image matching only, no scaling). |
| `--no-scale` | off | Skip the metre scaling. |
| `--no-labels` | off | Don't write the labelled copy. |
| `-o FOLDER` | next to video | Output folder. |

## Filming tips

- Keep the line in frame the whole time, near the centre, roughly along one side
  of the frame.
- Orange line: put a clearly visible black mark on the line every 1 m (a wider
  band of tape helps in murky water).
- White tape: keep the graduated face up and the tape flat and tight. Film close
  enough to see the centimetre ticks (they make the scale precise). Note the
  tape reading where you start and stop filming.
- Torch: keep it pointing the same way through the whole clip; the correction
  assumes the light pattern stays put in the frame.
- Swim slowly and steadily. Stops are fine; backing up is ignored.
- Start and stop recording over the line, not during the descent.
- A light line drifts: anchor both ends and add weights every 2 to 3 m.

## Avoiding repeated or ghost copies of corals

Objects that stand up from the bottom (coral heads, sponges, sea fans) move
across the frame faster than the sand around them: this is parallax. The strip
is aligned on the bottom, so these objects end up repeated, stretched or
ghosted. The script reduces it (motion measured in the central zone only,
jumps in the motion repaired, sharp blending by default, `--width 0.7` to drop
the frame edges where it is worst; on GX010269 this removed the breaks and the
repeated copies), but filming matters most:

- **Swim higher.** Parallax grows with relief divided by camera height. At 1 m
  above 40 cm corals it is severe; at 2 m it is half. 4K keeps enough detail.
- **Swim slowly and steadily**, without stopping and restarting, and keep the
  camera pointing straight down (no pitching forward or rolling).
- **Use the GoPro Linear lens**, not Wide or SuperView, so the edges are less
  stretched.
- **Keep the line under the camera centre**: the strip is built from there.

## Known limits

- Tested so far on one pool video and on synthetic videos (Linux). Real sea
  footage and Windows decoding still need testing.
- Objects with height (coral heads, walls) show some parallax smearing; the strip
  is accurate for the surface the line lies on.
- Distance before the first mark and after the last mark uses the nearest 1 m gap.
- Some PCs cannot decode GoPro H.265 (HEVC) video in OpenCV. The script then stops
  with a message. Workaround: re-export the clip as H.264 MP4 and run the script on
  that.
- The line detector knows an orange/red line and a white tape. Other colours
  need a code change.
- White tape scale from the tape width alone is approximate (about 5 to 10% in
  tests); use the tape readings or film close enough for the graduations.

## Testing without real footage

`tests/make_synthetic.py` makes a synthetic transect video with a known length
(uneven speed, heading wobble, a height step, optional torch and colour cast):

```
python tests/make_synthetic.py /tmp/orange.mp4 --line orange
python tests/make_synthetic.py /tmp/white.mp4 --line white --torch
python transect_strip.py /tmp/white.mp4 --torch --color
```

On these, the strip length came out within 0.3% of the true 7.36 m, for the
orange line (also with dark rocks beside the line, `--rocks`) and for the white
tape read from its graduations.

## Licence

MIT, see [LICENSE](LICENSE).
