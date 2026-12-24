# DepthSbS

Turns your whole Windows desktop into a side-by-side 3D picture. Windows, panels, text, photos and
video all get depth, so you train stereo depth vision while you use the PC as usual. Made for people
who free-view (merge two side-by-side pictures without glasses).

## Start

1. Download `DepthSbS.zip` from the Releases page and unzip it anywhere.
2. Double-click `DepthSbS.exe`. (Windows may warn about an unknown app: More info > Run anyway.)
3. Press **Learn parallel viewing** to learn free-viewing. Then press **Start 3D**.

Quit 3D with **Ctrl+Alt+C** (or the Pause key). Pause/resume with **Ctrl+Alt+B**.

Needs Windows 10 (version 2004 or newer) or Windows 11. Any graphics chip works (Intel, AMD or
NVIDIA); without a usable one the depth AI runs on the processor, slower.

## What it does by default

Auto training runs four modes in turn, 20 active minutes each (time away from the PC does not count):

| Mode | What you see |
|---|---|
| HEAVY | large depth: stretches how far you can merge |
| SPARSE | depth on edges only: your brain fills in the surfaces |
| AI EVERYWHERE | AI depth on the whole screen, text and windows too |
| FINE | tiny depth steps near the limit of what you can see |

**Ctrl+Alt+D** starts a STEREO DOTS block at any time (hidden shapes only stereo can see); press it
again to go back. Parallel view, no tilt, no view switching.

## Settings

Everything is in the DepthSbS window, each with a one-line explanation and a Reset button:

1. **Training plan**: which modes run, in which order, minutes per mode.
2. **View**: parallel or cross, switching between them every N minutes, tilt.
   Turning cross on offers a short cross-viewing lesson.
3. **Difficulty**: depth per mode, how depth rises with hours trained, stereo dots level.
4. **Display**: picture shape, frame rate cap, status text, typing lens.
5. **Keys**: every shortcut can be changed.
6. **Progress**: hours per day per mode, tilt maximum, export to CSV.

Progress test: with tilt on, **Ctrl+Alt+U** measures how far the two halves can be tilted against each
other before the picture splits.

Settings and training records are kept next to `DepthSbS.exe` (`settings.json`, `auto_state.json`),
so the whole folder can be moved or copied.

**Updating:** close both apps, then unzip the new version over the old folder and choose *Replace*. The zip
holds no settings or records, so yours stay.

## AudioSbS (the audio tool, `AudioSbS.exe` in the same folder)

Its main mode, ghost mode, turns the music your PC plays into "ghost" music: each ear hears only a soft hiss, and the song is
hidden in the difference between your ears, so only the brain's comparison of the two ears hears it.
The real song plays for 10 s at each new song and 3 s every 35-45 s, as a reference. Use earphones.

1. One-time setup: install [VB-CABLE](https://vb-audio.com/Cable/) (free), restart Windows, and set the
   Windows sound output to **CABLE Input**.
2. Open `AudioSbS.exe`, choose your earphones in the Sound tab, press **Start ghost mode**, play music.
3. Optional: the **Calibration test** finds your limits for the three stressors (about 12 minutes).

Three stressors rotate every 4 minutes: **Room** (the hiss in the two ears becomes partly independent),
**Place** (the tune moves between two positions), **Separation** (bass and melody sit on opposite sides).
Each gets one level harder per hour listened, up to your measured limit at level 8.
**Gap mode** (on by default): in Room and Separation the ghost stops briefly every 4-8 s, so
your brain learns to fill the break in. The **Gap test** finds the longest break you don't notice; gaps then grow slowly from there.
Run DepthSbS and AudioSbS one at a time on a weaker PC: both together can make the sound choppy.

## Build from source

Python 3.13 on Windows. Put the Depth Anything V2 Small ONNX file at `models\model.onnx`, then run
`build.bat`: it makes `dist\DepthSbS\` and `dist\DepthSbS.zip`. To run from source:
`python DepthSbS.py` (the window), `python run.py` (3D only) or `python AudioSbS.py` (the audio tool).

The depth model is Depth Anything V2 Small (Apache License 2.0, see `models\LICENSE.txt`).
