# NeuroVision (`neuro_brain.py`)

Procedural 3D WebGL2 brain visualization with cortical folds, cerebellum folia, brainstem, arteries, veins, and animated neural fibre signals. Outputs a self-contained HTML viewer (`brain.html`) and can export MP4 video via Playwright and FFmpeg.

> **Disclaimer:** The procedural anatomy is modelled for visual effect and is **not** a medical atlas.

## Features

- **Procedural 3D brain mesh** with primary/secondary sulci, Sylvian fissure, central sulcus, cerebellum folia, and brainstem (midbrain, pons, medulla)
- **Cerebral vasculature** including internal carotids, basilar artery, circle of Willis, middle/anterior/posterior cerebral arteries, superficial veins, and superior sagittal sinus
- **Neural network overlay** with bowed fibre tracts, hub nodes, and travelling signal pulses
- **Interactive WebGL2 viewer** with three visual modes (*Anatomy*, *Hologram*, *Vessels*), HDR bloom/ACES tone mapping, drag-to-orbit, scroll-to-zoom, *Cinematic tour*, and in-browser *Record*
- **External mesh support** for `.obj`, binary `.stl`, and FreeSurfer pial surfaces (`lh.pial` / `rh.pial`)
- **Automated MP4 export** using headless Chromium (Playwright) and FFmpeg

## Requirements

- Python 3.x with `numpy` and `scipy`
- A browser supporting WebGL2 (to view `brain.html`)
- For MP4 export (`--video`):
  - `playwright` + Chromium (`playwright install chromium`)
  - `ffmpeg` on `PATH`

## Setup

```bash
pip install numpy scipy
```

Optional (for `--video` export):

```bash
pip install playwright
playwright install chromium
```

## Usage

### Build and open the interactive viewer

```bash
python neuro_brain.py
```

### Higher surface resolution

```bash
python neuro_brain.py --quality high
```

### Export an MP4 video

```bash
python neuro_brain.py --video final.mp4 --size 1080x1920 --fps 30 --seconds 24
```

### Use an external MRI-derived brain mesh

```bash
python neuro_brain.py --mesh brain.obj
```

Supported formats: `.obj`, binary `.stl`, and FreeSurfer surface files. Vessels are skipped when `--mesh` is provided.

## CLI Options

| Option | Default | Description |
| --- | --- | --- |
| `--out` | `brain.html` | Output HTML viewer path |
| `--quality` | `medium` | Procedural mesh detail: `low`, `medium`, or `high` |
| `--nodes` | `750` | Number of neural network nodes |
| `--mesh` | — | Path to OBJ / binary STL / FreeSurfer surface (skips vessels) |
| `--video` | — | Export MP4 video to this path (requires Playwright + FFmpeg) |
| `--size` | `1080x1920` | Video resolution (`WxH`) |
| `--fps` | `30` | Video frame rate |
| `--seconds` | `16` | Video duration in seconds (mapped across one 24 s camera tour) |
| `--no-open` | `false` | Build the HTML without opening a browser tab |

## Controls in `brain.html`

- **Drag** to orbit, **scroll** to zoom
- **Anatomy / Hologram / Vessels** to switch rendering modes
- **Cinematic tour** to toggle the automatic 24-second camera loop
- **Record** to capture the 24-second tour directly from the browser using `MediaRecorder`
