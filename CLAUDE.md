# Pedestrian Tracker

Single-file prototype that drives a **ZED 2i** stereo camera for real-time object detection, tracking, and CSV logging.

## Stack
- Python (Windows, venv at [venv/](venv/))
- ZED SDK via `pyzed.sl` — depth + tracking + built-in MULTI_CLASS_BOX_FAST detector
- OpenCV for display / overlay
- Standard lib `csv` for logs

## Setup
PyPI deps are pinned in [requirements.txt](requirements.txt):
```
pip install -r requirements.txt
```
`pyzed` is **not** on PyPI — install it from the wheel that ships with the matching ZED SDK release (e.g. `pip install pyzed-5.2-cp314-cp314-win_amd64.whl` for SDK 5.2 on Python 3.14 / Windows x64). The wheel must match both your SDK version and the active Python ABI.

## Entry point
[pedestrian_tracker.py](pedestrian_tracker.py) is the whole app. Run:

```
python pedestrian_tracker.py [--mode {pedestrian,multi}]
                             [--classes PERSON VEHICLE ...]
                             [--confidence 0-100] [--no-display]
                             [--camera-motion {static,moving}]
                             [--save-video [NAME]] [--no-log]
```

`--save-video [NAME]` records the annotated feed to `NAME.mp4` (or `video_<timestamp>.mp4` if NAME is omitted) and, when NAME is given, pins the CSV log to `NAME.csv` so the pair share a base name. `--no-log` skips the CSV entirely — useful for visual-only test runs.

## Data collection setups
Two rigs are planned for this project:
- **Static** — ZED 2i on a tripod/desk, surveying a fixed area. SDK pose is pinned (`set_as_static = True`) so object coords are reported in the camera's own frame. This is the default.
- **Moving (ego-view)** — ZED 2i mounted on a vehicle, recording from the driver's perspective. SDK estimates ego-motion so object coords stay in a consistent world frame across frames.

Toggle via `--camera-motion {static,moving}`; default is `static` to avoid silently treating a tripod run as a moving rig.

## Pipeline
ZED grab → SDK-side class filter → persistent-ID tracking → OpenCV bbox overlay (per-class color) → timestamped CSV (`pedestrian_log_*.csv` or `object_log_*.csv`).

## Conventions baked into the code
- Tunables (resolution, FPS, model, default mode, camera motion, class colors) live at the top of [pedestrian_tracker.py](pedestrian_tracker.py#L32-L73) — no magic numbers in the loop.
- Camera motion is selectable: `static` (default) pins the SDK pose; `moving` lets the SDK track ego-motion. See [enable_tracking](pedestrian_tracker.py#L114).
- Class filtering happens SDK-side via `object_class_filter`, not in a Python `if` per frame.
- CSV schema differs between `pedestrian` and `multi` modes — see [run_tracker](pedestrian_tracker.py#L207-L211).
- Cleanup (camera close, log flush, window destroy) must always run — wrapped in `try/finally`.

## Valid classes
`PERSON, VEHICLE, BAG, ANIMAL, ELECTRONICS, FRUIT_VEGETABLE, SPORT`

## Doc policy — keep these living
This file and every other Markdown doc in the repo ([data_collection.md](data_collection.md), [preprocessing.md](preprocessing.md), and any future ones) are **living documents, not pinned snapshots**. Any non-trivial change to the project — new CLI flag, schema change, renamed function, retuned default, shifted line numbers in a referenced range, a new file in the pipeline — must be reflected in the relevant doc(s) in the same change. Stale docs are bugs.

The same mentality applies to every other Markdown file: if you touch the design or the script, update the doc that describes it. When in doubt, edit aggressively — a doc that lies is worse than one that is incomplete.
