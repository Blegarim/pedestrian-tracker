# Pedestrian Tracker

Single-file Python prototype that drives a **ZED 2i** stereo camera for real-time object detection, tracking, and CSV logging. Supports both a static tripod rig and a moving ego-view (vehicle-mounted) rig.

## Quick start
```
pip install -r requirements.txt
pip install pyzed-5.2-cp314-cp314-win_amd64.whl
python pedestrian_tracker.py
```
Full driver + SDK + Python install steps are in [setup.md](setup.md).

## Repo layout
| Path | What's there |
| --- | --- |
| [pedestrian_tracker.py](pedestrian_tracker.py) | The whole app — capture loop, tracking, overlay, CSV logging. Tunables live at the top of the file. |
| [preprocess.py](preprocess.py) | Offline processing of recorded runs. |
| [requirements.txt](requirements.txt) | Pip dependencies (note: `pyzed` is **not** on PyPI — install the wheel separately). |
| [logs/](logs/) | Named runs: paired `NAME.csv` + `NAME.mp4` from `--save-video NAME`. CSVs tracked; videos gitignored. |
| [misc_logs/](misc_logs/) | Scratchpad for unlabelled runs — timestamped CSVs + videos. Whole dir gitignored. |

## Docs
- [CLAUDE.md](CLAUDE.md) — project conventions, CLI flags, pipeline overview, output routing rules.
- [setup.md](setup.md) — end-to-end install: NVIDIA driver → CUDA → ZED SDK → Python venv → `pyzed` wheel.
- [data_collection.md](data_collection.md) — how to run capture sessions on the two rigs.
- [preprocessing.md](preprocessing.md) — what `preprocess.py` does to recorded runs.

All Markdown docs in this repo are **living** — if you change a CLI flag, schema, or default, update the relevant doc in the same change.

## Contributing
Small project, informal workflow: fork or branch, open a PR against `main`. Please read [CLAUDE.md](CLAUDE.md) first for the conventions the code follows (SDK-side class filtering, tunables-at-top, try/finally cleanup, paired output naming).
