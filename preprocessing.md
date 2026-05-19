# Offline Preprocessing Plan — Flat CSV → Training Tensors

Companion document to [data_collection.md](data_collection.md). That doc explains
**what** the recording layer produces and **why** preprocessing is deferred to a
separate offline stage. This doc is the **how** — a step-by-step plan for the
preprocessing script that turns recorded CSVs into a tensor file ready for
trajectory-model training.

The script does not exist yet. This is the design.

---

## 1. What we're starting with, what we're producing

### Input
One or more CSV files written by [pedestrian_tracker.py](pedestrian_tracker.py),
in either `pedestrian` or `multi` mode (see schemas in
[data_collection.md §3.3](data_collection.md#L74-L87)). Each row is one
detection of one object on one frame. Rows are flat: no per-track structure,
no windowing, no padding.

### Output
A single `.npz` file containing fixed-length trajectory windows ready for
training a sequence model:

| Array | Shape | Meaning |
|---|---|---|
| `X` | `(N, obs_len, 2)` | Past displacements `(Δx, Δz)` for each window |
| `Y` | `(N, pred_len, 2)` | Future displacements `(Δx, Δz)` to predict |
| `meta` | `(N,)` structured | Per-window provenance: source file, track id, start frame, start position, rig |

Plus a sidecar `report.json` summarizing how many rows came in, how many tracks
survived each filter, and how many windows came out.

This artifact is the contract between recording and modeling, per
[data_collection.md §6.6](data_collection.md#L223-L231). The model code never
touches the raw CSV.

---

## 2. Suggested module layout

A single new file, `preprocess.py`, callable from the command line:

```
python preprocess.py logs/*.csv misc_logs/pedestrian_log_*.csv \
                     --out dataset.npz \
                     --obs-len 16 --pred-len 24 --stride 1 \
                     --rig static
```

Recording writes labelled runs to `logs/NAME.csv` and unlabelled runs to
`misc_logs/pedestrian_log_*.csv` / `misc_logs/object_log_*.csv` (see
[data_collection.md §3](data_collection.md#L36-L42)). The preprocessor takes any
mix of CSVs and treats each input file as its own session for ID disambiguation,
so the choice of glob just controls which sessions enter the dataset.

Internal structure: each stage below is a **pure function** that takes a
DataFrame (or dict of DataFrames) and returns one. This makes every stage
independently unit-testable and lets you skip/swap stages from a notebook
without rewriting the script.

```
load_and_group(paths)              -> dict[track_id, DataFrame]
filter_tracks(tracks, cfg)         -> dict[track_id, DataFrame], drop_report
reassociate(tracks, cfg)           -> dict[track_id, DataFrame]   # optional
to_displacements(tracks, cfg)      -> dict[track_id, DataFrame]
make_windows(tracks, cfg)          -> X, Y, meta
write_artifact(X, Y, meta, out)    -> None
```

A `Config` dataclass holds all the thresholds in one place so they end up in
the report alongside the data.

---

## 3. Stage 1 — Load and group

Maps to [data_collection.md §6.1](data_collection.md#L181-L184).

### What it does
1. Read each CSV with pandas.
2. Normalize the schema across `pedestrian` and `multi` modes.
3. Group into per-track DataFrames sorted by frame.

### Steps in detail

**Read.** `pd.read_csv` for each path. Add two columns:
- `source_file`: the filename (basename, no path). Lets you trace any window
  back to the recording it came from.
- `session_id`: a short integer per file. Used in the next step to keep track
  IDs unique across files.

**Normalize the schema.** The two CSV modes differ:
- `pedestrian` mode has `person_id` and no `class` column.
- `multi` mode has `object_id` and a `class` column.

Rename both id columns to `track_id`. For multi-mode files, filter to
`class == "PERSON"` here — the rest of the pipeline is class-agnostic. (If you
later want to model vehicles, this is the single line to change.)

**Globally unique track IDs.** Track IDs are unique only within a single
recording session. Across sessions they collide. Before grouping, build a new
composite ID:

```
track_uid = f"{session_id:03d}_{track_id}"
```

This is the key everything downstream groups by.

**Group and sort.**
```python
tracks = {
    uid: g.sort_values("frame").reset_index(drop=True)
    for uid, g in df.groupby("track_uid")
}
```

### Output
A dict `{track_uid: DataFrame}`. Each DataFrame has the columns:
`frame, timestamp_ms, track_uid, x_m, y_m, z_m, confidence, tracking_state,
source_file, session_id`.

---

## 4. Stage 2 — Per-track sanity filters

Maps to [data_collection.md §6.2](data_collection.md#L186-L194). This is the
most important stage — most of the data quality comes from here.

### What it does
Drops tracks that can't form a valid training sample, or that are likely
corrupted by ID switches, occlusions, or low-confidence detections.

### The four filters

For each track, compute the four statistics below, then drop the track if **any**
fail. Record *which* check failed so the final report shows where you're losing
data.

| Check | Default threshold | Rationale |
|---|---|---|
| Length | `len(track) >= obs_len + pred_len` | Can't form even one window otherwise. With defaults `16 + 24 = 40` rows minimum. At 10 Hz that's 4 seconds of presence. |
| `OK` fraction | `(state == "OK").mean() >= 0.7` | SDK extrapolated positions are not measurements. Per [§3.4](data_collection.md#L94-L110), >30% SEARCHING means the object was occluded most of the time. |
| Median confidence | `confidence.median() >= 60` | Recording uses 50 as the floor ([§5.6](data_collection.md#L160-L161)); preprocessing tightens. Low-confidence tracks are often duplicate/spurious detections. |
| Teleport | `max frame-to-frame speed < 4 m/s` (static) or `< 3 m/s` (moving) | Walking is ~1.3 m/s. Jumps above this are almost always ID-swaps or ego-motion glitches on the moving rig ([§3.2](data_collection.md#L71-L72)). |

Speed is computed from consecutive rows:

```python
dt = np.diff(track.timestamp_ms.values) / 1000.0
dxz = np.diff(track[["x_m", "z_m"]].values, axis=0)
speed = np.linalg.norm(dxz, axis=1) / dt
```

### Two design calls to lock in

**1. Teleport → drop the whole track, or split at the jump?**
Splitting saves more data: a track with one bad jump becomes two clean
sub-tracks. Dropping is simpler and safer. **Start with drop.** Revisit only
if the final window count is too low.

**2. SEARCHING rows → keep or strip?**
They are extrapolated, not measured. Cleanest is to *strip them out before
windowing* and require each window to come from a contiguous run of `OK`
rows. This avoids training on fictional positions. The cost is a few more
dropped windows when SEARCHING gaps split a track.

### Output
A filtered `dict[track_uid, DataFrame]` plus a drop-reason counter that
becomes part of the report:

```python
drop_report = {
    "too_short": 12,
    "low_ok_fraction": 5,
    "low_confidence": 3,
    "teleport": 2,
    "kept": 47,
}
```

---

## 5. Stage 3 — Optional cross-track re-association

Maps to [data_collection.md §6.3](data_collection.md#L196-L203).

### What it does
Stitches together two tracks that are probably the same person — the SDK
emitted a new ID after a long occlusion or ambiguous frame.

### Skip on the first pass
Get the pipeline end-to-end before adding this. Re-association adds
complexity and a new failure mode (wrong merges). Only build it if the post-
filter window count is too low to train on.

### If you do build it

The motion-only version, no appearance features:

1. Identify candidate pairs: tracks where track A's last frame and track B's
   first frame are within `Δt < 2.0 s`.
2. Predict where track A would be at track B's start, using A's last
   estimated velocity (mean over its last 3 frames).
3. Compute the gating radius: `r = 1.0 + 0.5 * Δt` meters. Allows for natural
   speed variation during the gap.
4. If `‖predicted_A − first_B‖ < r`, merge: relabel all of B's `track_uid` to
   A's, concatenate, re-sort by frame.

Greedy resolution: process candidate pairs in order of increasing Δt and
distance. Each B can only be merged into one A.

### Output
Same shape as input. The merged tracks are now longer and may pass filters
they previously failed — so it can make sense to re-run Stage 2's length
filter after this stage.

---

## 6. Stage 4 — Coordinate handling

Maps to [data_collection.md §6.4](data_collection.md#L205-L211).

### What it does
Drops the height column, resamples to a uniform time grid, and converts
absolute positions into frame-to-frame displacements.

### Why displacements
- LSTMs train more stably on small, zero-centered values than on absolute
  meter coordinates.
- The model becomes invariant to scene location: a walk through the middle of
  the room and a walk through the corner produce the same displacement
  sequence.
- Per [§3.2](data_collection.md#L59-L72), displacements are well-defined on
  both static and moving rigs. Absolute positions are only meaningful on
  static rigs.

### Steps in detail

**1. Drop `y_m`.** Trajectory modeling is on the ground plane.

**2. Resample to a uniform 10 Hz grid.**
Recording is not throttled — every detection is logged (~30 Hz, see
[§3.1](data_collection.md#L52)). Frame timestamps still drift slightly relative
to a real clock, so before differencing we resample to a fixed cadence so every
consecutive pair is exactly 0.1 s apart:

```python
t0 = track.timestamp_ms.iloc[0]
t1 = track.timestamp_ms.iloc[-1]
grid_ms = np.arange(t0, t1, 100)            # 0.1 s = 100 ms
x_interp = np.interp(grid_ms, track.timestamp_ms, track.x_m)
z_interp = np.interp(grid_ms, track.timestamp_ms, track.z_m)
```

Linear interpolation is fine — at walking speed (~1.3 m/s) and 0.1 s steps,
the residual nonlinearity is well below detector noise.

**3. Compute displacements.**
```python
dx = np.diff(x_interp)
dz = np.diff(z_interp)
displacements = np.stack([dx, dz], axis=1)  # shape (T-1, 2)
```

**4. Stash the anchor.** Keep the first absolute `(x_interp[0], z_interp[0])`
for the window's `meta`. Predictions can be cumulatively summed back to
absolute coordinates for visualization.

**5. Tag the rig.** Add a `rig` column (`static` or `moving`) so the
windowing stage can stamp it into `meta` and the modeling side can split or
weight by rig if it wants.

### Output
Per-track arrays: `displacements` (T-1, 2), `start_xz` (2,), `rig` (string),
and a parallel `frame` array for traceability.

---

## 7. Stage 5 — Sequence generation

Maps to [data_collection.md §6.5](data_collection.md#L213-L221).

### What it does
Slides a fixed-length window over each surviving track and emits one training
sample per window position.

### The window

```
|<------ obs_len ------>|<------ pred_len ------>|
[ Δ_0, Δ_1, ..., Δ_7  ][ Δ_8, Δ_9, ..., Δ_19   ]
        input X                  target Y
```

At the defaults (`obs_len=16`, `pred_len=24`, 10 Hz):
- Input: 1.6 seconds of observed motion.
- Target: 2.4 seconds of future motion.

### Steps in detail

For each track with displacement sequence of length `L`:

```python
window_len = obs_len + pred_len
for i in range(0, L - window_len + 1, stride):
    X_i = displacements[i           : i + obs_len           ]   # (obs_len, 2)
    Y_i = displacements[i + obs_len : i + obs_len + pred_len]   # (pred_len, 2)
    # meta_i below
```

**Stride.** Default `stride=1` maximizes overlap and yields the most windows.
This is fine for training a single model. If you later want a disjoint
held-out validation set from the same recordings, use `stride=window_len`
for the val split to avoid leakage.

**Per-window metadata.** Each window carries enough provenance to debug it:

```python
meta_i = {
    "source_file": track.source_file.iloc[0],
    "track_uid":   track_uid,
    "start_frame": int(track.frame[i]),
    "start_x":     float(start_xz[0] + dx[:i].sum()),   # absolute at window start
    "start_z":     float(start_xz[1] + dz[:i].sum()),
    "rig":         track.rig.iloc[0],
}
```

Note that `start_xz` for the *window* is the absolute position at displacement
index `i`, not at the track's start. You need this to re-project predictions
back into world coordinates for visualization.

### Output
Three arrays:
- `X`: shape `(N, obs_len, 2)`, dtype `float32`.
- `Y`: shape `(N, pred_len, 2)`, dtype `float32`.
- `meta`: length `N`, either a numpy structured array or a list of dicts
  later serialized as JSON.

---

## 8. Stage 6 — Write the artifact

Maps to [data_collection.md §6.6](data_collection.md#L223-L231).

### The .npz file
```python
np.savez(
    out_path,
    X=X.astype(np.float32),
    Y=Y.astype(np.float32),
    meta=meta_array,
)
```

A `.pt` (torch) file is also fine if the modeling side is PyTorch-only;
`.npz` is more portable.

### The sidecar report

A `report.json` next to the `.npz`:

```json
{
  "config": {
    "obs_len": 16,
    "pred_len": 24,
    "stride": 1,
    "ok_fraction_min": 0.7,
    "confidence_min": 60,
    "speed_max_mps": 4.0
  },
  "input": {
    "files": ["baton.csv", "freewalk.csv", "pedestrian_log_2026-05-14_15-22.csv", "..."],
    "rows_total": 12483,
    "tracks_raw": 69
  },
  "filters": {
    "too_short": 12,
    "low_ok_fraction": 5,
    "low_confidence": 3,
    "teleport": 2,
    "kept": 47
  },
  "output": {
    "windows_total": 1184,
    "by_rig": {"static": 982, "moving": 202}
  }
}
```

This report is what tells you whether the recording protocol from
[§5](data_collection.md#L135-L172) is producing usable data, or whether you
need to recapture sessions.

---

## 9. Sanity checks before you train

Three quick visual checks. Build these as notebook cells; they take minutes
and catch silent bugs that the script wouldn't otherwise surface.

### 9.1 Plot raw vs. filtered tracks
Pick 10 random `track_uid`s, plot their `(x_m, z_m)` paths on one canvas
before and after Stage 2. Look for:
- Sudden corners or kinks that the teleport filter missed.
- Tracks that look like two people superimposed (the smoking gun of an
  ID swap).

### 9.2 Histogram of per-window total displacement
Sum `‖Δ‖` over each window's `obs_len + pred_len` steps. The histogram
should be roughly unimodal around `1.3 m/s × 8 s ≈ 10 m`. Flag:
- The near-zero tail: someone standing still. Low training signal — consider
  filtering windows where total displacement is below ~0.5 m.
- The far-right tail: probably a teleport that slipped past the per-frame
  speed filter.

### 9.3 Re-projection sanity
Take a few `X` samples, cumulative-sum back to absolute coordinates starting
from `meta.start_x, start_z`, and overlay them on a frame from the source
video. They should land on the actual walked path. If they're rotated or
mirrored, an axis got swapped somewhere in Stage 4.

---

## 10. Knobs and where they live

Per [data_collection.md §7](data_collection.md#L235-L247), several values are
not yet locked. Expose them as CLI flags so you can sweep without editing
code:

| Flag | Default | What it controls |
|---|---|---|
| `--obs-len` | 16 | Past frames per window |
| `--pred-len` | 24 | Future frames per window |
| `--stride` | 1 | Window stride |
| `--ok-frac-min` | 0.7 | Min `OK` fraction to keep a track |
| `--conf-min` | 60 | Min median confidence to keep a track |
| `--speed-max` | 4.0 | Teleport gate (m/s); script auto-tightens to 3.0 on moving rigs |
| `--reassociate` | off | Run Stage 3 |
| `--rig` | from filename tag, else `static` | Which rig produced the input |
| `--out` | `dataset.npz` | Output path |

All knob values land in `report.json` so any artifact is reproducible.

---

## 11. Open questions to resolve before locking the script

- **Per-session vs. per-recording grouping.** If a single physical "session"
  spans multiple CSV files (e.g. you restarted recording), do you want IDs
  unified across them? Probably not for v1 — too easy to merge two unrelated
  people.
- **Train/val split.** Done by the modeling side or by this script? Doing it
  here (and writing two `.npz` files) makes the split reproducible. Doing it
  in the model code is more flexible. Default: do it here, split *by session*
  not by window, to avoid the same person appearing in both sets.
- **Should the script support both rigs in one call?** Yes — tag each window
  with `rig` and let downstream decide whether to mix. The script itself
  doesn't need to refuse.
