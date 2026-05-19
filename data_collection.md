# Data Collection Plan — Pedestrian Trajectory Prediction

This document defines how raw tracking data is recorded and prepared for downstream
trajectory-prediction modeling (LSTM and friends). It is the **design** doc — the
recording layer described here is implemented in [pedestrian_tracker.py](pedestrian_tracker.py);
the preprocessing layer is planned but not yet written.

---

## 1. Goal

Collect clean, per-pedestrian trajectory data suitable for training a sequence model
that predicts short-horizon future positions from a window of past positions.

Downstream consumer (planned): seq2seq LSTM on 2D ground-plane coordinates.
This doc covers the data side only.

---

## 2. Design principle: flat now, slice later

**The recording layer logs one row per detection per frame, with no per-track
chunking.** All track-level structure (windowing, padding, train/val splits) is
recovered offline during preprocessing.

Rationale:
- Windowing decisions (obs/pred length, stride, FPS) will change repeatedly during
  experimentation. Baking them into the recorder means re-recording every time.
- A flat table is trivially recoverable into tracks via `df.groupby('person_id')`;
  the reverse (chunks → flat timeline) loses ordering information.
- Mirrors the format used by canonical pedestrian datasets (ETH, UCY, Stanford
  Drone), keeping us compatible with off-the-shelf baselines and metrics.

---

## 3. Recording layer (implemented)

**Outputs.** Output routing depends on whether the run is labelled:

- **Labelled runs** (`--save-video NAME`) drop the paired `logs/NAME.csv` + `logs/NAME.mp4` together — this is the canonical layout for data collection sessions.
- **Unlabelled runs** (no `--save-video NAME`) write timestamped defaults to `misc_logs/` (`misc_logs/pedestrian_log_*.csv` or `misc_logs/object_log_*.csv`, and `misc_logs/video_<timestamp>.mp4` if video was requested with no name). The whole `misc_logs/` directory is gitignored — treat it as a scratchpad for quick checks, **not** as a place to land trajectory data you intend to keep.

`--no-log` skips the CSV entirely — only useful for visual-only test runs and **not** for data collection sessions, since the trajectory data is the whole point. Both directories are auto-created on first run; an operator who passes `--save-video path/with/parent/dir` overrides the routing and the path is respected as-is.

### 3.1 Capture settings

| Setting | Value | Reason |
|---|---|---|
| Resolution | HD720 (1280×720) | Balance of speed/quality |
| Camera FPS | 30 | Full-rate detection for tracker stability |
| Depth mode | NEURAL | Best depth accuracy at this resolution |
| Coordinate system | Right-handed, Y-up, meters | Standard ZED convention |
| Camera pose | Selectable: `static` (default) or `moving` via `--camera-motion` | Static rig: tripod/desk, world frame = camera frame. Moving rig: vehicle ego-view, SDK estimates ego-motion so world frame is anchored at session start |
| Detection model | `MULTI_CLASS_BOX_FAST` | Lightweight, real-time |
| Tracking | Enabled (persistent IDs) | Required for trajectories |
| `prediction_timeout_s` | **3.0** | Default ~0.2s is too short; 3s catches typical occlusions (pole, parked car, brief overlap) without polluting the log with stale extrapolations |
| Log cadence | **No throttle — every detected frame is logged (~30 Hz)** | Downsampling is deferred to offline preprocessing (see §7) so we can experiment with different resample rates without re-recording |

> **Note on rates:** detection, tracking, and CSV writes all run at the full
> 30 FPS. The tracker needs frequent updates to maintain ID continuity through
> occlusions; the LSTM does not need that resolution, so preprocessing later
> resamples to a uniform 10 Hz grid before windowing.

### 3.2 Rig variants — static vs. moving

Two rigs are supported, selected at record time with `--camera-motion`:

| Rig | Toggle | What the logged `(x_m, y_m, z_m)` means |
|---|---|---|
| **Static** (default) | `--camera-motion static` | Position in the camera's own frame. Since the camera doesn't move, this also functions as a world frame for the session. |
| **Moving (ego-view)** | `--camera-motion moving` | Position in an SDK-maintained world frame anchored at the camera's pose at session start. The SDK estimates ego-motion each frame so a stationary point in the real world keeps the same `(x, z)` over time. |

Implications for downstream modeling:
- **Displacement-based features** (§6.4) are well-defined in both rigs: in either case, frame-to-frame `(Δx, Δz)` is the pedestrian's actual ground motion relative to the world, not relative to the camera. This is one reason we standardize on displacements rather than absolute coordinates.
- **Absolute positions** are interpretable as "scene location" only on the static rig. On the moving rig the absolute frame is arbitrary (depends on where you started recording).
- **Ego-motion failures** (slip, featureless view, sudden jolt) on the moving rig can register as a phantom pedestrian "teleport" even when the pedestrian didn't move. The teleport filter in §6.2 should treat moving-rig recordings with a more conservative speed gate, or be paired with an SDK-pose-confidence check.
- Mix rigs at your own risk. Treat each session's rig as fixed and tag it (filename prefix or sidecar) so preprocessing can branch.

### 3.3 CSV schema

Two modes, same idea. Tracking state is included so preprocessing can distinguish
measured positions from SDK-extrapolated ones.

**`pedestrian` mode** (`logs/NAME.csv` or `misc_logs/pedestrian_log_*.csv`):
```
frame, timestamp_ms, person_id, x_m, y_m, z_m, confidence, tracking_state
```

**`multi` mode** (`logs/NAME.csv` or `misc_logs/object_log_*.csv`):
```
frame, timestamp_ms, object_id, class, x_m, y_m, z_m, confidence, tracking_state
```

For trajectory modeling we will use **(x_m, z_m)** only — the ground plane.
`y_m` (height) is logged for completeness but discarded at preprocessing because
it is mostly noise for walking pedestrians and adds little to short-horizon
prediction.

### 3.4 Tracking states — what each row's position means

The `tracking_state` column reports the SDK's confidence in *that specific row's*
position. It is per-object, per-frame.

| State | Meaning | Position is | Expected frequency | Use for training? |
|---|---|---|---|---|
| `OK` | Detector saw the object on this frame and the tracker matched it to an existing ID | **Measured** from the depth map | ~95%+ in healthy data | Yes |
| `SEARCHING` | Tracker lost the detection this frame but is keeping the ID alive within `prediction_timeout_s`, predicting forward with internal motion model | **Extrapolated** by the SDK (degrades the longer it persists) | A few % (during occlusions) | Maybe — flag and decide per-track |
| `OFF` | Tracking inactive for this object — should not appear in our pipeline | n/a | ~0 (indicates misconfiguration) | No |
| `TERMINATE` | Final row of a track that has ended | n/a | ~0 (usually the object just disappears from `object_list`) | No |

Practical rule for preprocessing: compute the `OK` fraction per track. A track
that is mostly `OK` is gold. A track that is >30–40% `SEARCHING` is probably
occluded garbage and should be dropped (or split at the SEARCHING runs).

---

## 4. ID switches and occlusion handling

ZED's internal tracker is **motion-based** (Kalman / IoU style), not
appearance-based. Consequences:

- Short occlusions (person briefly behind a pole) → resolved by the
  `prediction_timeout_s` bump; same ID is preserved when the detector
  reacquires.
- Long occlusions, direction changes during occlusion, or visually similar
  people swapping positions → tracker emits a **new ID** for what is actually
  the same person. This is the ID-switch problem.

**Decision**: we do **not** attempt real-time re-identification.

- Recording stays simple: log the raw IDs the SDK produces.
- Re-association is deferred to the offline preprocessing stage where we have
  full hindsight, no latency constraint, and the option to throw out ambiguous
  cases entirely.

This keeps the live loop fast and the recording layer free of modeling logic.

---

## 5. Recording protocol — how to actually capture good data

These are operational guidelines, not code:

1. **Camera placement**:
   - *Static rig*: stationary on a desk/tripod, elevated enough to see feet
     (depth measurements are noisier when bodies are heavily foreshortened).
     Run with `--camera-motion static` (default).
   - *Moving rig (ego-view)*: rigidly mounted to the vehicle (windshield or
     dash mount), level with the road, lens unobstructed. Run with
     `--camera-motion moving`. Avoid recordings that start while the vehicle
     is already accelerating — the SDK pose initializes more reliably from
     stationary, then tracks ego-motion from there.
2. **Match the toggle to the rig**: getting `--camera-motion` wrong silently
   corrupts coordinates. A moving rig left in `static` produces world-frame
   coordinates that drift with the vehicle; a static rig set to `moving`
   accumulates pose-estimation noise into otherwise clean data. Default is
   `static` precisely so the more common case can't be misconfigured upward.
3. **Scene variety**: vary lighting, time of day, and crowd density across
   sessions. A model trained on one lighting condition won't generalize.
4. **Session length**: aim for sessions long enough that each pedestrian has a
   reasonable chance of traversing the visible region — typically 30 s to a
   few minutes per session.
5. **Multiple sessions, not one long one**: easier to label, easier to discard
   a bad one, easier to split train/val.
6. **Confidence**: keep `--confidence` at the default (50) during recording.
   Tightening this is a preprocessing decision.
7. **Mode**: use `pedestrian` mode unless explicitly capturing multi-class
   scenes. The CSV schema is simpler and there is no SDK-side filter overhead.
8. **Sanity check after each recording**: open the CSV and confirm
   (a) row count is roughly `duration_s × num_pedestrians_avg × 2.5`,
   (b) `tracking_state` is mostly `OK`,
   (c) IDs don't churn excessively (lots of short tracks = bad capture).
9. **Video sidecar (optional)**: for sessions you might want to revisit
   qualitatively, pass `--save-video NAME` — the resulting `logs/NAME.mp4`
   lets you replay detections frame-by-frame next to `logs/NAME.csv`. The
   video is annotated (bbox + ID + depth), so it's also useful for catching
   ID-swap patterns by eye before preprocessing. Naming the run is also what
   pins it under `logs/` instead of the gitignored `misc_logs/` scratchpad.

---

## 6. Preprocessing pipeline (planned, not yet implemented)

The preprocessing stage transforms a flat CSV into a set of fixed-length
trajectory windows ready for model training. Rough order of operations:

### 6.1 Load and group
- Read the CSV with pandas.
- Group by `person_id`, sort each group by `frame`.
- Resulting structure: dict of `{person_id → DataFrame of that track}`.

### 6.2 Per-track sanity filters
Drop a track entirely if **any** of:
- Total length < (`obs_len` + `pred_len`) frames — too short to form even one
  training sample.
- Fraction of `SEARCHING` rows > threshold (start at 0.3).
- Median confidence < threshold (start at 60).
- Position contains a "teleport" — frame-to-frame jump implying speed > some
  threshold (e.g. > 4 m/s for a pedestrian). Usually indicates an ID swap that
  the SDK papered over.

### 6.3 Optional: cross-track re-association
For tracks that fail the length filter but ended near another track's start
within a short time gap, attempt to stitch them:
- Compute predicted position of the dead track at the moment the new track
  started (using last known velocity).
- If within a gating radius (e.g. 1.0 m + 0.5 m × Δt), merge IDs.
- Start with the simplest motion-only version. Appearance-based ReID is a
  later upgrade and probably unnecessary for this prototype.

### 6.4 Coordinate handling
- Drop `y_m`. Keep `(x_m, z_m)` only.
- Convert absolute positions to **frame-to-frame displacements** for the model
  input: `(Δx, Δz)`. LSTMs train more stably on velocities than absolute
  coordinates, and the model becomes invariant to scene location.
- Keep the absolute starting position separately so predictions can be
  re-projected into the world frame for visualization.

### 6.5 Sequence generation
- Slide a window of `(obs_len + pred_len)` frames over each surviving track
  with stride `s`.
- Each window becomes one training sample:
  - Input: first `obs_len` displacements
  - Target: next `pred_len` displacements
- Default starting values (to be tuned): `obs_len = 16`, `pred_len = 24`,
  `stride = 1`. At 10 Hz this corresponds to 1.6 s of observation predicting
  2.4 s of future.

### 6.6 Output artifact
A single `.npz` (or `.pt`) tensor file containing:
- `X` of shape `(N, obs_len, 2)`
- `Y` of shape `(N, pred_len, 2)`
- `meta`: starting position, source CSV, track ID, start frame — useful for
  debugging and for re-projecting predictions back into world coordinates.

This artifact is the contract between data collection and modeling. The model
side never touches the raw CSVs.

---

## 7. Open decisions

These shape preprocessing and modeling; not yet locked:

| Decision | Status | Notes |
|---|---|---|
| Log cadence | **Original 30hz** | Dropped. Downsampling is done once during preprocessing, logging instead saves every thing |
| Coordinates | **Decided: 2D (x, z)** | Drop height |
| Prediction horizon | **Open** | Common choices: 1 s, 2 s, 4.8 s. Affects `pred_len` |
| `obs_len`, `pred_len`, `stride` | **Open** | Defaults proposed in 6.5 |
| Use case | **Open** | Visualization-only vs. downstream signal (collision warning, intent) — affects whether we need uncertainty estimates |
| ReID upgrade | **Open** | Default no; revisit only if offline re-association leaves too few clean tracks |

---

## 8. Future modeling (preview — out of scope here)

Once we have a clean `(X, Y)` tensor file, the modeling roadmap is roughly:

1. **Baseline first**: Kalman filter / constant-velocity predictor on the same
   windows. This is the bar a learned model must clear, and it is essentially
   free. Many published LSTMs do not actually beat this at short horizons.
2. **Vanilla LSTM seq2seq**: small (1–2 layers, ~64 hidden), encoder on
   `obs_len` past displacements, decoder rolling out `pred_len` future
   displacements. Trained offline in PyTorch.
3. **Real-time integration**: maintain a per-ID ring buffer in
   [pedestrian_tracker.py](pedestrian_tracker.py); when it fills, run a forward
   pass and overlay the predicted path on the OpenCV frame. Sub-millisecond
   inference for a small model on CPU — fits into the existing loop without a
   second thread.
4. **Evaluation**: ADE (average displacement error) and FDE (final displacement
   error) on a held-out clip, compared against the baseline.
5. **Optional later upgrades** (only if justified by evaluation gaps):
   - Social-LSTM / Social-GAN to model pedestrian–pedestrian interactions.
   - Appearance-based ReID for real-time inference if ID switches degrade
     deployed prediction quality.
   - Uncertainty estimates (variational / ensemble) if a downstream consumer
     needs them.

The principle for all of the above is **measure before complicating**. Every
upgrade has to beat the previous step on the held-out set, or it does not
belong in the pipeline.
