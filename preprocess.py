"""
Offline preprocessing: flat CSV logs → fixed-length trajectory windows (.npz).

Pipeline (one pure function per stage, see preprocessing.md):
    load_and_group → filter_tracks → to_displacements → make_windows → write_artifact

Usage:
    python preprocess.py logs/pedestrian_log_*.csv --out dataset.npz \
                         --obs-len 16 --pred-len 24 --stride 1 --rig static

The artifact is the contract between recording and modeling; model code never
touches the raw CSV.
"""

import argparse
import glob
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd


# --- Config -----------------------------------------------------------------
# All thresholds live here so they end up in report.json alongside the data.

@dataclass
class Config:
    obs_len: int = 16
    pred_len: int = 24
    stride: int = 1
    ok_frac_min: float = 0.7
    confidence_min: float = 60.0
    speed_max_static: float = 4.0
    speed_max_moving: float = 3.0
    resample_hz: float = 10.0
    max_gap_ms: int = 1000         # Largest tolerated gap between OK rows before np.interp would fabricate.
    rig: str = "static"            # "static" or "moving"
    out_path: str = "dataset.npz"

    @property
    def window_len(self) -> int:
        return self.obs_len + self.pred_len

    @property
    def speed_max(self) -> float:
        return self.speed_max_moving if self.rig == "moving" else self.speed_max_static

    @property
    def step_ms(self) -> int:
        return int(round(1000.0 / self.resample_hz))


# --- Stage 1: load and group ------------------------------------------------

def load_and_group(paths: list[str], cfg: Config) -> tuple[dict[str, pd.DataFrame], dict]:
    """Read CSV files, normalize the schema across modes, group by track.

    Handles both CSV schemas:
      pedestrian: frame, timestamp_ms, person_id,            x_m, y_m, z_m, confidence, tracking_state
      multi:      frame, timestamp_ms, object_id, class,     x_m, y_m, z_m, confidence[, tracking_state]

    Multi-mode rows are filtered to class == "PERSON" here — the rest of the
    pipeline is class-agnostic. To model another class later, change this line.

    Track IDs are unique only within a single recording session; cross-file
    collision is resolved by a composite ``track_uid = f"{session:03d}_{id}"``.

    Returns: (tracks dict keyed by track_uid, stats dict for the report).
    """
    frames: list[pd.DataFrame] = []
    rows_total = 0

    for session_id, path in enumerate(paths):
        df = pd.read_csv(path)
        rows_total += len(df)

        # Normalize the id column to `track_id`.
        if "person_id" in df.columns:
            df = df.rename(columns={"person_id": "track_id"})
        elif "object_id" in df.columns:
            df = df.rename(columns={"object_id": "track_id"})
        else:
            raise ValueError(f"{path}: no person_id or object_id column found")

        # Restrict to people. Multi-mode files have a class column;
        # pedestrian-mode files are person-only by construction.
        if "class" in df.columns:
            df = df[df["class"] == "PERSON"].copy()

        # Older multi-mode CSVs (pre-tracking_state) — treat all rows as OK.
        if "tracking_state" not in df.columns:
            df["tracking_state"] = "OK"

        df["source_file"] = Path(path).name
        df["session_id"] = session_id
        df["track_uid"] = (df["session_id"].map("{:03d}".format)
                           + "_" + df["track_id"].astype(str))
        frames.append(df)

    if not frames:
        raise ValueError("No input files matched.")

    full = pd.concat(frames, ignore_index=True)
    tracks = {
        uid: g.sort_values("frame").reset_index(drop=True)
        for uid, g in full.groupby("track_uid")
    }
    stats = {
        "files": [Path(p).name for p in paths],
        "rows_total": int(rows_total),
        "tracks_raw": len(tracks),
    }
    return tracks, stats


# --- Stage 2: per-track sanity filters --------------------------------------

def filter_tracks(tracks: dict[str, pd.DataFrame],
                  cfg: Config) -> tuple[dict[str, pd.DataFrame], dict]:
    """Drop tracks that can't form a valid sample or look corrupted.

    The four filters (all evaluated; drop if any fail; first-failing reason
    counted in the report):

      1. length      ≥ obs_len + pred_len
      2. OK fraction ≥ cfg.ok_frac_min      (extrapolated rows are not data)
      3. median conf ≥ cfg.confidence_min   (low-conf tracks are often spurious)
      4. max speed   < cfg.speed_max        (jumps = ID-swap or ego-motion glitch)

    SEARCHING rows are stripped *after* the OK-fraction check (they should
    influence whether we trust the track, but never end up in a training
    window — see preprocessing.md §4).
    """
    kept: dict[str, pd.DataFrame] = {}
    report = {"too_short": 0, "low_ok_fraction": 0,
              "low_confidence": 0, "teleport": 0, "long_gap": 0, "kept": 0}

    for uid, t in tracks.items():
        if len(t) < cfg.window_len:
            report["too_short"] += 1
            continue

        ok_frac = (t["tracking_state"] == "OK").mean()
        if ok_frac < cfg.ok_frac_min:
            report["low_ok_fraction"] += 1
            continue

        if t["confidence"].median() < cfg.confidence_min:
            report["low_confidence"] += 1
            continue

        # Teleport check on the raw (pre-strip) trajectory — ID swaps show up
        # as a single huge jump that we want to catch before throwing away
        # SEARCHING rows masks it.
        dt = np.diff(t["timestamp_ms"].to_numpy()) / 1000.0
        dxz = np.diff(t[["x_m", "z_m"]].to_numpy(), axis=0)
        # Guard against zero dt (duplicate timestamps); treat as no movement.
        with np.errstate(divide="ignore", invalid="ignore"):
            speed = np.where(dt > 0, np.linalg.norm(dxz, axis=1) / dt, 0.0)
        if speed.size and speed.max() > cfg.speed_max:
            report["teleport"] += 1
            continue

        # Strip SEARCHING rows. Re-check length after the strip; very rare,
        # but a track at the OK-frac boundary can fall under window_len here.
        t_ok = t[t["tracking_state"] == "OK"].reset_index(drop=True)
        if len(t_ok) < cfg.window_len:
            report["too_short"] += 1
            continue

        # SEARCHING rows are gone; any remaining gap is the SDK losing the track
        # entirely. np.interp at the next stage would draw a straight line across
        # that hole — synthetic trajectory the model has no business learning.
        gap_ms = np.diff(t_ok["timestamp_ms"].to_numpy()).max()
        if gap_ms > cfg.max_gap_ms:
            report["long_gap"] += 1
            continue

        kept[uid] = t_ok

    report["kept"] = len(kept)
    return kept, report


# --- Stage 4: coordinate handling -------------------------------------------
# (Stage 3 — cross-track re-association — is intentionally omitted for the
#  prototype, per preprocessing.md §5. Drop in a function with the same
#  signature between filter_tracks and to_displacements when needed.)



def to_displacements(tracks: dict[str, pd.DataFrame],
                     cfg: Config) -> dict[str, dict]:
    """Drop height, resample to a uniform time grid, convert to displacements.

    Displacements (Δx, Δz) train more stably than absolute meters and make the
    model invariant to scene location — a walk through the corner and one
    through the middle produce the same input sequence. The absolute start
    position is stashed in ``start_xz`` so predictions can be un-displaced for
    visualization.
    """
    out: dict[str, dict] = {}

    for uid, t in tracks.items():
        ts = t["timestamp_ms"].to_numpy()
        if ts[-1] - ts[0] < cfg.step_ms:
            # Track spans less than one resample step — nothing to interpolate.
            continue

        grid_ms = np.arange(ts[0], ts[-1] + 1, cfg.step_ms)
        x = np.interp(grid_ms, ts, t["x_m"].to_numpy())
        z = np.interp(grid_ms, ts, t["z_m"].to_numpy())

        # Need at least window_len + 1 grid points to produce window_len
        # displacements (np.diff loses one element).
        if len(grid_ms) < cfg.window_len + 1:
            continue

        # Approximate frame number per grid point — handy for meta/debugging.
        frames = np.interp(grid_ms, ts, t["frame"].to_numpy()).astype(np.int64)

        out[uid] = {
            "displacements": np.stack([np.diff(x), np.diff(z)], axis=1),
            "start_xz": np.array([x[0], z[0]], dtype=np.float64),
            "frames": frames[:-1],   # one per displacement
            "source_file": t["source_file"].iloc[0],
            "rig": cfg.rig,
        }
    return out


# --- Stage 5: sequence generation -------------------------------------------

# Structured dtype for per-window provenance; keeping it serializable so it
# round-trips through np.savez without pickle.
META_DTYPE = np.dtype([
    ("source_file", "U128"),
    ("track_uid",   "U32"),
    ("start_frame", "i8"),
    ("start_x",     "f4"),
    ("start_z",     "f4"),
    ("rig",         "U16"),
])


def make_windows(tracks: dict[str, dict],
                 cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide a window of obs_len + pred_len displacements across each track.

    For each position i, X = displacements[i : i+obs_len], Y = the following
    pred_len. Each window carries enough provenance (source file, track id,
    start frame, absolute start xz, rig) to be re-projected back into world
    coordinates for visualization.
    """
    X_list, Y_list, meta_list = [], [], []
    obs, pred, win = cfg.obs_len, cfg.pred_len, cfg.window_len

    for uid, td in tracks.items():
        disp = td["displacements"]
        L = len(disp)
        if L < win:
            continue

        # Cumulative absolute xz so each window's anchor is exact (rather than
        # repeatedly summing slices).
        cum = np.cumsum(disp, axis=0)
        sx, sz = td["start_xz"]

        for i in range(0, L - win + 1, cfg.stride):
            X_list.append(disp[i : i + obs])
            Y_list.append(disp[i + obs : i + win])
            anchor = (sx, sz) if i == 0 else (sx + cum[i - 1, 0], sz + cum[i - 1, 1])
            meta_list.append((
                td["source_file"],
                uid,
                int(td["frames"][i]),
                float(anchor[0]),
                float(anchor[1]),
                td["rig"],
            ))

    if not X_list:
        X = np.zeros((0, obs, 2), dtype=np.float32)
        Y = np.zeros((0, pred, 2), dtype=np.float32)
        meta = np.zeros((0,), dtype=META_DTYPE)
        return X, Y, meta

    X = np.asarray(X_list, dtype=np.float32)
    Y = np.asarray(Y_list, dtype=np.float32)
    meta = np.array(meta_list, dtype=META_DTYPE)
    return X, Y, meta


# --- Stage 6: write artifact ------------------------------------------------

def write_artifact(X: np.ndarray, Y: np.ndarray, meta: np.ndarray,
                   cfg: Config, input_stats: dict, filter_report: dict) -> None:
    """Save windows to .npz and a sidecar report.json next to it."""
    out = Path(cfg.out_path)
    np.savez(out, X=X, Y=Y, meta=meta)

    rig_counts = {}
    if meta.size:
        rigs, counts = np.unique(meta["rig"], return_counts=True)
        rig_counts = {str(r): int(c) for r, c in zip(rigs, counts)}

    report = {
        "config": asdict(cfg),
        "input": input_stats,
        "filters": filter_report,
        "output": {
            "windows_total": int(len(X)),
            "by_rig": rig_counts,
            "artifact": out.name,
        },
    }
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))


# --- CLI --------------------------------------------------------------------

def parse_args() -> tuple[Config, list[str]]:
    p = argparse.ArgumentParser(
        description="Preprocess flat CSV logs into trajectory windows (.npz).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", nargs="+",
                   help="CSV paths or glob patterns (e.g. logs/pedestrian_log_*.csv).")
    p.add_argument("--out", default="dataset.npz")
    p.add_argument("--obs-len", type=int, default=16)
    p.add_argument("--pred-len", type=int, default=24)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--ok-frac-min", type=float, default=0.7)
    p.add_argument("--conf-min", type=float, default=60.0)
    p.add_argument("--speed-max", type=float, default=None,
                   help="Override teleport gate (m/s). Default: 4.0 static, 3.0 moving.")
    p.add_argument("--max-gap-ms", type=int, default=1000,
                   help="Drop tracks with any OK-row gap exceeding this (ms).")
    p.add_argument("--rig", choices=["static", "moving"], default="static")
    args = p.parse_args()

    cfg = Config(
        obs_len=args.obs_len, pred_len=args.pred_len, stride=args.stride,
        ok_frac_min=args.ok_frac_min, confidence_min=args.conf_min,
        max_gap_ms=args.max_gap_ms,
        rig=args.rig, out_path=args.out,
    )
    if args.speed_max is not None:
        # Override both so the active value (via cfg.speed_max) matches the user's intent.
        cfg.speed_max_static = args.speed_max
        cfg.speed_max_moving = args.speed_max

    # Expand globs on Windows shells that don't expand them for us.
    paths: list[str] = []
    for pattern in args.inputs:
        hits = glob.glob(pattern)
        paths.extend(hits if hits else [pattern])
    paths = sorted(set(paths))
    return cfg, paths


def main() -> None:
    cfg, paths = parse_args()
    print(f"Loading {len(paths)} file(s)…")
    tracks, input_stats = load_and_group(paths, cfg)
    print(f"  rows: {input_stats['rows_total']}, raw tracks: {input_stats['tracks_raw']}")

    kept, filter_report = filter_tracks(tracks, cfg)
    print(f"Filter: kept {filter_report['kept']} / dropped "
          f"too_short={filter_report['too_short']} "
          f"low_ok_fraction={filter_report['low_ok_fraction']} "
          f"low_confidence={filter_report['low_confidence']} "
          f"teleport={filter_report['teleport']} "
          f"long_gap={filter_report['long_gap']}")

    disp_tracks = to_displacements(kept, cfg)
    X, Y, meta = make_windows(disp_tracks, cfg)
    print(f"Windows: {len(X)} (X={X.shape}, Y={Y.shape})")

    write_artifact(X, Y, meta, cfg, input_stats, filter_report)
    print(f"Wrote {cfg.out_path} and {Path(cfg.out_path).with_suffix('.report.json').name}")


if __name__ == "__main__":
    main()
