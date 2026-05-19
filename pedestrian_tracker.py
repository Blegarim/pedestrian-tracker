"""
Pedestrian / Object Tracker Prototype
=====================================
Real-time object detection, tracking, and CSV logging using the ZED 2i camera.

Pipeline: ZED camera → AI detection (class-filtered) → persistent ID tracking
→ OpenCV bounding-box overlay → timestamped CSV log.

Usage:
    python pedestrian_tracker.py [--mode {pedestrian,multi}]
                                 [--classes CLASS [CLASS ...]]
                                 [--confidence 0-100] [--no-display]
                                 [--camera-motion {static,moving}]
                                 [--save-video [NAME]] [--no-log]

Valid classes: PERSON, VEHICLE, BAG, ANIMAL, ELECTRONICS,
               FRUIT_VEGETABLE, SPORT

Press 'q' to quit when display is enabled. See --help for details.
"""

import argparse
import pyzed.sl as sl
import cv2
import numpy as np
import csv
import time
from datetime import datetime
from pathlib import Path


# --- Configuration ---

RESOLUTION = sl.RESOLUTION.HD720        # 1280x720, good balance of speed/quality
FPS = 30                                 # Camera framerate
DETECTION_MODEL = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_FAST  # Lightweight model
CONFIDENCE_THRESHOLD = 50               # 0-100, ignore detections below this (default; overridable via --confidence)
DISPLAY_ENABLED = True                   # Default; flip off with --no-display
PREDICTION_TIMEOUT_S = 3.0               # Seconds to keep a track alive in SEARCHING state after losing detection.
                                          # Default SDK value is ~0.2s — too short for real occlusions (pole, parked car).
                                          # 3s catches most short occlusions while still dropping truly lost tracks.

# --- Output directories ---
# Named runs (`--save-video NAME`) write the paired NAME.csv + NAME.mp4 to LOGS_DIR.
# Default timestamped outputs (no NAME) go to MISC_LOGS_DIR so the curated `logs/`
# tree only holds runs the operator deliberately labelled.
LOGS_DIR = Path("logs")
MISC_LOGS_DIR = Path("misc_logs")

# --- Detection mode defaults ---
# Default mode if --mode is not supplied. Either "pedestrian" or "multi".
DEFAULT_MODE = "pedestrian"

# --- Camera motion defaults ---
# "static"  → camera is fixed (tripod/desk). SDK skips ego-motion estimation.
# "moving"  → camera is on a moving platform (vehicle ego-view). SDK tracks its own pose.
# Default to "static" so a misconfigured run on a tripod doesn't drift.
DEFAULT_CAMERA_MOTION = "static"

# Classes used when mode == "multi" and --classes is not supplied.
# Available: PERSON, VEHICLE, BAG, ANIMAL, ELECTRONICS, FRUIT_VEGETABLE, SPORT
MULTI_DETECTION_CLASSES = [
    sl.OBJECT_CLASS.PERSON,
    sl.OBJECT_CLASS.VEHICLE,
    sl.OBJECT_CLASS.BAG,
    sl.OBJECT_CLASS.ANIMAL,
]

# Per-class BGR colours for OpenCV drawing. ZED SDK does not ship a colour map,
# so we maintain one here. Unknown classes fall back to DEFAULT_COLOR.
CLASS_COLORS = {
    sl.OBJECT_CLASS.PERSON:          (0, 255, 0),     # green
    sl.OBJECT_CLASS.VEHICLE:         (255, 128, 0),   # blue-cyan
    sl.OBJECT_CLASS.BAG:             (0, 200, 255),   # amber
    sl.OBJECT_CLASS.ANIMAL:          (180, 105, 255), # pink
    sl.OBJECT_CLASS.ELECTRONICS:     (255, 0, 255),   # magenta
    sl.OBJECT_CLASS.FRUIT_VEGETABLE: (0, 165, 255),   # orange
    sl.OBJECT_CLASS.SPORT:           (200, 200, 200), # grey
}
DEFAULT_COLOR = (0, 255, 0)              # fallback (also matches legacy pedestrian green)


def get_active_classes(mode: str, classes_override: list | None = None) -> list:
    """Resolve --mode (and optional --classes) to a list of OBJECT_CLASS values.

    Args:
        mode: "pedestrian" or "multi".
        classes_override: optional list of class name strings (e.g. ["PERSON", "VEHICLE"])
                          to use instead of MULTI_DETECTION_CLASSES. Only honoured when
                          mode == "multi"; ignored (with a warning) in pedestrian mode.
    """
    if mode == "pedestrian":
        if classes_override:
            print("Warning: --classes is ignored when --mode is 'pedestrian'.")
        return [sl.OBJECT_CLASS.PERSON]
    if mode == "multi":
        if classes_override:
            return [getattr(sl.OBJECT_CLASS, name) for name in classes_override]
        return MULTI_DETECTION_CLASSES
    raise ValueError(f"Unknown mode: {mode!r}. Use 'pedestrian' or 'multi'.")


def create_camera() -> sl.Camera:
    """Create and open the ZED camera with depth + tracking enabled."""
    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = RESOLUTION
    init_params.camera_fps = FPS
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL           # Best depth accuracy
    init_params.coordinate_units = sl.UNIT.METER            # Positions in meters
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open ZED camera: {status}")

    return zed


def enable_tracking(zed: sl.Camera, camera_motion: str) -> None:
    """Enable positional tracking (required for object tracking to assign persistent IDs).

    Args:
        camera_motion: "static" (tripod/desk) or "moving" (vehicle ego-view).
                       Static mode pins the camera pose so object coords are reported
                       in the camera's fixed frame. Moving mode lets the SDK estimate
                       ego-motion so object coords stay in a consistent world frame.
    """
    tracking_params = sl.PositionalTrackingParameters()
    tracking_params.set_as_static = (camera_motion == "static")
    status = zed.enable_positional_tracking(tracking_params)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to enable tracking: {status}")


def enable_detection(zed: sl.Camera) -> None:
    """Enable the object detection module with person tracking."""
    detection_params = sl.ObjectDetectionParameters()
    detection_params.detection_model = DETECTION_MODEL
    detection_params.enable_tracking = True                 # Persistent IDs across frames
    detection_params.prediction_timeout_s = PREDICTION_TIMEOUT_S
    status = zed.enable_object_detection(detection_params)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to enable object detection: {status}")


def run_tracker(mode: str,
                active_classes: list,
                confidence: int,
                display_enabled: bool,
                camera_motion: str,
                save_video: bool,
                output_name: str | None,
                log_enabled: bool) -> None:
    """Main loop: detect, display, and log tracked objects.

    Args:
        mode: "pedestrian" or "multi" — chooses CSV schema and label format.
        active_classes: list of sl.OBJECT_CLASS values to detect (SDK-side filter).
        confidence: detection confidence threshold (0-100).
        display_enabled: if False, runs headless (no window, no key handling).
        camera_motion: "static" (fixed tripod) or "moving" (vehicle ego-view).
        save_video: if True, write the annotated feed to an .mp4 file.
        output_name: optional base filename shared by the video and the CSV log.
                     When None, both fall back to their timestamped defaults.
                     A trailing ".mp4" is stripped so callers may pass either form.
        log_enabled: if False, skip CSV logging entirely.
    """
    is_multi = mode == "multi"
    window_name = "Pedestrian Tracker"
    # Draw overlays whenever we either show them on-screen or persist them to video.
    draw_overlays = display_enabled or save_video

    # --- Initialize camera ---
    zed = create_camera()
    enable_tracking(zed, camera_motion)
    enable_detection(zed)
    class_names = [str(c).rsplit(".", 1)[-1] for c in active_classes]
    print(f"Camera and detection initialized "
          f"(mode={mode!r}, classes={class_names}, camera_motion={camera_motion!r}). "
          f"Press 'q' to quit.")

    # --- Pre-allocate ZED data containers ---
    # These are reused every frame to avoid repeated memory allocation.
    image = sl.Mat()                    # Will hold the RGB frame
    objects = sl.Objects()              # Will hold detection results
    runtime_params = sl.RuntimeParameters()
    detection_runtime = sl.ObjectDetectionRuntimeParameters()
    detection_runtime.detection_confidence_threshold = confidence
    # SDK-side class filter — replaces the per-frame Python `if obj.label != ...` check
    detection_runtime.object_class_filter = active_classes

    # --- Resolve shared output base name (drives both video + log filenames) ---
    # Bare names (no parent dir) are routed into LOGS_DIR so named runs live
    # together; an explicit path the operator passed in is respected as-is.
    base_path: Path | None = None
    if output_name is not None:
        base_path = Path(output_name)
        if base_path.suffix.lower() == ".mp4":
            base_path = base_path.with_suffix("")
        if base_path.parent == Path("."):
            base_path = LOGS_DIR / base_path

    # --- Set up CSV log file (schema follows mode) ---
    log_file = None
    csv_writer = None
    log_path: Path | None = None
    if log_enabled:
        if base_path is not None:
            log_path = base_path.with_suffix(".csv")
        else:
            log_prefix = "object_log" if is_multi else "pedestrian_log"
            log_path = MISC_LOGS_DIR / f"{log_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", newline="")
        csv_writer = csv.writer(log_file)
        if is_multi:
            csv_writer.writerow(["frame", "timestamp_ms", "object_id", "class",
                                 "x_m", "y_m", "z_m", "confidence", "tracking_state"])
        else:
            csv_writer.writerow(["frame", "timestamp_ms", "person_id",
                                 "x_m", "y_m", "z_m", "confidence", "tracking_state"])
        print(f"Logging to: {log_path}")
    else:
        print("Logging disabled (--no-log).")

    # --- Optional video writer (lazy-init on first frame so dims match the actual image) ---
    video_writer: cv2.VideoWriter | None = None
    video_path: Path | None = None
    if save_video:
        if base_path is not None:
            video_path = base_path.with_suffix(".mp4")
        else:
            video_path = MISC_LOGS_DIR / f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Recording video to: {video_path}")

    frame_count = 0

    try:
        while True:
            # --- Grab a new frame ---
            if zed.grab(runtime_params) != sl.ERROR_CODE.SUCCESS:
                continue    # Skip if frame not ready

            frame_count += 1
            timestamp_ms = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds()

            # --- Get RGB image ---
            zed.retrieve_image(image, sl.VIEW.LEFT)
            frame = image.get_data()            # numpy array (H, W, 4) — BGRA
            display = frame[:, :, :3].copy()    # Drop alpha, make a copy for drawing

            # --- Get detected objects ---
            zed.retrieve_objects(objects, detection_runtime)

            # --- Process each detected object ---
            # SDK has already filtered to active_classes via object_class_filter.
            for obj in objects.object_list:
                # 3D position in meters (relative to camera)
                position = obj.position        # [x, y, z]
                x_m, y_m, z_m = position[0], position[1], position[2]
                confidence_val = obj.confidence
                obj_id = obj.id
                class_name = str(obj.label).rsplit(".", 1)[-1]  # "OBJECT_CLASS.PERSON" → "PERSON"
                tracking_state = str(obj.tracking_state).rsplit(".", 1)[-1]  # "OK" / "SEARCHING" / "OFF"

                # --- Log to CSV (schema depends on mode) ---
                if csv_writer is not None:
                    if is_multi:
                        csv_writer.writerow([
                            frame_count, timestamp_ms, obj_id, class_name,
                            f"{x_m:.3f}", f"{y_m:.3f}", f"{z_m:.3f}",
                            f"{confidence_val:.1f}", tracking_state
                        ])
                    else:
                        csv_writer.writerow([
                            frame_count, timestamp_ms, obj_id,
                            f"{x_m:.3f}", f"{y_m:.3f}", f"{z_m:.3f}",
                            f"{confidence_val:.1f}", tracking_state
                        ])

                # --- Draw on frame ---
                if draw_overlays:
                    # Bounding box (2D pixel coordinates)
                    bbox = obj.bounding_box_2d
                    if len(bbox) >= 4:
                        top_left = (int(bbox[0][0]), int(bbox[0][1]))
                        bot_right = (int(bbox[2][0]), int(bbox[2][1]))

                        # Per-class colour (falls back to DEFAULT_COLOR for unmapped classes)
                        color = CLASS_COLORS.get(obj.label, DEFAULT_COLOR)
                        cv2.rectangle(display, top_left, bot_right, color, 2)

                        # Label: "ID:5 (2.3m)" in pedestrian mode, "ID:5 PERSON (2.3m)" in multi
                        if is_multi:
                            label = f"ID:{obj_id} {class_name} ({z_m:.1f}m)"
                        else:
                            label = f"ID:{obj_id} ({z_m:.1f}m)"
                        label_pos = (top_left[0], top_left[1] - 10)
                        cv2.putText(display, label, label_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # --- Frame counter overlay (drawn for both display and video output) ---
            if draw_overlays:
                cv2.putText(display, f"Frame: {frame_count}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # --- Write annotated frame to video (lazy-init writer on first frame) ---
            if save_video:
                if video_writer is None:
                    h, w = display.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(str(video_path), fourcc, FPS, (w, h))
                    if not video_writer.isOpened():
                        raise RuntimeError(f"Failed to open video writer for {video_path}")
                video_writer.write(display)

            # --- Show frame ---
            if display_enabled:
                cv2.imshow(window_name, display)

                # Exit on 'q' (window focused) or when the window is closed via X.
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

    except KeyboardInterrupt:
        # Ctrl+C from terminal — exit cleanly so cleanup still runs.
        print("\nInterrupted by user.")
    finally:
        # --- Cleanup ---
        if log_file is not None:
            log_file.close()
        if video_writer is not None:
            video_writer.release()
        zed.disable_object_detection()
        zed.disable_positional_tracking()
        zed.close()
        cv2.destroyAllWindows()
        print(f"\nDone. {frame_count} frames captured.")
        if log_path is not None:
            print(f"Log saved to: {log_path}")
        if save_video and video_writer is not None:
            print(f"Video saved to: {video_path}")


VALID_CLASS_NAMES = ["PERSON", "VEHICLE", "BAG", "ANIMAL",
                     "ELECTRONICS", "FRUIT_VEGETABLE", "SPORT"]


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments.

    Flags:
        --mode {pedestrian,multi}   Choose detection mode (default: pedestrian).
        --classes CLASS [CLASS ...] Override multi-mode class set (ignored in pedestrian mode).
        --confidence INT            Detection confidence threshold 0-100.
        --no-display                Headless mode (skip OpenCV window).
    """
    parser = argparse.ArgumentParser(
        description="Pedestrian / object tracker using the ZED 2i camera.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["pedestrian", "multi"],
        default=DEFAULT_MODE,
        help="Detection mode: 'pedestrian' = person-only, 'multi' = several classes.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        metavar="CLASS",
        choices=VALID_CLASS_NAMES,
        default=None,
        help=("Override the multi-mode class set, e.g. --classes PERSON VEHICLE. "
              "Ignored when --mode is 'pedestrian'."),
    )
    parser.add_argument(
        "--confidence",
        type=int,
        default=CONFIDENCE_THRESHOLD,
        help="Detection confidence threshold (0-100).",
    )
    parser.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        default=DISPLAY_ENABLED,
        help="Run headless (no OpenCV window).",
    )
    parser.add_argument(
        "--camera-motion",
        choices=["static", "moving"],
        default=DEFAULT_CAMERA_MOTION,
        help=("Camera setup: 'static' for a fixed tripod/desk rig (SDK pose pinned), "
              "'moving' for a vehicle ego-view rig (SDK estimates ego-motion)."),
    )
    parser.add_argument(
        "--save-video",
        nargs="?",
        const=True,
        default=None,
        metavar="NAME",
        help=("Record the annotated feed and save on exit. Pass a base name "
              "(e.g. --save-video walk_01) to drop the paired NAME.csv + NAME.mp4 "
              "into logs/. With no value, falls back to "
              "misc_logs/video_<timestamp>.mp4 alongside the timestamped CSV."),
    )
    parser.add_argument(
        "--no-log",
        dest="log_enabled",
        action="store_false",
        default=True,
        help="Disable CSV logging (logging is on by default).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    active = get_active_classes(args.mode, args.classes)
    # --save-video value: None (not requested), True (default name), or str (custom base name).
    save_video = args.save_video is not None
    output_name = args.save_video if isinstance(args.save_video, str) else None
    run_tracker(
        mode=args.mode,
        active_classes=active,
        confidence=args.confidence,
        display_enabled=args.display,
        camera_motion=args.camera_motion,
        save_video=save_video,
        output_name=output_name,
        log_enabled=args.log_enabled,
    )
