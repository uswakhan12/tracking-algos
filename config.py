import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


MODEL_PATH = _resolve_path(os.getenv("MODEL_PATH"), ROOT_DIR / "best.pt")
VIDEO_PATH = _resolve_path(os.getenv("VIDEO_PATH"), ROOT_DIR / "test_drone.mp4")
OUTPUT_DIR = _resolve_path(os.getenv("OUTPUT_DIR"), ROOT_DIR / "output")
DETECTIONS_CACHE = _resolve_path(
    os.getenv("DETECTIONS_CACHE"),
    OUTPUT_DIR / "frozen_detections.json",
)

# YOLO detection threshold (low to capture weak detections for dual-threshold trackers)
DETECTION_CONF = 0.10

# Tracker input threshold (high-confidence detections only)
TRACKER_CONF = 0.50

# ByteTrack single-drone tuning (1 target, minimize ID switches)
BYTETRACK_ACTIVATION_THRESHOLD = 0.50
BYTETRACK_LOST_TRACK_BUFFER = 120       # frames to keep ID alive through detection gaps (max gap ~39)
BYTETRACK_MATCHING_THRESHOLD = 0.80     # strict IoU matching — default supervision value
BYTETRACK_MIN_CONSECUTIVE_FRAMES = 2    # ignore brief false-positive bursts
BYTETRACK_MAX_BOX_AREA_RATIO = 0.35     # reject full-frame false positives
BYTETRACK_GAP_HOLD_FRAMES = 120         # hold last bbox when detections drop out
SINGLE_DRONE_TRACK_ID = 1

# Dark white box styling (BGR) — visible on green terrain and sky
BOX_COLOR = (210, 210, 210)
BOX_OUTLINE_COLOR = (70, 70, 70)
BOX_THICKNESS = 3
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
