import time

import cv2
import numpy as np
import supervision as sv

import config
from utils.bbox import get_best_detection_bbox, is_valid_box
from utils.drawing import draw_track_box
from utils.metrics import build_metrics
from utils.video import create_video_writer, get_video_properties


def _is_valid_drone_box(xyxy, frame_width, frame_height):
    return is_valid_box(xyxy, frame_width, frame_height)


def _get_drone_detection(frozen_detections, frame_idx, frame_width, frame_height):
    """Return the single highest-confidence valid detection for one-drone tracking."""
    if str(frame_idx) not in frozen_detections and frame_idx not in frozen_detections:
        return sv.Detections.empty()

    key = str(frame_idx) if str(frame_idx) in frozen_detections else frame_idx
    dets = [
        d
        for d in frozen_detections[key]["detections"]
        if d[4] >= config.TRACKER_CONF
        and _is_valid_drone_box(d[:4], frame_width, frame_height)
    ]
    if not dets:
        return sv.Detections.empty()

    best = max(dets, key=lambda d: d[4])
    x1, y1, x2, y2, conf, cls = best
    return sv.Detections(
        xyxy=np.array([[x1, y1, x2, y2]]),
        confidence=np.array([conf]),
        class_id=np.array([int(cls)]),
    )


def _draw_track(frame, xyxy, track_id):
    draw_track_box(frame, xyxy, track_id)


def run(frozen_detections, video_path=None, output_path=None):
    video_path = video_path or config.VIDEO_PATH
    output_path = output_path or config.OUTPUT_DIR / "output_tuned_bytetrack.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fps, width, height = get_video_properties(video_path)

    print("[INFO] Processing Tuned ByteTrack (single-drone mode)...")
    tracker = sv.ByteTrack(
        track_activation_threshold=config.BYTETRACK_ACTIVATION_THRESHOLD,
        lost_track_buffer=config.BYTETRACK_LOST_TRACK_BUFFER,
        minimum_matching_threshold=config.BYTETRACK_MATCHING_THRESHOLD,
        minimum_consecutive_frames=config.BYTETRACK_MIN_CONSECUTIVE_FRAMES,
        frame_rate=fps,
    )
    latencies = []
    last_bbox = None
    frames_since_det = 0

    cap = cv2.VideoCapture(str(video_path))
    out = create_video_writer(output_path, fps, width, height)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections = _get_drone_detection(frozen_detections, frame_idx, width, height)

        start = time.perf_counter()
        tracked_dets = tracker.update_with_detections(detections=detections)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

        if len(tracked_dets.xyxy) > 0:
            track_bbox = tracked_dets.xyxy[0]
            det_bbox = get_best_detection_bbox(frozen_detections, frame_idx, width, height)
            last_bbox = det_bbox if det_bbox is not None else track_bbox
            frames_since_det = 0
            _draw_track(frame, last_bbox, config.SINGLE_DRONE_TRACK_ID)
        elif last_bbox is not None and frames_since_det < config.BYTETRACK_GAP_HOLD_FRAMES:
            det_bbox = get_best_detection_bbox(frozen_detections, frame_idx, width, height)
            if det_bbox is not None:
                last_bbox = det_bbox
                frames_since_det = 0
            else:
                frames_since_det += 1
            _draw_track(frame, last_bbox, config.SINGLE_DRONE_TRACK_ID)
        else:
            frames_since_det += 1

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

    unique_ids = {config.SINGLE_DRONE_TRACK_ID} if last_bbox is not None else set()
    print(
        f"[SUCCESS] Video saved to {output_path} "
        f"({len(unique_ids)} unique ID, gap-hold={config.BYTETRACK_GAP_HOLD_FRAMES} frames)"
    )
    return build_metrics(latencies, unique_ids, "No")
