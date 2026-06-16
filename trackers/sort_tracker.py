import time

import cv2
import numpy as np

import config
from trackers.sort_impl import Sort
from utils.metrics import build_metrics
from utils.video import create_video_writer, get_video_properties


def _get_high_conf_dets(frozen_detections, frame_idx):
    if str(frame_idx) not in frozen_detections and frame_idx not in frozen_detections:
        return np.empty((0, 5))

    key = str(frame_idx) if str(frame_idx) in frozen_detections else frame_idx
    dets = [d[:5] for d in frozen_detections[key]["detections"] if d[4] >= config.TRACKER_CONF]
    return np.array(dets) if dets else np.empty((0, 5))


def run(frozen_detections, video_path=None, output_path=None):
    video_path = video_path or config.VIDEO_PATH
    output_path = output_path or config.OUTPUT_DIR / "output_original_sort.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Processing Original Pure SORT...")
    tracker = Sort()
    latencies = []
    unique_ids = set()

    fps, width, height = get_video_properties(video_path)
    cap = cv2.VideoCapture(str(video_path))
    out = create_video_writer(output_path, fps, width, height)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        dets_array = _get_high_conf_dets(frozen_detections, frame_idx)

        start = time.perf_counter()
        tracks = tracker.update(dets_array)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

        for track in tracks:
            x1, y1, x2, y2, track_id = map(int, track[:5])
            unique_ids.add(track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), config.BOX_COLOR, config.BOX_THICKNESS)
            cv2.putText(
                frame,
                f"ID: {track_id}",
                (x1, y1 - 10),
                config.FONT,
                config.FONT_SCALE,
                config.BOX_COLOR,
                config.FONT_THICKNESS,
            )

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"[SUCCESS] Video saved to {output_path}")
    return build_metrics(latencies, unique_ids, "No")
