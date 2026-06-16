import time

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort

import config
from utils.metrics import build_metrics
from utils.video import create_video_writer, get_video_properties


def _format_dets(frozen_detections, frame_idx):
    if str(frame_idx) not in frozen_detections and frame_idx not in frozen_detections:
        return []

    key = str(frame_idx) if str(frame_idx) in frozen_detections else frame_idx
    formatted = []
    for d in frozen_detections[key]["detections"]:
        if d[4] >= config.TRACKER_CONF:
            x1, y1, x2, y2, conf, cls = d
            w, h = x2 - x1, y2 - y1
            formatted.append(([x1, y1, w, h], conf, cls))
    return formatted


def run(frozen_detections, video_path=None, output_path=None):
    video_path = video_path or config.VIDEO_PATH
    output_path = output_path or config.OUTPUT_DIR / "output_original_deepsort.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Processing Original DeepSORT...")
    tracker = DeepSort(max_age=30)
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

        formatted_dets = _format_dets(frozen_detections, frame_idx)

        start = time.perf_counter()
        tracks = tracker.update_tracks(formatted_dets, frame=frame)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = int(track.track_id)
            unique_ids.add(track_id)
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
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
    return build_metrics(latencies, unique_ids, "Yes (Visual Re-ID CNN)")
