import json
import cv2
import numpy as np
from ultralytics import YOLO

import config


def freeze_detections(model_path=None, video_path=None, conf=None, cache_path=None):
    """Run YOLO on every frame and cache detections for fair tracker comparison."""
    model_path = model_path or config.MODEL_PATH
    video_path = video_path or config.VIDEO_PATH
    conf = conf if conf is not None else config.DETECTION_CONF
    cache_path = cache_path or config.DETECTIONS_CACHE

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frozen_detections = {}
    frame_idx = 0

    print("[INFO] Freezing YOLO detections from video stream...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=conf, verbose=False)[0]
        frame_dets = []
        for box in results.boxes:
            xyxy = box.xyxy[0].tolist()
            det_conf = float(box.conf[0])
            cls = int(box.cls[0])
            frame_dets.append(xyxy + [det_conf, cls])

        frozen_detections[str(frame_idx)] = {
            "timestamp": frame_idx * (1.0 / fps),
            "detections": frame_dets,
        }
        frame_idx += 1

    cap.release()
    print(f"[SUCCESS] Cached {frame_idx} frames.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump({"fps": fps, "frames": frozen_detections}, f)

    return frozen_detections, fps


def load_detections(cache_path=None):
    cache_path = cache_path or config.DETECTIONS_CACHE
    with open(cache_path) as f:
        data = json.load(f)
    return data["frames"], data["fps"]
