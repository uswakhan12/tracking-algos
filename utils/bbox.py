import config


def _frame_key(frozen_detections, frame_idx):
    if str(frame_idx) in frozen_detections:
        return str(frame_idx)
    if frame_idx in frozen_detections:
        return frame_idx
    return None


def is_valid_box(xyxy, frame_width, frame_height):
    x1, y1, x2, y2 = xyxy
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    if width <= 1 or height <= 1:
        return False

    area = width * height
    frame_area = frame_width * frame_height
    ratio = area / frame_area
    return 0.0001 <= ratio <= config.BYTETRACK_MAX_BOX_AREA_RATIO


def get_best_detection_bbox(frozen_detections, frame_idx, frame_width, frame_height):
    """Return the tightest high-confidence YOLO box for this frame, if any."""
    key = _frame_key(frozen_detections, frame_idx)
    if key is None:
        return None

    candidates = [
        d
        for d in frozen_detections[key]["detections"]
        if d[4] >= config.TRACKER_CONF
        and is_valid_box(d[:4], frame_width, frame_height)
    ]
    if not candidates:
        return None

    best = max(candidates, key=lambda d: d[4])
    return best[:4]
