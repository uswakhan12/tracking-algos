import cv2

import config


def draw_track_box(frame, xyxy, track_id):
    """Draw a crisp dark-white box tightly around the tracked object."""
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        config.BOX_OUTLINE_COLOR,
        config.BOX_THICKNESS + 1,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        config.BOX_COLOR,
        config.BOX_THICKNESS,
        cv2.LINE_AA,
    )

    label = f"ID: {track_id}"
    label_y = max(y1 - 8, 16)
    cv2.putText(
        frame,
        label,
        (x1, label_y),
        config.FONT,
        config.FONT_SCALE,
        config.BOX_OUTLINE_COLOR,
        config.FONT_THICKNESS + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        label,
        (x1, label_y),
        config.FONT,
        config.FONT_SCALE,
        config.BOX_COLOR,
        config.FONT_THICKNESS,
        cv2.LINE_AA,
    )
