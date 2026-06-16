#!/usr/bin/env python3
"""Run YOLO detection + multi-tracker benchmark on drone video."""

import argparse
import json

import config
from detectors.yolo_detector import freeze_detections, load_detections
from trackers import bytetrack_tracker, deepsort_tracker, sort_tracker, strongsort_tracker
from utils.metrics import print_evaluation_table


def main():
    parser = argparse.ArgumentParser(
        description="YOLO detection + SORT/ByteTrack/DeepSORT/StrongSORT benchmark"
    )
    parser.add_argument(
        "--skip-detection",
        action="store_true",
        help="Reuse cached detections from output/frozen_detections.json",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(config.MODEL_PATH),
        help="Path to YOLO weights (default: best.pt)",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=str(config.VIDEO_PATH),
        help="Path to input video (default: test_drone.mp4)",
    )
    args = parser.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.skip_detection and config.DETECTIONS_CACHE.exists():
        print(f"[INFO] Loading cached detections from {config.DETECTIONS_CACHE}")
        frozen_detections, _ = load_detections()
    else:
        frozen_detections, fps = freeze_detections(
            model_path=args.model,
            video_path=args.video,
        )

    benchmark_metrics = {}

    benchmark_metrics["SORT (Original)"] = sort_tracker.run(
        frozen_detections, video_path=args.video
    )
    benchmark_metrics["ByteTrack (Tuned)"] = bytetrack_tracker.run(
        frozen_detections, video_path=args.video
    )
    benchmark_metrics["DeepSORT (Original)"] = deepsort_tracker.run(
        frozen_detections, video_path=args.video
    )
    benchmark_metrics["StrongSORT (Simulated Latency)"] = strongsort_tracker.run(
        frozen_detections, video_path=args.video
    )

    results_path = config.OUTPUT_DIR / "benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump(benchmark_metrics, f, indent=2)

    print()
    print_evaluation_table(benchmark_metrics)
    print(f"\n[INFO] Results saved to {results_path}")
    print(f"[INFO] Output videos saved to {config.OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
