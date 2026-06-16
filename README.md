# PD Tracking Benchmark

Compare SORT, ByteTrack, DeepSORT, and StrongSORT on YOLO detections from drone footage.

## Project Structure

```
pd_tracking/
├── best.pt                    # YOLO trained model
├── test_drone.mp4             # Input video
├── config.py                  # Paths and thresholds
├── main.py                    # Entry point
├── requirements.txt
├── detectors/
│   └── yolo_detector.py       # YOLO detection + cache
├── trackers/
│   ├── sort_impl.py           # Original SORT (abewley/sort)
│   ├── sort_tracker.py
│   ├── bytetrack_tracker.py
│   ├── deepsort_tracker.py
│   └── strongsort_tracker.py
├── utils/
│   ├── video.py
│   └── metrics.py
└── output/                    # Generated videos + results
    ├── frozen_detections.json
    ├── benchmark_results.json
    ├── output_original_sort.mp4
    ├── output_tuned_bytetrack.mp4
    ├── output_original_deepsort.mp4
    └── output_strongsort_sim.mp4
```

## Setup

```bash
cd pd_tracking
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # edit paths for model, video, and output
```

Heavy files (`best.pt`, `test_drone.mp4`, output videos) are excluded from git via `.gitignore`. Point to them in `.env`:

```env
MODEL_PATH=/path/to/best.pt
VIDEO_PATH=/path/to/test_drone.mp4
OUTPUT_DIR=/path/to/output
```

## Run

Full pipeline (detect + all trackers + evaluation table):

```bash
python main.py
```

Reuse cached YOLO detections (skip re-running the model):

```bash
python main.py --skip-detection
```

Custom model or video:

```bash
python main.py --model path/to/best.pt --video path/to/video.mp4
```

## Output

- Annotated videos for each tracker in `output/`
- `output/benchmark_results.json` — raw metrics
- Console evaluation table with latency, FPS, unique IDs, and edge-device feasibility
