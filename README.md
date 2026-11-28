# Real-Time Object Detection and Tracking (YOLOv8 + Deep SORT)

A real-time computer vision application that detects objects in a webcam feed or video file using **YOLOv8**, tracks them across frames using **Deep SORT**, and displays bounding boxes with class labels and unique tracking IDs live on screen.

Built as **Task 4** of the CodeAlpha Artificial Intelligence Internship.

---

## Features

- Real-time video input from a **webcam** or a **video file** (OpenCV)
- Object detection with a **pre-trained YOLOv8** model (80 COCO classes)
- Bounding boxes drawn on every processed frame
- Multi-object tracking with **Deep SORT**, giving each object a persistent ID
- Live display of `Class | ID` labels and an FPS counter
- Optional saving of the annotated output video
- Headless mode for machines without a display
- Configurable confidence threshold, model size, class filter, and tracker settings

---

## Tech Stack

| Component | Library |
|---|---|
| Video capture and display | OpenCV |
| Object detection | Ultralytics YOLOv8 |
| Object tracking | deep-sort-realtime |
| Deep learning backend | PyTorch |

---

## How It Works

```
Video Source (webcam / file)
        |
        v
  Read frame (OpenCV)
        |
        v
  YOLOv8 detection  -->  boxes, confidence scores, class IDs
        |
        v
  Deep SORT tracker  -->  assigns / maintains track IDs
        |
        v
  Draw boxes + "Class | ID" labels + FPS
        |
        v
  Display live window  (and optionally save to file)
```

1. Each frame is read from the webcam or video file.
2. YOLOv8 detects objects and returns bounding boxes with confidence scores.
3. Detections are passed to Deep SORT, which uses motion prediction and appearance features to match objects across frames and keep their IDs consistent.
4. Confirmed tracks are drawn on the frame with their class name and ID.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/ztalha369/ObjectDetectionAndTracking.git
cd ObjectDetectionAndTracking
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> The YOLOv8 weights (`yolov8n.pt`, about 6 MB) are downloaded automatically on the first run.

---

## Usage

**Webcam**
```bash
python detect_and_track.py --source 0
```

**Video file**
```bash
python detect_and_track.py --source "path/to/video.mp4"
```

**Save the annotated output**
```bash
python detect_and_track.py --source 0 --save output/result.mp4
```

**Detect only specific classes** (COCO IDs, e.g. 0 = person, 2 = car)
```bash
python detect_and_track.py --source 0 --classes 0 2
```

**Use a larger, more accurate model**
```bash
python detect_and_track.py --source 0 --model yolov8s.pt --conf 0.5
```

**Headless mode (no display window)**
```bash
python detect_and_track.py --source video.mp4 --save output.mp4 --no-display
```

Press **`q`** in the video window to quit.

---

## Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or path to a video file |
| `--model` | `yolov8n.pt` | YOLO weights (`yolov8n`, `yolov8s`, `yolov8m`, ...) |
| `--conf` | `0.35` | Minimum detection confidence (0 to 1) |
| `--iou` | `0.45` | IOU threshold for non-max suppression |
| `--classes` | all | Restrict detection to specific COCO class IDs |
| `--save` | none | Path to save the annotated output video |
| `--no-display` | off | Run without opening a live window |
| `--max-age` | `30` | Frames a track survives without a matching detection |
| `--width` | none | Resize frame width before processing (faster on slow machines) |

---

## Project Structure

```
ObjectDetectionAndTracking/
├── detect_and_track.py   # Main script: detection + tracking pipeline
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## Tips for Better Results

- Use good lighting; low-light frames reduce detection accuracy.
- Larger models (`yolov8s.pt`, `yolov8m.pt`) are more accurate but slower.
- Raise `--conf` to reduce false positives, lower it to catch more objects.
- Use `--classes` to focus on the objects you care about.
- Use `--width 640` to speed up processing on CPU-only machines.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'ultralytics'` | Activate the virtual environment and run `pip install -r requirements.txt` |
| `Could not open video source` | Check the webcam index or the video file path |
| `No module named 'pkg_resources'` | Run `pip install "setuptools<81"` |
| Very low FPS | Use `yolov8n.pt` and the `--width 640` option |

---

## Author

**Talha**
CodeAlpha AI Internship, Task 4: Object Detection and Tracking

---

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)
- [OpenCV](https://opencv.org/)