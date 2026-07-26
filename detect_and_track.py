"""
==========================================================================================

Author: Talha (BS AI, SZABIST) - Semester 4
==========================================================================================

USAGE
-----
1) Webcam (default camera):
      python detect_and_track.py --source 0

2) Video file:
      python detect_and_track.py --source "input_videos/sample.mp4"

3) Save annotated output to a file instead of / along with showing a live window:
      python detect_and_track.py --source 0 --save output_videos/result.mp4

4) Run headless (no display window - useful on servers/containers without a screen):
      python detect_and_track.py --source "sample.mp4" --save output.mp4 --no-display

5) Change model / confidence / classes to detect (e.g. only person=0, car=2):
      python detect_and_track.py --source 0 --model yolov8n.pt --conf 0.4 --classes 0 2

Press 'q' to quit the live window at any time.
==========================================================================================
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


# ------------------------------------------------------------------------------------
# 1. ARGUMENT PARSING
# ------------------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Object Detection and Tracking (YOLO + Deep SORT)")
    parser.add_argument("--source", type=str, default="0",
                         help="Video source: '0' (webcam index) or path to a video file")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                         help="YOLO model weights (yolov8n.pt / yolov8s.pt / yolov8m.pt ... auto-downloaded)")
    parser.add_argument("--conf", type=float, default=0.35,
                         help="Confidence threshold for detections (0-1)")
    parser.add_argument("--iou", type=float, default=0.45,
                         help="IOU threshold used for NMS inside YOLO")
    parser.add_argument("--classes", type=int, nargs="*", default=None,
                         help="Restrict detection to specific COCO class IDs, e.g. --classes 0 2 (person, car)")
    parser.add_argument("--save", type=str, default=None,
                         help="Path to save the annotated output video, e.g. output.mp4")
    parser.add_argument("--no-display", action="store_true",
                         help="Do not open a live cv2.imshow window (headless mode)")
    parser.add_argument("--max-age", type=int, default=30,
                         help="Deep SORT: frames to keep a track alive without a matching detection")
    parser.add_argument("--width", type=int, default=None, help="Resize frame width before processing (optional)")
    return parser.parse_args()


# ------------------------------------------------------------------------------------
# 2. VIDEO SOURCE (webcam OR video file)
# ------------------------------------------------------------------------------------
def get_video_source(source_str: str) -> cv2.VideoCapture:
    """Opens a webcam (if source_str is a digit like '0') or a video file path."""
    source = int(source_str) if source_str.isdigit() else source_str
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source: {source_str}. "
            f"If using a webcam, check the device index / permissions. "
            f"If using a file, check the path."
        )
    return cap


# ------------------------------------------------------------------------------------
# 3. DRAWING UTILITIES
# ------------------------------------------------------------------------------------
def get_color(track_id: int):
    """Deterministic color per track ID so the same object keeps the same box color."""
    np.random.seed(track_id * 7 + 3)
    return tuple(int(c) for c in np.random.randint(60, 255, size=3))


def draw_tracks(frame, tracks, class_names):
    """Draws bounding boxes + 'ClassName | ID: n' labels for every confirmed track."""
    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())  # left, top, right, bottom
        cls_name = class_names.get(track.get_det_class(), "object") if track.get_det_class() is not None else "object"
        color = get_color(int(track_id) if str(track_id).isdigit() else hash(track_id) % 1000)

        label = f"{cls_name} | ID:{track_id}"
        cv2.rectangle(frame, (l, t), (r, b), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (l, max(0, t - th - 10)), (l + tw + 6, t), color, -1)
        cv2.putText(frame, label, (l + 3, max(15, t - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return frame


# ------------------------------------------------------------------------------------
# 4. PER-FRAME PROCESSING: DETECTION -> TRACKING
# ------------------------------------------------------------------------------------
def process_frame(frame, model, tracker, class_names, conf, iou, classes):
    """
    1) Runs YOLO detection on the frame.
    2) Converts detections into the format Deep SORT expects.
    3) Updates the Deep SORT tracker (assigns/keeps consistent IDs).
    4) Returns the list of active tracks.
    """
    results = model.predict(frame, conf=conf, iou=iou, classes=classes, verbose=False)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        w, h = x2 - x1, y2 - y1
        score = float(box.conf[0])
        cls_id = int(box.cls[0])
        # Deep SORT expects: ([left, top, width, height], confidence, class)
        detections.append(([x1, y1, w, h], score, cls_id))

    tracks = tracker.update_tracks(detections, frame=frame)
    return tracks


# ------------------------------------------------------------------------------------
# 5. MAIN LOOP
# ------------------------------------------------------------------------------------
def main():
    args = parse_args()

    print("[INFO] Loading YOLO model:", args.model)
    model = YOLO(args.model)
    class_names = model.model.names  # COCO class id -> name mapping

    print("[INFO] Initializing Deep SORT tracker...")
    tracker = DeepSort(max_age=args.max_age, n_init=3, nms_max_overlap=1.0)

    print("[INFO] Opening video source:", args.source)
    cap = get_video_source(args.source)

    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if args.width:
            h = int(h * (args.width / w))
            w = args.width
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps_in, (w, h))
        print(f"[INFO] Saving annotated output to: {args.save}")

    prev_time = time.time()
    frame_count = 0

    print("[INFO] Starting real-time detection + tracking. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of stream / cannot read frame. Exiting loop.")
                break

            if args.width:
                h0, w0 = frame.shape[:2]
                new_h = int(h0 * (args.width / w0))
                frame = cv2.resize(frame, (args.width, new_h))

            tracks = process_frame(frame, model, tracker, class_names, args.conf, args.iou, args.classes)
            frame = draw_tracks(frame, tracks, class_names)

            frame_count += 1
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now
            frame = draw_fps(frame, fps)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Object Detection & Tracking (YOLO + Deep SORT)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] 'q' pressed. Exiting.")
                    break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"[INFO] Done. Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
