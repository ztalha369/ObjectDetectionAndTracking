# Task 4: Object Detection and Tracking (Real-Time)

YOLOv8 (detection) + Deep SORT (tracking) using OpenCV. Webcam ya video file — dono chalega.

## Requirements poori kaise hoti hain

| Requirement | Kahan implement hai |
|---|---|
| Real-time video input (webcam/video file, OpenCV) | `get_video_source()` — `cv2.VideoCapture` |
| Pre-trained detection model (YOLO) | `YOLO(args.model)` — Ultralytics YOLOv8, auto-downloads weights |
| Har frame process → detect → bounding boxes | `process_frame()` + `draw_tracks()` |
| Object tracking (SORT / Deep SORT) | `DeepSort` tracker (`deep_sort_realtime` library) |
| Labels + tracking ID real-time display | `draw_tracks()` shows `ClassName | ID:n` on har box, `cv2.imshow` live window |

## Setup (apne laptop/PC par)

```bash
# 1) Virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2) Dependencies install karo
pip install -r requirements.txt
```

> Pehli baar chalane par YOLO weights (`yolov8n.pt`, ~6MB) automatically download ho jayenge.

## Chalane ka tarika

### 1) Webcam se live detection + tracking
```bash
python detect_and_track.py --source 0
```

### 2) Video file se
```bash
python detect_and_track.py --source "path/to/your_video.mp4"
```

### 3) Annotated output video save karna (with bounding boxes + IDs)
```bash
python detect_and_track.py --source 0 --save output/result.mp4
```

### 4) Sirf specific objects detect karna (COCO class IDs)
Example: person=0, car=2, dog=16
```bash
python detect_and_track.py --source 0 --classes 0 2
```

### 5) Headless mode (server/no display screen)
```bash
python detect_and_track.py --source video.mp4 --save output.mp4 --no-display
```

### Baaki useful options
```bash
python detect_and_track.py --help
```
- `--model` : yolov8n.pt (fastest) / yolov8s.pt / yolov8m.pt (zyada accurate, thoda slow)
- `--conf`  : confidence threshold (default 0.35)
- `--width` : processing se pehle frame resize karo (speed ke liye)
- `--max-age` : Deep SORT track kitne frames tak zinda rakhe bina detection ke

**Live window mein `q` key dabao quit karne ke liye.**

## Files is folder mein
- `detect_and_track.py` — main script (poora pipeline)
- `requirements.txt` — dependencies
- `README.md` — yeh file

## Note
Main ne yeh code container environment mein ek synthetic test video par pura run karke verify kiya hai (detection → tracking → save output) — end-to-end kaam kar raha hai. Real webcam/video par chalate waqt sirf itna dhyan rakhna: agar `--save` use karo to output folder khud ban jayega, alag se banane ki zaroorat nahi.

Agar assignment ke liye report/screenshots chahiye ho to bata dena, main un ke liye bhi help kar dunga.
