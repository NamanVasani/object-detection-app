"""Names 80 everyday things (people, vehicles, animals, household items) with a free pretrained COCO model.

Off by default. An admin turns it on from the Live page; HELMET_CCTV_OBJECTS=1 makes "on" the starting value.
Weights (default yolo11s.pt, override with HELMET_CCTV_MODEL) are downloaded by ultralytics on first use and
are never committed. It names the kind of thing only: it never recognises who a person is.
Note: COCO has no auto-rickshaw class, so auto-rickshaws are usually reported as "car" or
"motorcycle" (or missed) until a custom model is trained.
"""
import os
import statistics
import threading
from collections import Counter, deque

ENV_FLAG = "HELMET_CCTV_OBJECTS"
MODEL_NAME = os.environ.get("HELMET_CCTV_MODEL", "yolo11s.pt")
SETTING = "objects"

# All 80 COCO names in id order.
COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)
ALL_IDS = tuple(range(len(COCO_NAMES)))

# The few classes that zones and night watch use (COCO id -> name). "cow" is the only cattle class COCO has.
CCTV_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
    15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    24: "backpack", 26: "handbag", 28: "suitcase",
}
NAME_TO_ID = {name: index for index, name in enumerate(COCO_NAMES)}
OBJECT_COLOR = (255, 170, 240)  # light pink (BGR): distinct from every helmet-model colour


def enabled():
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def load_enabled(root):
    """The admin's saved choice; the environment flag is only the starting value."""
    from event_store import get_setting
    saved = get_setting(root, SETTING, None)
    return bool(saved["enabled"]) if isinstance(saved, dict) and "enabled" in saved else enabled()


def save_enabled(root, value):
    from event_store import set_setting
    if not isinstance(value, bool):
        raise ValueError("enabled must be true or false")
    set_setting(root, SETTING, {"enabled": value})
    return value


def overlap(a, b):
    """Shared area of two boxes divided by their combined area (0 to 1)."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def without_repeats(objects, helmet_boxes, limit=0.6):
    """Objects to draw: skip those the helmet model already marks (its "bike" is our "motorcycle")."""
    same = {"person": {"rider"}, "motorcycle": {"bike"}, "bicycle": {"bike"}}
    return [item for item in objects if not any(
        box["class_name"] in same.get(item["class_name"], ()) and overlap(item["bbox"], box["box"]) > limit
        for box in helmet_boxes)]


class SteadyCounts:
    """Middle count of the last few pictures, so one missed picture does not make the numbers jump."""

    def __init__(self, size=5):
        self.recent = deque(maxlen=size)

    def update(self, objects):
        self.recent.append(Counter(item["class_name"] for item in objects))
        names = {name for counts in self.recent for name in counts}
        counts = {name: int(statistics.median_high([seen[name] for seen in self.recent])) for name in names}
        return dict(sorted(((name, n) for name, n in counts.items() if n), key=lambda pair: (-pair[1], pair[0])))

    def clear(self):
        self.recent.clear()


def _class_ids(classes):
    """Accept names or COCO ids; None means every CCTV class. Unknown names (e.g. auto-rickshaw) are skipped."""
    if classes is None:
        return sorted(CCTV_CLASSES)
    ids = set()
    for item in classes:
        if isinstance(item, int):
            ids.add(item)
        elif item in NAME_TO_ID:
            ids.add(NAME_TO_ID[item])
    return sorted(ids)


def _parse(result, names):
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.tolist()
    ids = boxes.id.tolist() if getattr(boxes, "id", None) is not None else [None] * len(xyxy)
    out = []
    for box, conf, label, track in zip(xyxy, boxes.conf.tolist(), boxes.cls.tolist(), ids, strict=True):
        label = int(label)
        out.append({
            "class_name": str(names.get(label, COCO_NAMES[label] if label < len(COCO_NAMES) else label)),
            "confidence": round(float(conf), 3),
            "bbox": [int(round(v)) for v in box],
            "track_id": None if track is None else int(track),
        })
    return out


class ObjectDetector:
    """One detector per video source so ByteTrack ids from different cameras never mix."""

    def __init__(self, model=None, model_name=MODEL_NAME, track=True, run=None):
        self._model, self.model_name, self.track = model, model_name, track
        self.run = run or (lambda call, *args, **kwargs: call(*args, **kwargs))  # app.run_model picks the GPU
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO  # lazy: nothing loads or downloads unless the feature is used
            self._model = YOLO(self.model_name)
        return self._model

    def detect(self, frame, classes=None, conf=0.35):
        ids = _class_ids(classes)
        if not ids:
            return []
        with self._lock:
            model = self.model
            kwargs = dict(conf=conf, classes=ids, verbose=False)
            if self.track:
                result = self.run(model.track, frame, persist=True, tracker="bytetrack.yaml", **kwargs)[0]
            else:
                result = self.run(model.predict, frame, **kwargs)[0]
        names = getattr(result, "names", None) or getattr(model, "names", None) or {}
        if not isinstance(names, dict):
            names = dict(enumerate(names))
        return _parse(result, names)


_default = None
_default_lock = threading.Lock()


def detect_objects(frame, classes=None, conf=0.35, detector=None):
    """Detect CCTV objects: [{"class_name", "confidence", "bbox": [x1, y1, x2, y2], "track_id" (or None)}]."""
    global _default
    if detector is None:
        with _default_lock:
            if _default is None:
                _default = ObjectDetector()
            detector = _default
    return detector.detect(frame, classes=classes, conf=conf)


def draw_objects(frame, objects):
    """Boxes with a filled, readable name under them, so helmet labels above boxes stay clear."""
    import cv2
    scale = max(0.5, frame.shape[1] / 1900)
    for item in objects:
        x1, y1, x2, y2 = item["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), OBJECT_COLOR, max(1, round(scale * 2)))
        label = f"{item['class_name'].capitalize()} {item['confidence']:.2f}"
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        bottom = min(frame.shape[0], y2 + height + 10)
        cv2.rectangle(frame, (x1, bottom - height - 10), (x1 + width + 8, bottom), OBJECT_COLOR, -1)
        cv2.putText(frame, label, (x1 + 4, bottom - 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return frame
