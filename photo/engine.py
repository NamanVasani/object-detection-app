"""Find and name things in one photo. Needs only numpy, OpenCV and onnxruntime, so it runs on small free servers.

Nothing here writes to disk: the photo and the results live only as long as the request.
"""
from pathlib import Path
import threading

import cv2
import numpy as np

from . import names

MODELS = Path(__file__).resolve().parent / "models"
HELMET_CLASSES = ["helmet", "no-helmet", "number-plate", "rider", "bike"]
# Helmet scores come from thresholds.json (calibrated on validation photos); plates and bikes only give context.
HELMET_LIMITS = {"helmet": 0.4995, "no-helmet": 0.3714, "number-plate": 0.35, "rider": 0.35, "bike": 0.35}
OBJECT_LIMIT = 0.35
EXTRA_LIMIT = 0.45
LOOK_LIMIT = 0.8  # on 48 Indian road photos few other vehicles reached this
LOOK_SURE = {"car": 0.8, "bus": 0.9}  # the first detector is right when it is this sure
FAINT_LIMIT, FAINT_LOOK = 0.2, 0.93  # a faint vehicle counts only when two looks both say auto-rickshaw
LOOK_SMALLEST, LOOK_MOST = 48, 12  # tiny cut-outs are guesses; the cap keeps a full car park quick
TWO_WHEELERS = {"motorcycle", "bike", "rider"}
CABINS = {"auto rickshaw", "car", "bus", "truck", "train", "tractor", "bullock cart", "cycle rickshaw"}


def letterbox(image, size):
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_w, new_h = round(width * scale), round(height * scale)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, left, top


def overlap(a, b, of_smaller=False):
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return shared / (min(area_a, area_b) if of_smaller else area_a + area_b - shared)


class Model:
    def __init__(self, path, labels, size):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 0
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.labels, self.size = labels, size

    def find(self, image, limit):
        canvas, scale, left, top = letterbox(image, self.size)
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = self.session.run(None, {self.input: tensor})[0][0].T
        scores = rows[:, 4:4 + len(self.labels)]
        best = scores.argmax(1)
        score = scores[np.arange(len(best)), best]
        keep = score > (min(limit.values()) if isinstance(limit, dict) else limit)
        rows, best, score = rows[keep], best[keep], score[keep]
        if not len(rows):
            return []
        x, y, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack([(x - w / 2 - left) / scale, (y - h / 2 - top) / scale, w / scale, h / scale], 1)
        chosen = cv2.dnn.NMSBoxesBatched(boxes.tolist(), score.tolist(), best.tolist(), 0.0, 0.5)
        height, width = image.shape[:2]
        found = []
        for i in np.array(chosen).flatten():
            label = self.labels[best[i]]
            if score[i] < (limit[label] if isinstance(limit, dict) else limit):
                continue
            bx, by, bw, bh = boxes[i]
            box = [int(max(0, bx)), int(max(0, by)), int(min(width, bx + bw)), int(min(height, by + bh))]
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                found.append({"word": label, "score": float(score[i]), "box": box})
        return found


def one_name_each(found, limit=0.6):
    """The same thing can match two words (car and truck). Keep the surer one."""
    kept = []
    for item in sorted(found, key=lambda one: -one["score"]):
        if all(overlap(item["box"], other["box"]) < limit or "person" in (item["word"], other["word"])
               and item["word"] != other["word"] for other in kept):
            kept.append(item)
    return kept


def on_two_wheeler(head, vehicles):
    """A bare head matters only on a motorbike or scooter, never for people walking or sitting in a cabin."""
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    for item in vehicles:
        x1, y1, x2, y2 = item["box"]
        if item["word"] in CABINS and x1 < cx < x2 and y1 < cy < y2:
            return False
    for item in vehicles:
        if item["word"] in TWO_WHEELERS:
            x1, y1, x2, y2 = item["box"]
            side, tall = (x2 - x1) * 0.15, y2 - y1
            if x1 - side < cx < x2 + side and y1 - 1.1 * tall < cy < y1 + 0.6 * tall:
                return True
    return False


class SecondLook:
    """Compares a cut-out picture with written names and returns each name's share (they add up to 1)."""

    def __init__(self, path, text):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.text = np.load(text)

    def name(self, crop):
        size, (height, width) = 224, crop.shape[:2]
        scale = size / min(height, width)
        crop = cv2.resize(crop, (max(size, round(width * scale)), max(size, round(height * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        top, left = (crop.shape[0] - size) // 2, (crop.shape[1] - size) // 2
        rgb = crop[top:top + size, left:left + size, ::-1].astype(np.float32) / 255
        rgb = (rgb - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        seen = self.session.run(None, {"image": rgb.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        likeness = 100 * (self.text @ (seen / np.linalg.norm(seen)))
        share = np.exp(likeness - likeness.max())
        share /= share.sum()
        totals = dict.fromkeys(names.LOOK, 0.0)
        for word, part in zip(names.LOOK_WORDS, share, strict=True):
            totals[word] += float(part)
        return totals


class PhotoCheck:
    def __init__(self, objects=None, extras=None, helmets=None, look=None):
        self._objects, self._extras, self._helmets, self._look = objects, extras, helmets, look
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._look is None:
                self._look = SecondLook(MODELS / "look.onnx", MODELS / "look-text.npy")
            if self._extras is None:
                self._extras = Model(MODELS / "extras.onnx", names.WORDS, 640)
            if self._objects is None:
                self._objects = Model(MODELS / "objects.onnx", names.COCO_NAMES, 640)
            if self._helmets is None:
                self._helmets = Model(MODELS / "helmet.onnx", HELMET_CLASSES, 800)
        return self

    def look_again(self, image, objects):
        vehicles = [item for item in objects if item["word"] in names.LOOK_AGAIN | names.LOOK_CARTS
                    and min(item["box"][2] - item["box"][0], item["box"][3] - item["box"][1]) >= LOOK_SMALLEST]
        vehicles.sort(key=lambda item: -(item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1]))
        wrong = []
        for item in vehicles[:LOOK_MOST]:
            faint = item["word"] in names.LOOK_AGAIN and item["score"] < OBJECT_LIMIT
            if item["score"] >= LOOK_SURE.get(item["word"], 2):
                continue
            x1, y1, x2, y2 = item["box"]
            pad = int(0.05 * max(x2 - x1, y2 - y1))
            shares = self._look.name(image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad])
            if faint:
                tight = self._look.name(image[y1:y2, x1:x2])["auto rickshaw"]
                if min(shares["auto rickshaw"], tight) >= FAINT_LOOK:
                    item.update(word="auto rickshaw", score=min(shares["auto rickshaw"], tight))
                else:
                    wrong.append(id(item))
                continue
            word = max(shares, key=shares.get)
            cart = item["word"] in names.LOOK_CARTS
            if shares[word] >= LOOK_LIMIT and (word == "auto rickshaw" or cart and word == "cycle rickshaw"):
                item.update(word=word, score=shares[word])
            elif cart and word != item["word"]:
                wrong.append(id(item))  # two models disagree, so say nothing rather than guess
        return [item for item in objects if id(item) not in wrong
                and not (item["word"] in names.LOOK_AGAIN and item["score"] < OBJECT_LIMIT)]

    def check(self, image, mode="everything", groups=()):
        self.load()
        objects = one_name_each([item for item in self._objects.find(image, FAINT_LIMIT)
                                 if item["score"] >= OBJECT_LIMIT or item["word"] in names.LOOK_AGAIN])
        if mode != "cctv" or set(names.EXTRA) & self.wanted(mode, groups):
            extras = [item for item in self._extras.find(image, EXTRA_LIMIT) if item["word"] in names.EXTRA]
            objects = one_name_each(objects + extras)
        objects = one_name_each(self.look_again(image, objects))
        heads = self._helmets.find(image, HELMET_LIMITS)
        around = objects + heads
        wanted = self.wanted(mode, groups)
        kept = []
        for item in objects + [one for one in heads if one["word"] in names.HELMET_SHOWN]:
            if item["word"] not in wanted:
                continue
            if item["word"] == "no-helmet" and not on_two_wheeler(item["box"], around):
                continue
            kept.append({"name": names.shown(item["word"]), "score": round(item["score"], 2), "box": item["box"]})
        # Read order: big things first inside each name, names with most things first.
        totals = {}
        for item in kept:
            totals[item["name"]] = totals.get(item["name"], 0) + 1
        kept.sort(key=lambda one: (-totals[one["name"]], one["name"],
                                   -(one["box"][2] - one["box"][0]) * (one["box"][3] - one["box"][1])))
        return kept

    @staticmethod
    def wanted(mode, groups):
        if mode == "everything":
            return names.ALL | set(names.HELMET_SHOWN)
        if mode == "traffic":
            return set(names.TRAFFIC)
        if mode == "cctv":
            return {word for group in groups for word in names.GROUPS.get(group, ())}  # never "no-helmet"
        raise ValueError("Unknown place")
