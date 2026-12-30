import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

import app
from cctv import objects
from dashboard import DashboardServer
from test_server_features import Client


class _T:
    def __init__(self, rows):
        self._rows = rows

    def tolist(self):
        return self._rows


class _Boxes:
    def __init__(self, xyxy, conf, cls, ids=None):
        self.xyxy, self.conf, self.cls = _T(xyxy), _T(conf), _T(cls)
        self.id = None if ids is None else _T(ids)

    def __len__(self):
        return len(self.xyxy.tolist())


class _Result:
    names = {0: "person", 2: "car", 19: "cow"}

    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    names = _Result.names

    def __init__(self, boxes):
        self.boxes, self.calls = boxes, []

    def track(self, frame, **kwargs):
        self.calls.append(("track", kwargs))
        return [_Result(self.boxes)]

    def predict(self, frame, **kwargs):
        self.calls.append(("predict", kwargs))
        return [_Result(self.boxes)]


FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


class DetectObjectsTest(unittest.TestCase):
    def test_output_format(self):
        model = FakeModel(_Boxes([[1.2, 2.6, 30.4, 40.5], [5, 5, 9, 9]], [0.9, 0.5], [0, 19], [7, 8]))
        out = objects.detect_objects(FRAME, detector=objects.ObjectDetector(model=model))
        self.assertEqual(out[0], {"class_name": "person", "confidence": 0.9, "bbox": [1, 3, 30, 40], "track_id": 7})
        self.assertEqual(out[1]["class_name"], "cow")
        self.assertEqual(set(out[1]), {"class_name", "confidence", "bbox", "track_id"})
        kind, kwargs = model.calls[0]
        self.assertEqual(kind, "track")
        self.assertEqual(kwargs["conf"], 0.35)
        self.assertEqual(kwargs["classes"], sorted(objects.CCTV_CLASSES))

    def test_untracked_ids_are_none_and_predict_mode(self):
        model = FakeModel(_Boxes([[0, 0, 4, 4]], [0.6], [2]))
        out = objects.ObjectDetector(model=model, track=False).detect(FRAME, classes=["car", 0], conf=0.5)
        self.assertIsNone(out[0]["track_id"])
        self.assertEqual(model.calls[0][0], "predict")
        self.assertEqual(model.calls[0][1]["classes"], [0, 2])

    def test_unknown_class_names_skip_model(self):
        model = FakeModel(_Boxes([], [], []))
        self.assertEqual(objects.ObjectDetector(model=model).detect(FRAME, classes=["auto-rickshaw"]), [])
        self.assertEqual(model.calls, [])

    def test_empty_result(self):
        self.assertEqual(objects.ObjectDetector(model=FakeModel(_Boxes([], [], []))).detect(FRAME), [])

    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(objects.enabled())
        with mock.patch.dict(os.environ, {"HELMET_CCTV_OBJECTS": "1"}):
            self.assertTrue(objects.enabled())

    def test_draw_objects(self):
        frame = FRAME.copy()
        objects.draw_objects(frame, [{"class_name": "dog", "confidence": 0.8, "bbox": [10, 10, 50, 50], "track_id": 3}])
        self.assertTrue(frame.any())

    def test_eighty_names(self):
        self.assertEqual(len(set(objects.COCO_NAMES)), 80)
        for index, name in objects.CCTV_CLASSES.items():
            self.assertEqual(objects.COCO_NAMES[index], name)
        model = FakeModel(_Boxes([[0, 0, 4, 4]], [0.6], [67]))
        out = objects.ObjectDetector(model=model).detect(FRAME, classes=objects.ALL_IDS)
        self.assertEqual(out[0]["class_name"], "cell phone")
        self.assertEqual(model.calls[0][1]["classes"], list(range(80)))

    def test_repeats_are_not_drawn_twice(self):
        person = {"class_name": "person", "bbox": [0, 0, 100, 200]}
        bus = {"class_name": "bus", "bbox": [0, 0, 100, 200]}
        rider = {"class_name": "rider", "box": [2, 0, 100, 198]}
        self.assertEqual(objects.without_repeats([person, bus], [rider]), [bus])
        self.assertEqual(objects.without_repeats([person], [{"class_name": "rider", "box": [300, 0, 400, 90]}]), [person])

    def test_counts_stay_steady_when_one_picture_misses(self):
        steady, two, one = objects.SteadyCounts(), [{"class_name": "car"}] * 2, [{"class_name": "car"}]
        steady.update(two)
        steady.update(two)
        self.assertEqual(steady.update(one), {"car": 2})
        for _ in range(5):
            counts = steady.update([])
        self.assertEqual(counts, {})


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_choice_is_saved_and_beats_the_flag(self):
        with mock.patch.dict(os.environ, {"HELMET_CCTV_OBJECTS": "1"}):
            self.assertTrue(objects.load_enabled(self.temp.name))
            objects.save_enabled(self.temp.name, False)
            self.assertFalse(objects.load_enabled(self.temp.name))
        with self.assertRaises(ValueError):
            objects.save_enabled(self.temp.name, "yes")

    def pipeline(self, detector):
        dashboard = mock.MagicMock(storage=self.temp.name, show_objects=True, intrusion=None, zones=None, objects_error=None)
        model = mock.MagicMock()
        empty = mock.patch.object(app, "read_detections", return_value=[])
        faces = mock.patch.object(app, "detect_faces", return_value=[])
        for patch in (empty, faces, mock.patch.object(app, "ObjectDetector", return_value=detector)):
            patch.start()
            self.addCleanup(patch.stop)
        return app.SourcePipeline("browser", model, None, {}), dashboard

    def test_switch_controls_names_and_counts(self):
        car = {"class_name": "car", "confidence": 0.9, "bbox": [5, 5, 60, 60], "track_id": 1}
        detector = mock.MagicMock()
        detector.detect.return_value = [car]
        pipeline, dashboard = self.pipeline(detector)
        pipeline.process(FRAME.copy(), {}, dashboard)
        sent = dashboard.update_detections.call_args[0][1]
        self.assertEqual(sent["counts"], {"car": 1})
        self.assertEqual(sent["objects"], [{"label": "car", "box": [5, 5, 60, 60], "confidence": 0.9}])
        self.assertEqual(detector.detect.call_args[1]["classes"], objects.ALL_IDS)
        dashboard.show_objects = False
        pipeline.process(FRAME.copy(), {}, dashboard)
        sent = dashboard.update_detections.call_args[0][1]
        self.assertEqual((sent["counts"], sent["objects"], detector.detect.call_count), ({}, [], 1))

    def test_a_failure_never_stops_helmet_detection_and_recovers(self):
        detector = mock.MagicMock()
        detector.detect.side_effect = [OSError("no internet"), []]
        pipeline, dashboard = self.pipeline(detector)
        with mock.patch.object(app.traceback, "print_exc"):
            pipeline.process(FRAME.copy(), {}, dashboard)
        self.assertIn("internet", dashboard.objects_error)
        pipeline.process(FRAME.copy(), {}, dashboard)
        self.assertEqual(detector.detect.call_count, 1, "waits before trying again")
        pipeline.objects_failed_at = time.monotonic() - 61
        pipeline.process(FRAME.copy(), {}, dashboard)
        self.assertIsNone(dashboard.objects_error)
        self.assertEqual(dashboard.update_detections.call_count, 3)

    def test_only_an_admin_can_switch_and_status_reports_counts(self):
        server = DashboardServer(port=0, storage=self.temp.name, require_auth=True).start()
        self.addCleanup(server.close)
        base = f"http://127.0.0.1:{server.port}"
        admin, viewer = Client(base), Client(base)
        self.assertEqual(admin.status_of("/api/settings/objects", {"enabled": True}, method="PUT"), 401)
        admin.call("/api/setup", {"username": "admin", "password": "correct horse battery"})
        admin.call("/api/users", {"username": "viewer1", "password": "viewer password", "role": "viewer"})
        viewer.call("/api/login", {"username": "viewer1", "password": "viewer password"})
        self.assertEqual(viewer.status_of("/api/settings/objects", {"enabled": True}, method="PUT"), 403)
        self.assertEqual(admin.status_of("/api/settings/objects", {"enabled": "yes"}, method="PUT"), 400)
        self.assertFalse(viewer.call("/api/status")["objects"]["enabled"])
        admin.call("/api/settings/objects", {"enabled": True}, method="PUT")
        server.update_detections("browser", {"counts": {"person": 2}, "at": time.time()})
        server.update_detections("camera:old", {"counts": {"car": 1}, "at": time.time() - 60})
        self.assertEqual(viewer.call("/api/status")["objects"],
                         {"enabled": True, "error": None, "counts": {"browser": {"person": 2}}})
        self.assertTrue(objects.load_enabled(self.temp.name))


if __name__ == "__main__":
    unittest.main()
