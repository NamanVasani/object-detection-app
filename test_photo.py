import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from photo import names, server
from photo.engine import PhotoCheck


class Finds:
    def __init__(self, *items):
        self.items = [{"word": word, "score": score, "box": box} for word, score, box in items]

    def find(self, image, limit):
        return [dict(item) for item in self.items if isinstance(limit, dict) or item["score"] >= limit]


class Looks:
    def __init__(self, auto):
        self.auto = auto

    def name(self, crop):
        return {**dict.fromkeys(names.LOOK, 0.0), "auto rickshaw": self.auto, "car": 1 - self.auto}


def checker(objects=(), extras=(), heads=(), auto=0.0):
    check = PhotoCheck()
    check.load = lambda: check
    check._objects, check._extras, check._helmets = Finds(*objects), Finds(*extras), Finds(*heads)
    check._look = Looks(auto)
    return check


def found(check, mode="everything", groups=()):
    return sorted(item["name"] for item in check.check(np.zeros((600, 800, 3), np.uint8), mode, groups))


BIKE, RIDER = [100, 300, 300, 500], [170, 210, 220, 260]
WALKER = [600, 100, 640, 140]


class PhotoCheckTest(unittest.TestCase):
    def test_auto_rickshaw_gets_its_own_name(self):
        self.assertEqual(found(checker([("truck", .6, BIKE)], auto=.95)), ["Auto-rickshaw"])
        self.assertEqual(found(checker([("truck", .6, BIKE)], auto=.5)), ["Truck"])

    def test_a_sure_car_stays_a_car(self):
        self.assertEqual(found(checker([("car", .9, BIKE)], auto=.99)), ["Car"])

    def test_faint_vehicles_count_only_as_auto_rickshaws(self):
        self.assertEqual(found(checker([("car", .25, BIKE)], auto=.99)), ["Auto-rickshaw"])
        self.assertEqual(found(checker([("car", .25, BIKE)], auto=.1)), [])

    def test_laptop_and_phone_are_electronic(self):
        self.assertEqual(found(checker([("laptop", .8, BIKE), ("cell phone", .8, WALKER)])), ["Electronic", "Electronic"])

    def test_no_helmet_is_for_riders_only(self):
        check = checker([("motorcycle", .8, BIKE)], heads=[("no-helmet", .8, RIDER), ("no-helmet", .8, WALKER)])
        self.assertEqual(found(check, "traffic"), ["Motorcycle", "No helmet"])

    def test_other_cctv_shows_only_what_was_chosen_and_never_no_helmet(self):
        check = checker([("motorcycle", .8, BIKE), ("laptop", .8, WALKER)], heads=[("no-helmet", .8, RIDER)])
        self.assertEqual(found(check, "cctv", ["Electronic"]), ["Electronic"])
        self.assertNotIn("No helmet", found(check, "cctv", list(names.GROUPS)))


class PhotoSiteTest(unittest.TestCase):
    def setUp(self):
        self.old, server.checker = server.checker, checker([("truck", .6, BIKE)], auto=.95)
        self.client = TestClient(server.app)

    def tearDown(self):
        server.checker = self.old

    def jpg(self, width=800, height=600):
        return cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()

    def test_photo_is_checked(self):
        reply = self.client.post("/api/check?place=traffic", content=self.jpg()).json()
        self.assertEqual((reply["width"], reply["found"][0]["name"]), (800, "Auto-rickshaw"))

    def test_bad_requests_get_a_plain_message(self):
        for url, body, code in (("/api/check", b"not a photo", 400), ("/api/check?place=moon", self.jpg(), 400),
                                ("/api/check?place=cctv", self.jpg(), 400), ("/api/check", b"x" * (server.MAX_BYTES + 1), 413)):
            reply = self.client.post(url, content=body)
            self.assertEqual(reply.status_code, code)
            self.assertIn("error", reply.json())

    def test_huge_photo_is_refused_before_it_is_opened(self):
        small = self.jpg()
        at = small.index(b"\xff\xc0")
        huge = small[:at + 5] + (60000).to_bytes(2, "big") * 2 + small[at + 9:]
        hidden = small[:2] + b"\x00\x00" + huge[2:]  # stray bytes must not hide the size
        padded = small[:2] + b"\xff\xff\xff" + huge[2:]
        for body in (huge, hidden, padded):
            self.assertIsNone(server.read_photo(body))
            self.assertEqual(self.client.post("/api/check", content=body).status_code, 400)

    def test_pages_and_safety_headers(self):
        for path in ("/", "/credits.html", "/app.js", "/samples/road.jpg"):
            reply = self.client.get(path)
            self.assertEqual(reply.status_code, 200, path)
            self.assertIn("default-src 'self'", reply.headers["content-security-policy"])


if __name__ == "__main__":
    unittest.main()
