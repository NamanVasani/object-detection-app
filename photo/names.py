"""What the photo check can find, the name shown to people, and the group it belongs to."""

# The 80 things the everyday model knows, in its own order.
from cctv.objects import COCO_NAMES

ELECTRONIC = {"tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "printer", "speaker", "camera"}
VEHICLES = {"auto rickshaw", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "bullock cart", "cycle rickshaw", "tractor"}
ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
           "buffalo", "goat", "monkey", "camel"}
BAGS = {"backpack", "handbag", "suitcase"}
STREET = {"traffic light", "fire hydrant", "stop sign", "parking meter", "bench"}

# Common in India but unknown to the everyday model; a second model looks for these words.
EXTRA = ("bullock cart", "tractor", "buffalo", "goat", "monkey", "camel", "ceiling fan", "gas cylinder",
         "printer", "speaker", "camera", "bucket")
WORDS = [*EXTRA, *COCO_NAMES]  # the everyday names are given too, so a bus is not forced into an extra name

HELMET_SHOWN = {"helmet": "Helmet", "no-helmet": "No helmet", "number-plate": "Number plate"}
ALL = {*COCO_NAMES, *EXTRA, "auto rickshaw", "cycle rickshaw"}
GROUPS = {
    "Person": {"person"}, "Vehicles": VEHICLES, "Animals": ANIMALS, "Bags": BAGS, "Electronic": ELECTRONIC,
    "Home things": ALL - VEHICLES - ANIMALS - BAGS - ELECTRONIC - STREET - {"person"},
    "Helmet": {"helmet"}, "Number plate": {"number-plate"},
}
TRAFFIC = {"person", "traffic light", "stop sign", "cow", "buffalo", "dog", *VEHICLES, *HELMET_SHOWN}
CCTV_DEFAULT = ("Person", "Vehicles", "Bags")


def shown(word):
    if word in ELECTRONIC:
        return "Electronic"
    return HELMET_SHOWN.get(word) or {"auto rickshaw": "Auto-rickshaw"}.get(word) or word.capitalize()


# A second look at each vehicle cut-out: the everyday model calls an auto-rickshaw a car or a truck.
LOOK_AGAIN = {"car", "truck", "bus", "motorcycle", "train"}
LOOK_CARTS = {"bullock cart", "tractor"}  # the second model sometimes uses these words for rickshaws
LOOK = {
    "auto rickshaw": ["a photo of an auto rickshaw, a three-wheeled tuk-tuk", "the back of a green and yellow auto rickshaw",
                      "a yellow and black auto rickshaw on a street in India", "the side of a parked auto rickshaw",
                      "a three-wheeled taxi with a canvas roof"],
    "car": ["a photo of a car", "the back of a car", "a white van", "a yellow Ambassador taxi car"],
    "bus": ["a photo of a bus", "the front of a city bus", "the side of a bus", "a yellow bus"],
    "truck": ["a photo of a truck", "a decorated Indian truck", "a pickup truck", "the front of a yellow truck"],
    "motorcycle": ["a photo of a motorcycle", "a parked scooter"],
    "bicycle": ["a photo of a bicycle"],
    "bullock cart": ["a photo of a bullock cart pulled by oxen"],
    "cycle rickshaw": ["a photo of a cycle rickshaw with pedals"],
    "tractor": ["a photo of a tractor"],
    "": ["a road", "a building", "a signboard"],
}
LOOK_WORDS = [word for word, texts in LOOK.items() for _ in texts]
LOOK_TEXT = [text for texts in LOOK.values() for text in texts]
