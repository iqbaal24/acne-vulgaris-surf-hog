"""Class names the model was trained on.

Order matters: the index in this list is the class id used by YOLO, so it must
match the order used when the dataset was exported for training.
"""

ACNE_CLASSES = [
    "blackhead",
    "nodule",
    "papule",
    "pustule",
    "whitehead",
]

# Display names for the UI (Indonesian), keyed by model label.
DISPLAY_NAMES = {
    "blackhead": "Komedo hitam",
    "whitehead": "Komedo putih",
    "papule": "Papula",
    "pustule": "Pustula",
    "nodule": "Nodul",
    "cyst": "Kista",
}


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label.capitalize())
