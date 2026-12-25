
import cv2

from app.services.helmet_detection_service import (
    HelmetDetectionService
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "test_road.jpg"

OUTPUT_PATH = "helmet_only_output.jpg"

frame = cv2.imread(str(IMAGE_PATH))

if frame is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}\n"
        "Place your test image in the backend folder."
    )

detector = HelmetDetectionService()

print("\nMODEL CLASS MAPPING:")
print(detector.model.names)

detections = detector.detect_helmets(
    frame,
    confidence=0.45
)

print("\nHELMET-ONLY RESULTS")
print("===================")

for detection in detections:
    print(
        detection["label"],
        detection["status"],
        detection["confidence"],
        detection["bbox"]
    )

annotated = detector.annotate_frame(
    frame,
    detections
)

cv2.imwrite(OUTPUT_PATH, annotated)

print("\nSaved:", OUTPUT_PATH)
