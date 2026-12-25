
import cv2

from app.services.helmet_detection_service import (
    HelmetDetectionService
)

IMAGE_PATH = "test_road.jpg"
OUTPUT_PATH = "helmet_only_output.jpg"

frame = cv2.imread(IMAGE_PATH)

if frame is None:
    raise FileNotFoundError(IMAGE_PATH)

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
