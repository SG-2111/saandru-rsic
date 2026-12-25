from pathlib import Path
from app.services.detection_service import DetectionService

import cv2

BASE_DIR = Path(__file__).resolve().parent

# Default test image
IMAGE_PATH = BASE_DIR / "test_road.jpg"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}\n"
        "Place your test image in the backend folder."
    )
    
detector = DetectionService()

detections = detector.detect_objects(
    frame,
    confidence=0.17
)

print("\nSAANDRU DETECTION RESULTS")
print("=========================")

motorcycle_count = 0
person_count = 0

for detection in detections:

    print(detection)

    if detection["label"] == "Motorcycle":
        motorcycle_count += 1

    elif detection["label"] == "Person":
        person_count += 1

annotated = detector.annotate_frame(
    frame,
    detections
)

cv2.imwrite("detection_output.jpg", annotated)

print("\nSUMMARY")
print("Motorcycles:", motorcycle_count)
print("People:", person_count)

print("\nAnnotated image saved successfully.")
