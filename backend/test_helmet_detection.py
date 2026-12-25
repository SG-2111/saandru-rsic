
import cv2

from app.services.helmet_detection_service import (
    HelmetDetectionService
)


IMAGE_PATH = "test_road.jpg"
OUTPUT_PATH = "helmet_detection_output.jpg"


frame = cv2.imread(IMAGE_PATH)

if frame is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )


detector = HelmetDetectionService()

detections = detector.detect_helmets(
    frame,
    confidence=0.45
)


print("\nSAANDRU HELMET DETECTION RESULTS")
print("================================")

helmet_count = 0
no_helmet_count = 0
unknown_count = 0

for detection in detections:

    print(detection)

    if detection["status"] == "WITH_HELMET":
        helmet_count += 1

    elif detection["status"] == "WITHOUT_HELMET":
        no_helmet_count += 1

    else:
        unknown_count += 1


annotated = detector.annotate_frame(
    frame,
    detections
)

cv2.imwrite(OUTPUT_PATH, annotated)


print("\nSUMMARY")
print("With helmet:", helmet_count)
print("Without helmet:", no_helmet_count)
print("Unknown:", unknown_count)

print("\nSaved:", OUTPUT_PATH)
