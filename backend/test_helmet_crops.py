
import cv2

from app.services.helmet_detection_service import (
    HelmetDetectionService
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Default test image
IMAGE_PATH = BASE_DIR / "test_road.jpg"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}\n"
        "Place your test image in the backend folder."
    )
print("Image dimensions:", frame.shape)

detector = HelmetDetectionService()

regions = {
    "helmeted_rider": (505, 215, 110, 110),
    "bald_rider": (630, 220, 150, 145)
}

for name, (x, y, w, h) in regions.items():

    crop = frame[y:y+h, x:x+w]

    if crop.size == 0:
        print("Invalid crop:", name)
        continue

    cv2.imwrite(f"{name}_crop.jpg", crop)

    detections = detector.detect_helmets(
        crop,
        confidence=0.15
    )

    print(f"\n{name.upper()}")
    print("================")

    for detection in detections:
        print(detection)

    annotated = detector.annotate_frame(
        crop,
        detections
    )

    cv2.imwrite(
        f"{name}_output.jpg",
        annotated
    )

print("\nCrop tests completed!")
