
import cv2

from app.services.helmet_detection_service import (
    HelmetDetectionService
)

IMAGE_PATH = "frame_to_select.jpg"

frame = cv2.imread(IMAGE_PATH)

if frame is None:
    raise FileNotFoundError(IMAGE_PATH)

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
