
import cv2
from app.services.detection_service import DetectionService

image_path = "test_road.jpg"

frame = cv2.imread(image_path)

if frame is None:
    raise FileNotFoundError("Could not load test_road.jpg")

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
