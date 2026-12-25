
import cv2

from app.services.detection_service import DetectionService
from app.services.helmet_detection_service import HelmetDetectionService
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "uploads" / "video_test1.mp4"
OUTPUT_PATH = "person_helmet_output.mp4"

vehicle_detector = DetectionService()
helmet_detector = HelmetDetectionService()

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

frame_number = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Track people and motorcycles
    vehicle_detections = vehicle_detector.track_objects(
        frame,
        confidence=0.25
    )

    annotated = vehicle_detector.annotate_frame(
        frame,
        vehicle_detections
    )

    for person in vehicle_detections:

        if person["label"] != "Person":
            continue

        result = helmet_detector.detect_for_person(
            frame,
            person["bbox"],
            confidence=0.25
        )

        if result is None:
            continue

        x1, y1, x2, y2 = result["head_bbox"]

        status = result["status"]
        confidence = result["confidence"]

        color = (
            (0, 255, 0)
            if status == "WITH_HELMET"
            else (0, 0, 255)
            if status == "WITHOUT_HELMET"
            else (0, 165, 255)
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        track_id = person.get("track_id")

        label = (
            f"Person {track_id}: {status} {confidence:.2f}"
            if track_id is not None
            else f"Person: {status} {confidence:.2f}"
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2
        )

    out.write(annotated)

    frame_number += 1

    if frame_number % 30 == 0:
        print("Processed:", frame_number)


cap.release()
out.release()

print("\nSaandru person-specific helmet test completed.")
print("Frames processed:", frame_number)
print("Output:", OUTPUT_PATH)
