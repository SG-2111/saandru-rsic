
import cv2
from app.services.detection_service import DetectionService
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "uploads" / "video_test1.mp4"

OUTPUT_PATH = "tracking_output.mp4"

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError("Could not open input video")

detector = DetectionService()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

frame_number = 0

unique_motorcycle_ids = set()
unique_person_ids = set()

total_motorcycle_detections = 0
total_person_detections = 0

frames_with_motorcycles = 0
frames_without_motorcycles = 0

print("Starting Saandru tracking...")

while True:

    success, frame = cap.read()

    if not success:
        break

    detections = detector.track_objects(
        frame,
        confidence=0.25
    )

    motorcycles = [
    d for d in detections
    if d["label"] == "Motorcycle"
    ]
    
    people = [
    d for d in detections
    if d["label"] == "Person"
    ]
    
    total_motorcycle_detections += len(motorcycles)
    total_person_detections += len(people)
    
    if motorcycles:
        frames_with_motorcycles += 1
    
    else:
        frames_without_motorcycles += 1


    for detection in detections:

        track_id = detection["track_id"]

        if detection["label"] == "Motorcycle":
            unique_motorcycle_ids.add(track_id)

        elif detection["label"] == "Person":
            unique_person_ids.add(track_id)

    annotated = detector.annotate_frame(
        frame,
        detections
    )

    out.write(annotated)

    frame_number += 1

    if frame_number % 30 == 0:
        print(f"Processed {frame_number} frames")

cap.release()
out.release()

print("\nSAANDRU TRACKING RESULTS")
print("========================")
print("Frames processed:", frame_number)
print("Unique motorcycle IDs:", unique_motorcycle_ids)
print("Unique person IDs:", unique_person_ids)

print("Total motorcycle detections:", total_motorcycle_detections)
print("Total person detections:", total_person_detections)

print("Frames with motorcycles:", frames_with_motorcycles)
print("Frames without motorcycles:", frames_without_motorcycles)

print("\nTracking video saved:", OUTPUT_PATH)
