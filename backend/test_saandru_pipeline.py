
import cv2

from app.services.detection_service import DetectionService
from app.services.helmet_detection_service import HelmetDetectionService
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "uploads" / "video_test1.mp4"
OUTPUT_PATH = "saandru_combined_output.mp4"


# Initialize both models only once
vehicle_detector = DetectionService()
helmet_detector = HelmetDetectionService()


cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )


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

if not out.isOpened():
    raise RuntimeError("Could not create output video")


frame_number = 0

total_motorcycles = 0
total_people = 0

total_with_helmet = 0
total_without_helmet = 0
total_unknown = 0

frames_with_no_helmet_detection = 0

print("\nSAANDRU PIPELINE STARTED")
print("========================")


while True:

    success, frame = cap.read()

    if not success:
        break

    # STEP 1: Motorcycle and person tracking
    vehicle_detections = vehicle_detector.track_objects(
        frame,
        confidence=0.25
    )

    # STEP 2: Independent helmet detection
    helmet_detections = helmet_detector.detect_helmets(
        frame,
        confidence=0.25
    )

    # STEP 3: Count vehicle detections
    for detection in vehicle_detections:

        if detection["label"] == "Motorcycle":
            total_motorcycles += 1

        elif detection["label"] == "Person":
            total_people += 1

    # STEP 4: Count helmet detections
    frame_has_no_helmet = False

    for detection in helmet_detections:

        status = detection["status"]

        if status == "WITH_HELMET":
            total_with_helmet += 1

        elif status == "WITHOUT_HELMET":
            total_without_helmet += 1
            frame_has_no_helmet = True

        else:
            total_unknown += 1

    if frame_has_no_helmet:
        frames_with_no_helmet_detection += 1

    # STEP 5: Annotate vehicle tracking
    annotated = vehicle_detector.annotate_frame(
        frame,
        vehicle_detections
    )

    # STEP 6: Annotate helmet detections
    annotated = helmet_detector.annotate_frame(
        annotated,
        helmet_detections
    )

    # STEP 7: Save output frame
    out.write(annotated)

    frame_number += 1

    if frame_number % 30 == 0:
        print(f"Processed {frame_number} frames")


cap.release()
out.release()


print("\nSAANDRU FINAL REPORT")
print("====================")

print("Frames processed:", frame_number)

print("Motorcycle detections:", total_motorcycles)
print("Person detections:", total_people)

print("With helmet detections:", total_with_helmet)
print("Without helmet detections:", total_without_helmet)
print("Unknown helmet detections:", total_unknown)

print(
    "Frames with no-helmet detections:",
    frames_with_no_helmet_detection
)

print("\nOutput saved:", OUTPUT_PATH)
