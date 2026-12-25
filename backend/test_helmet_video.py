
import cv2

from app.services.helmet_detection_service import (
    HelmetDetectionService
)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "uploads" / "video_test1.mp4"
OUTPUT_PATH = "helmet_video_output.mp4"

# Initialize helmet detector
detector = HelmetDetectionService()

# Open video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

# Video properties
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

# Statistics
frame_number = 0

total_with_helmet = 0
total_without_helmet = 0
total_unknown = 0

frames_with_helmet = 0
frames_with_no_helmet = 0

print("\nSAANDRU HELMET VIDEO ANALYSIS")
print("=============================")

while True:

    success, frame = cap.read()

    if not success:
        break

    # Run helmet detection
    detections = detector.detect_helmets(
        frame,
        confidence=0.35
    )

    frame_has_helmet = False
    frame_has_no_helmet = False

    for detection in detections:

        status = detection["status"]

        if status == "WITH_HELMET":
            total_with_helmet += 1
            frame_has_helmet = True

        elif status == "WITHOUT_HELMET":
            total_without_helmet += 1
            frame_has_no_helmet = True

        else:
            total_unknown += 1

    if frame_has_helmet:
        frames_with_helmet += 1

    if frame_has_no_helmet:
        frames_with_no_helmet += 1

    # Annotate frame
    annotated = detector.annotate_frame(
        frame,
        detections
    )

    # Save output
    out.write(annotated)

    frame_number += 1

    if frame_number % 30 == 0:
        print(f"Processed {frame_number} frames")

# Release resources
cap.release()
out.release()

# Final report
print("\nSAANDRU HELMET DETECTION REPORT")
print("================================")

print("Frames processed:", frame_number)

print("With helmet detections:", total_with_helmet)
print("Without helmet detections:", total_without_helmet)
print("Unknown detections:", total_unknown)

print("Frames with helmet:", frames_with_helmet)
print("Frames with no-helmet candidates:", frames_with_no_helmet)

print("\nOutput saved:", OUTPUT_PATH)
