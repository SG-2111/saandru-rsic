from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
FRAME_DIR = BASE_DIR / "frames"
FRAME_DIR.mkdir(exist_ok=True)


def inspect_video(video_path: Path, job_id: str) -> dict:
    """Extract sample frames and calculate baseline visual-quality indicators.

    This is not a violation detector. It only checks whether footage is suitable
    for later CV analysis. The thresholds are initial heuristics and must be
    calibrated against a labelled validation set.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("The uploaded file could not be opened as a video.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = round(frame_count / fps, 2) if fps > 0 else None

    sample_count = min(5, frame_count)
    sample_indices = sorted(set(
        int(i * max(frame_count - 1, 0) / max(sample_count - 1, 1))
        for i in range(sample_count)
    ))
    samples = []
    for index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        samples.append({
            "frame_index": index,
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
            "quality_flags": quality_flags(blur_score, brightness),
        })
    capture.release()

    if not samples:
        raise ValueError("No readable frames were found in the video.")

    flagged = sum(bool(item["quality_flags"]) for item in samples)
    return {
        "job_id": job_id,
        "status": "completed",
        "video": {
            "filename": video_path.name,
            "size_bytes": video_path.stat().st_size,
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration_seconds": duration,
        },
        "quality_summary": {
            "sampled_frames": len(samples),
            "flagged_frames": flagged,
            "overall_status": "REVIEW" if flagged else "INITIAL_CHECK_PASSED",
            "note": "Heuristic footage-quality screening only; no helmet or plate decision has been made.",
        },
        "frame_checks": samples,
        "detections": [],
        "next_step": "Connect the detection, tracking and plate-association pipeline after validating this upload stage.",
    }


def quality_flags(blur_score: float, brightness: float) -> list[str]:
    flags = []
    # Starter thresholds only. Tune using labelled footage; camera/resolution matter.
    if blur_score < 60:
        flags.append("POSSIBLE_MOTION_BLUR")
    if brightness < 45:
        flags.append("LOW_LIGHT")
    elif brightness > 215:
        flags.append("POSSIBLE_OVEREXPOSURE")
    return flags
