
from ultralytics import YOLO
import cv2
from pathlib import Path


class HelmetDetectionService:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[2]
                / "models"
                / "helmet_best.pt"
            )

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Helmet model not found: {model_path}"
            )

        self.model = YOLO(str(model_path))

        print("Saandru Helmet Detection Service initialized")
        print("Model:", model_path)
        print("Classes:", self.model.names)

    def detect_helmets(self, frame, confidence=0.45):

        if frame is None:
            raise ValueError("Input frame is empty")

        results = self.model.predict(
            source=frame,
            conf=confidence,
            imgsz=640,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                score = float(box.conf[0])

                class_name = self.model.names[class_id]
                label = "_".join(str(class_name).strip().lower().split())

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                if "without" in label or "no_helmet" in label:
                    status = "WITHOUT_HELMET"

                elif "with_helmet" in label or label == "helmet":
                    status = "WITH_HELMET"

                else:
                    status = "UNKNOWN"

                detections.append({
                    "class_id": class_id,
                    "label": label,
                    "status": status,
                    "confidence": round(score, 4),
                    "bbox": [x1, y1, x2, y2]
                })

        return detections

    def annotate_frame(self, frame, detections):

        annotated = frame.copy()

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            status = detection["status"]
            confidence = detection["confidence"]

            if status == "WITHOUT_HELMET":
                color = (0, 0, 255)

            elif status == "WITH_HELMET":
                color = (0, 255, 0)

            else:
                color = (0, 165, 255)

            label = f"{status}: {confidence:.2f}"

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return annotated

    
    def detect_for_person(
        self,
        frame,
        person_bbox,
        confidence=0.25
    ):

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = person_bbox

        person_width = x2 - x1
        person_height = y2 - y1

        if person_width <= 0 or person_height <= 0:
            return None

        # Approximate head region:
        # Upper portion of the person bounding box

        head_x1 = max(0, int(x1 - person_width * 0.10))
        head_x2 = min(width, int(x2 + person_width * 0.10))

        head_y1 = max(0, int(y1 - person_height * 0.03))
        head_y2 = min(
            height,
            int(y1 + person_height * 0.35)
        )

        head_crop = frame[
            head_y1:head_y2,
            head_x1:head_x2
        ]

        if head_crop.size == 0:
            return None

        predictions = self.detect_helmets(
            head_crop,
            confidence=confidence
        )

        if not predictions:
            return {
                "status": "UNCERTAIN_REVIEW",
                "confidence": 0.0,
                "head_bbox": [
                    head_x1,
                    head_y1,
                    head_x2,
                    head_y2
                ],
                "helmet_bbox": None
            }

        # Select the highest-confidence prediction
        best = max(
            predictions,
            key=lambda item: item["confidence"]
        )

        # Convert crop-relative coordinates
        # back into original frame coordinates

        hx1, hy1, hx2, hy2 = best["bbox"]

        global_bbox = [
            hx1 + head_x1,
            hy1 + head_y1,
            hx2 + head_x1,
            hy2 + head_y1
        ]

        return {
            "status": best["status"],
            "confidence": best["confidence"],
            "head_bbox": [
                head_x1,
                head_y1,
                head_x2,
                head_y2
            ],
            "helmet_bbox": global_bbox
        }

