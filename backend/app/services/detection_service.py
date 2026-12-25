
from ultralytics import YOLO
import cv2


class DetectionService:

    def __init__(self, model_path="yolov8n.pt"):

        self.model = YOLO(model_path)

        self.MOTORCYCLE_CLASS = 3
        self.PERSON_CLASS = 0

        print("Saandru Detection Service initialized")
        print("Model:", model_path)

    def detect_objects(self, frame, confidence=0.25):

        if frame is None:
            raise ValueError("Input frame is empty")

        results = self.model.predict(
            source=frame,
            conf=confidence,
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                score = float(box.conf[0])

                class_name = self.model.names[class_id]

                if class_id not in [
                    self.MOTORCYCLE_CLASS,
                    self.PERSON_CLASS
                ]:
                    continue

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                detections.append({
                    "class_id": class_id,
                    "label": class_name.capitalize(),
                    "confidence": round(score, 4),
                    "bbox": [x1, y1, x2, y2]
                })

        return detections

    
    def annotate_frame(self, frame, detections):

        annotated = frame.copy()

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            label = detection["label"]
            confidence = detection["confidence"]
            track_id = detection.get("track_id")

            color = (
                (0, 255, 0)
                if label.lower() == "motorcycle"
                else (255, 165, 0)
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            if track_id is not None:
                text = f"{label} ID:{track_id} {confidence:.2f}"
            else:
                text = f"{label} {confidence:.2f}"

            cv2.putText(
                annotated,
                text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        return annotated

    def track_objects(self, frame, confidence=0.25):
        
        if frame is None:
            raise ValueError("Input frame is empty")
        
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[self.PERSON_CLASS, self.MOTORCYCLE_CLASS],
            conf=confidence,
            imgsz=960,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            if result.boxes is None:
                continue
            
            boxes = result.boxes

            # Preserve detections even when tracking IDs are unavailable
            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
            else:
                track_ids = [None] * len(boxes)
                
            for box, track_id in zip(boxes, track_ids):
                class_id = int(box.cls[0])
                score = float(box.conf[0])
                
                if class_id not in [self.PERSON_CLASS, self.MOTORCYCLE_CLASS]:
                    continue
                
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                label = self.model.names[class_id].capitalize()
                
                detections.append({
                    "track_id": int(track_id) if track_id is not None else None,
                    "class_id": class_id,
                    "label": label,
                    "confidence": round(score, 4),
                    "bbox": [x1, y1, x2, y2]
                })
                
        return detections
    
    


    
