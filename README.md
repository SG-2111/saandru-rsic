# Saandru — AI-Assisted Two-Wheeler Evidence Verification

**Saandru** is a road-safety prototype designed to improve the reliability and accountability of AI-assisted two-wheeler helmet enforcement.

It explores how computer vision can detect riders, assess helmet usage, track motorcycles across video frames, and support the association of potential violations with relevant vehicle evidence.

The system is designed to assist human reviewers, not automatically issue traffic challans.

## Problem Statement

AI-assisted road-safety enforcement depends on more than detecting a potential violation. The system must also establish whether the detected rider, motorcycle and registration plate belong together.

Incorrect associations, inconsistent detections and poor-quality footage can undermine the reliability of enforcement evidence.

Saandru explores an evidence-verification workflow to address these challenges.

## Current Features

- **Video Upload:** Upload road footage through the FastAPI backend.
- **Video Quality Assessment:** Extract video metadata and sample frames to calculate preliminary blur and brightness scores.
- **Motorcycle Detection:** YOLOv8-based detection of motorcycles.
- **Person Detection:** Detection of people within video frames.
- **Object Tracking:** ByteTrack-based tracking of detected people and motorcycles across frames.
- **Helmet Detection:** Integration of a separate YOLOv8 helmet-classification model.
- **Experimental Rider-Level Assessment:** Testing person-specific head crops to improve helmet classification and reduce interference between nearby riders.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite |
| Backend | Python, FastAPI |
| Object Detection | YOLOv8 |
| Object Tracking | ByteTrack |
| Image Processing | OpenCV |
| Helmet Assessment | YOLOv8-based custom checkpoint |

## Project Structure

```
Folders in progress

```

## Requirements

- Python 3.10+
- Node.js 20+
- npm

## Installation and Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd saandru
```

### 2. Run the backend

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables using `.env.example` if required by the application.

Ensure the required model weights are available in `backend/models/`.

Start the backend:

```bash
uvicorn app.main:app --reload
```

Backend: http://localhost:8000

API documentation: http://localhost:8000/docs

### 3. Run the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173

Configure the backend API URL in the frontend environment file if necessary.

## Current Development Status

Saandru is currently in the prototype-development stage.

The object detection, tracking and preliminary helmet-classification components have been implemented and tested independently. Rider-specific helmet assessment is being refined because nearby riders, overlapping detections and inconsistent frame-level predictions can affect classification reliability.

The complete association between a rider, motorcycle and registration plate is not yet established as a validated capability.

## Limitations

- Helmet predictions may fluctuate across frames.
- Distant motorcycles and partially occluded objects can be missed.
- Tracking IDs may fragment when objects are occluded.
- Person-to-motorcycle association requires further validation.
- Registration plate detection and OCR require additional implementation and testing.
- Blur and brightness scores are preliminary heuristics, not validated evidence-quality standards.
- No real-world enforcement accuracy or road-accident reduction has been established.

## Responsible Use

Saandru is an experimental decision-support prototype.

It does not automatically issue challans or establish legal violations. Any potential violation must remain subject to human verification.

Testing should use consent-based footage or appropriately licensed datasets. Identifiable footage should be handled responsibly.

## Future Development

1. Improve rider-specific helmet classification.
2. Introduce temporal consistency and confidence aggregation.
3. Improve rider-to-motorcycle association.
4. Integrate registration plate detection and OCR.
5. Develop transparent PASS / REVIEW / HOLD evidence-review rules.
6. Generate traceable evidence records for human verification.

## Credits & Acknowledgements

### AI Models

**1. Helmet Detection Model**

- Developer: [sharathhhhh](https://huggingface.co/sharathhhhh)
- Model: [SafetyHelmet Detection YOLOv8](https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8)
- Base architecture: Ultralytics YOLOv8
- Licence declared by the model publisher: Apache License 2.0
- Model checkpoint used: `best.pt` (renamed locally to `helmet_best.pt`)

The pretrained helmet-detection checkpoint is used for experimental helmet classification. The model is not developed or trained by the Saandru team.

**2. Object Detection**

- Framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Model: YOLOv8n (`yolov8n.pt`)
- Used for person and motorcycle detection.

**3. Object Tracking**

- Tracking algorithm: [ByteTrack](https://github.com/FoundationVision/ByteTrack)
- Used for tracking detected people and motorcycles across video frames.


### Third-Party Software

We acknowledge the developers and maintainers of React, Vite, FastAPI, OpenCV and other open-source libraries used in this project.

### Test Video Footage

**City Traffic in India**

- Creator: [juwelfahim48](https://pixabay.com/users/juwelfahim48/)
- Source: [Pixabay – Urban Road, Traffic, Motorcycle](https://pixabay.com/videos/urban-road-traffic-motorcycle-84222/)
- Published: August 8, 2021
- Licence: [Pixabay Content License](https://pixabay.com/service/license-summary/)

This video was used as sample road footage for testing Saandru's video-quality assessment, motorcycle/person detection, object tracking and preliminary helmet-detection pipeline.

The footage is credited to its original creator. Saandru does not claim ownership of this video.

---

**Saandru — Towards more reliable and accountable AI-assisted road safety.**