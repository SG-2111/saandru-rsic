# Saandru — Model Weights

This directory contains the pretrained model weights required by Saandru's computer-vision pipeline.

The model weight files are not included in this Git repository. Download them separately using the instructions below.

## 1. Helmet Detection Model

**File:** `helmet_best.pt`

- Original model: SafetyHelmet Detection YOLOv8
- Developer: sharathhhhh
- Framework: Ultralytics YOLOv8
- Task: Helmet detection
- Classes:
  - `With helmet`
  - `Without helmet`
- Licence declared by publisher: Apache License 2.0

**Source:** https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8

### Download

Download the checkpoint from:

https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8/resolve/main/best.pt

Rename the downloaded file to:

`helmet_best.pt`

Place it directly inside this directory:

```text
backend/models/helmet_best.pt
```

## 2. YOLOv8 Object Detection Model

**File:** `yolov8n.pt`

- Model: YOLOv8 Nano
- Framework: Ultralytics
- Task: Person and motorcycle detection

The Ultralytics framework can automatically download this model when it is first loaded by the application.

Official documentation: https://docs.ultralytics.com/models/yolov8/

If automatic downloading is unavailable, obtain the model through the official Ultralytics distribution and place it in the location expected by the application.

## Important

- Do not rename model files unless you also update the corresponding paths in the Python code.
- Ensure the required model files are present before running inference.
- These are third-party pretrained weights, not models developed or trained by the Saandru team.
- Refer to the original publishers for licensing and attribution conditions.
