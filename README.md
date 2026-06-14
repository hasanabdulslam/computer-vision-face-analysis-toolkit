# Computer Vision Face Analysis Toolkit

![Project Banner](docs/screenshots/00_project_banner.png)

## Overview

This repository presents a **clean, repaired, improved, and portfolio-ready version** of an existing computer vision face-analysis project.

The project focuses on practical face-analysis tasks using Python, OpenCV, DeepFace, and optional dlib-based landmarks.

## Important Note

This project was **not originally created fully from scratch**. It existed before, and this public version represents the work of repairing, improving, cleaning, restructuring, documenting, and preparing it as a professional GitHub portfolio project.

## My Contribution

**Improved, repaired, cleaned, documented, and prepared for GitHub by Hassan Abdulsalam Mohammed.**

My work included:

- fixing broken local-path code
- removing hard-coded Windows paths
- reorganizing scripts into clean Python modules
- improving the project structure
- preparing public-safe documentation
- removing private images and large binary model files
- adding screenshots and interface explanations
- making the project suitable for GitHub and portfolio presentation

## Features

- Face detection in images
- Real-time webcam face detection
- Eye / smile detection concept
- Emotion recognition using DeepFace
- Age and gender estimation workflow
- Optional dlib landmark and face-filter concept
- Clean command-line launcher
- Public-safe documentation and screenshots

## Technologies Used

- Python
- OpenCV
- DeepFace
- TensorFlow / Keras
- dlib concept support
- Haar Cascade classifiers
- Computer Vision

## Screenshots & Visual Explanation

### Project Banner
![Project Banner](docs/screenshots/00_project_banner.png)

### Face Detection Workflow
![Face Detection Workflow](docs/screenshots/01_face_detection_workflow.png)

### Emotion Detection Dashboard
![Emotion Detection Dashboard](docs/screenshots/02_emotion_detection_dashboard.png)

### Age & Gender Estimation
![Age Gender Estimation](docs/screenshots/03_age_gender_estimation.png)

### Landmarks & Filter Overlay
![Landmarks and Filter Overlay](docs/screenshots/04_landmarks_filter_overlay.png)

### Project Modules
![Project Modules](docs/screenshots/05_project_modules.png)

### Clean Repository Structure
![Repository Structure](docs/screenshots/06_clean_repository_structure.png)

## Repository Structure

```text
computer-vision-face-analysis-toolkit-github-ready/
├── README.md
├── AUTHOR.md
├── LICENSE.md
├── NOTICE.md
├── SECURITY.md
├── requirements.txt
├── assets/
├── docs/
├── src/
│   └── face_analysis_toolkit/
└── legacy_notes/
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run webcam face detection:

```bash
python -m face_analysis_toolkit.main --mode face-webcam
```

Run live emotion detection:

```bash
python -m face_analysis_toolkit.main --mode emotion
```

Run face detection on an image:

```bash
python -m face_analysis_toolkit.main --mode image --image input.jpg --output output.jpg
```

Show the landmark/filter pipeline:

```bash
python -m face_analysis_toolkit.main --mode landmark-info
```

## Privacy Notice

This repository does not include private face images or personal datasets.  
Use face-analysis tools responsibly and only with proper consent.

## Author

**Hassan Abdulsalam Mohammed**

Portfolio-ready version prepared by Hassan Abdulsalam Mohammed.
