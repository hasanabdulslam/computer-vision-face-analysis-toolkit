"""
Computer Vision Face Analysis Toolkit
Face detection module.

Prepared as a clean, public, portfolio-ready version by Hassan Abdulsalam Mohammed.
This module removes old hard-coded local paths and uses OpenCV built-in cascade paths.
"""

from pathlib import Path
from typing import Optional

import cv2


def get_face_cascade() -> cv2.CascadeClassifier:
    """Load OpenCV's built-in frontal-face Haar cascade."""
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Could not load Haar cascade from: {cascade_path}")
    return cascade


def detect_faces_in_image(image_path: str, output_path: Optional[str] = None) -> int:
    """Detect faces in an image and optionally save the annotated result."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = get_face_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 80, 0), 2)

    if output_path:
        cv2.imwrite(output_path, image)

    return len(faces)


def run_webcam_face_detection(camera_index: int = 0) -> None:
    """Run simple webcam face detection. Press q to exit."""
    cascade = get_face_cascade()
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 80, 0), 2)
            cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 0), 2)

        cv2.imshow("Face Detection - Portfolio Version", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
