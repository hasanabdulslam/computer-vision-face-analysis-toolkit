"""
Real-time emotion detection using OpenCV + DeepFace.

Prepared, cleaned, and documented by Hassan Abdulsalam Mohammed.
"""

import cv2
from deepface import DeepFace

from .face_detection import get_face_cascade


def run_emotion_detection(camera_index: int = 0) -> None:
    """Run webcam-based emotion detection. Press q to exit."""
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
            face_roi = frame[y:y + h, x:x + w]

            try:
                result = DeepFace.analyze(
                    img_path=face_roi,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True,
                )
                emotion = result[0]["dominant_emotion"] if isinstance(result, list) else result["dominant_emotion"]
            except Exception:
                emotion = "unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 80, 255), 2)
            cv2.putText(frame, f"Emotion: {emotion}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)

        cv2.imshow("Emotion Detection - Portfolio Version", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
