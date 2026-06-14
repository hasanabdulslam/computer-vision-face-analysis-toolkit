"""
Facial landmark and filter overlay concept.

This module documents the cleaned structure for dlib-based landmark filters.
The public repository does not include large predictor weights such as
shape_predictor_68_face_landmarks.dat.
"""

from pathlib import Path


def check_dlib_predictor(predictor_path: str) -> bool:
    """Return True if the dlib 68-point predictor file is available locally."""
    return Path(predictor_path).exists()


def explain_filter_pipeline() -> list[str]:
    """Describe the landmark/filter pipeline."""
    return [
        "Open webcam frame.",
        "Detect face region.",
        "Detect facial landmarks with dlib predictor.",
        "Use eye/nose landmark coordinates to resize overlay assets.",
        "Blend overlay image into the frame.",
        "Display the augmented result.",
    ]
