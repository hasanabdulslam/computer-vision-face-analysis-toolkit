"""
Age and gender estimation workflow.

This public version keeps the code structure clean and documents where external model files
should be configured. It does not include large pretrained model weights.
"""

from pathlib import Path
from typing import Tuple

import cv2


def load_caffe_models(age_prototxt: str, age_model: str, gender_prototxt: str, gender_model: str):
    """Load external Caffe models for age and gender estimation."""
    for p in [age_prototxt, age_model, gender_prototxt, gender_model]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Model file not found: {p}")

    age_net = cv2.dnn.readNetFromCaffe(age_prototxt, age_model)
    gender_net = cv2.dnn.readNetFromCaffe(gender_prototxt, gender_model)
    return age_net, gender_net


def prepare_face_blob(face_roi):
    """Prepare a face ROI for DNN inference."""
    face_roi = cv2.resize(face_roi, (224, 224))
    return cv2.dnn.blobFromImage(face_roi, scalefactor=1.0, size=(224, 224))


def estimate_age_gender_placeholder() -> Tuple[str, str]:
    """Placeholder result used when external pretrained models are not included."""
    return "age_group_model_required", "gender_model_required"
