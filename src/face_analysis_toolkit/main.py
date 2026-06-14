"""
Main launcher for the Computer Vision Face Analysis Toolkit.

Usage:
    python -m face_analysis_toolkit.main --mode face-webcam
    python -m face_analysis_toolkit.main --mode emotion
    python -m face_analysis_toolkit.main --mode image --image path/to/image.jpg --output output.jpg
"""

import argparse

from .face_detection import detect_faces_in_image, run_webcam_face_detection
from .emotion_detection import run_emotion_detection
from .landmark_filters import explain_filter_pipeline


def main():
    parser = argparse.ArgumentParser(description="Computer Vision Face Analysis Toolkit")
    parser.add_argument("--mode", choices=["face-webcam", "emotion", "image", "landmark-info"], required=True)
    parser.add_argument("--image", help="Input image path for image mode")
    parser.add_argument("--output", help="Output image path for image mode")
    args = parser.parse_args()

    if args.mode == "face-webcam":
        run_webcam_face_detection()
    elif args.mode == "emotion":
        run_emotion_detection()
    elif args.mode == "image":
        if not args.image:
            raise ValueError("--image is required for image mode")
        count = detect_faces_in_image(args.image, args.output)
        print(f"Detected faces: {count}")
    elif args.mode == "landmark-info":
        print("\n".join(explain_filter_pipeline()))


if __name__ == "__main__":
    main()
