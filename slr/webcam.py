"""Webcam capture and MediaPipe Holistic landmark extraction."""

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from slr import features as F

MODEL_URL = "https://huggingface.co/litert-community/MediaPipe-HolisticLandmarker/resolve/main/holistic_landmarker.task"


def download_model(path="models/holistic_landmarker.task") -> Path:
    """Download the MediaPipe Holistic model bundle once (~14 MB)."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class Holistic:
    """MediaPipe HolisticLandmarker wrapper.

    video=False: every call is an independent photo (IMAGE mode).
    video=True : frames are a sequence; MediaPipe tracks between frames (VIDEO mode). Timestamps
                 must always increase, so we keep a counter across clips.
    """

    def __init__(self, model_path="models/holistic_landmarker.task", video=False):
        vision = mp.tasks.vision
        options = vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO
            if video
            else vision.RunningMode.IMAGE,
        )
        self.landmarker = vision.HolisticLandmarker.create_from_options(options)
        self.video = video
        self._timestamp_ms = 0

    def detect(self, frame_bgr: np.ndarray):
        """Run MediaPipe on one OpenCV (BGR) frame; returns the raw HolisticLandmarkerResult."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        if not self.video:
            return self.landmarker.detect(image)
        self._timestamp_ms += 33
        return self.landmarker.detect_for_video(image, self._timestamp_ms)

    def points(self, frame_bgr: np.ndarray) -> np.ndarray:
        """One frame -> (51, 3) array in our point order (NaN where nothing was found)."""
        return F.from_holistic_result(self.detect(frame_bgr))

    def close(self):
        self.landmarker.close()


def capture_photo(camera: int = 0, warmup_frames: int = 20) -> np.ndarray:
    """Take one photo from the webcam (BGR). The first frames are dark while the camera adjusts exposure."""
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open the webcam. On macOS allow camera access for the app running Jupyter "
            "(System Settings -> Privacy & Security -> Camera), then restart it."
        )
    try:
        for _ in range(warmup_frames):
            cap.read()
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError("The webcam returned no frame.")
    return frame


def read_video(path) -> list[np.ndarray]:
    """All frames of a video file (BGR)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def frames_to_clip(frames: list[np.ndarray], holistic: Holistic) -> np.ndarray:
    """List of BGR frames -> (T, 51, 3) clip, the same format as the recorded clips."""
    return np.stack([holistic.points(f) for f in frames])
