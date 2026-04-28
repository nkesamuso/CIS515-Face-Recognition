"""
FaceID System — Phase 1: Face Detection
----------------------------------------
Roboflow Hosted API inference module.
Supports: webcam (live), image files, video files.

Usage:
    python detector.py webcam
    python detector.py image  path/to/photo.jpg
    python detector.py video  path/to/video.mp4
"""

import base64
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("faceid.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("faceid")


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class DetectorConfig:
    """All tunable settings in one place."""
    api_key: str ="N1jGJfdQBRXI26tPdG5C"
    model_id: str = "cis-515/1"   # ← replace with your model ID
    confidence: float = 0.50          # Minimum confidence to show a detection
    overlap: float = 0.30             # Max bounding box overlap (NMS threshold)
    timeout: int = 10                 # API request timeout in seconds
    max_retries: int = 3              # Number of retries on network failure
    frame_skip: int = 2               # Webcam/video: run detection every N frames
    box_thickness: int = 2            # Bounding box line thickness
    font_scale: float = 0.60          # Label font size
    padding: float = 0.15             # Extra padding when cropping face regions


# ── Detection result ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """A single detected face."""
    index: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    name: str = "Unknown"            # Filled in by Phase 2 identity matching

    @property
    def center(self) -> tuple:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def is_identified(self) -> bool:
        return self.name not in ("Unknown", "Face Detected")


# ── Core detector class ───────────────────────────────────────────────────────

class FaceDetector:
    """
    Sends images to the Roboflow Hosted API and returns Detection objects.

    Responsibilities:
        - Encode images for the API
        - Handle network errors with retry + backoff
        - Parse raw API responses into Detection objects
        - Draw annotated overlays on images
        - Crop face regions for downstream embedding (Phase 2)
    """

    API_BASE = "https://detect.roboflow.com"

    def __init__(self, config: DetectorConfig):
        self.config = config
        self._url = f"{self.API_BASE}/{config.model_id}"
        self._session = self._build_session()
        log.info("FaceDetector initialised — model: %s", config.model_id)

    # ── Internal helpers ───────────────────────────────────────────────────

    def _build_session(self) -> requests.Session:
        """Create a requests session with automatic retry on transient errors."""
        session = requests.Session()
        retry = Retry(
            total=self.config.max_retries,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"],
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        return session

    def _encode(self, image: np.ndarray) -> str:
        """Encode a BGR numpy image to a base64 JPEG string."""
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("Failed to encode image as JPEG.")
        return base64.b64encode(buffer).decode("utf-8")

    def _parse(self, raw: dict) -> list:
        """Convert a raw Roboflow API response into a list of Detection objects."""
        detections = []
        for i, pred in enumerate(raw.get("predictions", [])):
            xc, yc = int(pred["x"]), int(pred["y"])
            w, h = int(pred["width"]), int(pred["height"])
            detections.append(Detection(
                index=i,
                x1=xc - w // 2,
                y1=yc - h // 2,
                x2=xc + w // 2,
                y2=yc + h // 2,
                confidence=float(pred.get("confidence", 0.0)),
            ))
        return detections

    # ── Public API ─────────────────────────────────────────────────────────

    def detect(self, image: np.ndarray) -> list:
        """
        Run face detection on a BGR numpy image.

        Args:
            image: BGR numpy array (e.g. from cv2.imread or VideoCapture)

        Returns:
            List of Detection objects, sorted by confidence (highest first).

        Raises:
            requests.HTTPError: on non-2xx API responses
            requests.Timeout: if the request exceeds config.timeout
            ValueError: if image encoding fails
        """
        encoded = self._encode(image)
        params = {
            "api_key": self.config.api_key,
            "confidence": int(self.config.confidence * 100),
            "overlap": int(self.config.overlap * 100),
        }
        try:
            response = self._session.post(
                self._url,
                params=params,
                data=encoded,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self.config.timeout,
            )
            response.raise_for_status()
        except requests.Timeout:
            log.warning("API request timed out after %ds.", self.config.timeout)
            return []
        except requests.HTTPError:
            log.error("API error %s: %s", response.status_code, response.text[:200])
            raise
        except requests.ConnectionError:
            log.error("No internet connection or Roboflow API unreachable.")
            return []

        detections = self._parse(response.json())
        detections.sort(key=lambda d: d.confidence, reverse=True)
        log.debug("Detected %d face(s).", len(detections))
        return detections

    def draw(self, image: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw bounding boxes and name/confidence labels on a copy of the image.

        Colors:
            Green  → face has been identified (Phase 2 name assigned)
            Cyan   → face detected but not yet identified

        Args:
            image:      BGR numpy image
            detections: list of Detection objects (names optionally filled)

        Returns:
            Annotated BGR image (original is not modified)
        """
        out = image.copy()
        cfg = self.config

        for det in detections:
            color = (0, 220, 80) if det.is_identified() else (0, 220, 255)
            label = f"{det.name}  {det.confidence:.0%}"

            # Bounding box
            cv2.rectangle(out, (det.x1, det.y1), (det.x2, det.y2), color, cfg.box_thickness)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale, 2)
            tag_y1 = max(det.y1 - th - 10, 0)
            cv2.rectangle(out, (det.x1, tag_y1), (det.x1 + tw + 8, det.y1), color, -1)

            # Label text
            cv2.putText(
                out, label,
                (det.x1 + 4, det.y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale,
                (0, 0, 0), 2, cv2.LINE_AA,
            )

        # HUD: face count
        cv2.putText(out, f"Faces: {len(detections)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)

        return out

    def crop_faces(self, image: np.ndarray, detections: list) -> list:
        """
        Extract padded face crops from an image.

        Used by Phase 2 to pass individual face regions to the embedding model.

        Returns:
            List of (Detection, cropped_bgr_image) tuples.
        """
        h_img, w_img = image.shape[:2]
        crops = []
        pad = self.config.padding

        for det in detections:
            pad_w = int(det.width * pad)
            pad_h = int(det.height * pad)
            x1 = max(0, det.x1 - pad_w)
            y1 = max(0, det.y1 - pad_h)
            x2 = min(w_img, det.x2 + pad_w)
            y2 = min(h_img, det.y2 + pad_h)
            crop = image[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append((det, crop))

        return crops


# ── Inference runners ─────────────────────────────────────────────────────────

def run_image(detector: FaceDetector, image_path: str, save_path: Optional[str] = None):
    """Detect faces in a single image file."""
    path = Path(image_path)
    if not path.exists():
        log.error("Image not found: %s", image_path)
        return

    image = cv2.imread(str(path))
    if image is None:
        log.error("Could not read image (unsupported format?): %s", image_path)
        return

    log.info("Running detection on %s ...", path.name)
    t0 = time.perf_counter()
    detections = detector.detect(image)
    elapsed = time.perf_counter() - t0

    log.info("Found %d face(s) in %.2fs.", len(detections), elapsed)
    for d in detections:
        log.info("  Face #%d — conf=%.1f%%  box=(%d,%d,%d,%d)",
                 d.index, d.confidence * 100, d.x1, d.y1, d.x2, d.y2)

    annotated = detector.draw(image, detections)
    out_path = save_path or str(path.with_name(path.stem + "_detected" + path.suffix))
    cv2.imwrite(out_path, annotated)
    log.info("Saved result → %s", out_path)

    cv2.imshow("FaceID — Image Detection (press any key to close)", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(detector: FaceDetector, camera_index: int = 0):
    """
    Live webcam detection loop.
    Detection runs every config.frame_skip frames to reduce API load.
    Press Q to quit, S to save a screenshot.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        log.error("Cannot open camera %d. Check connection.", camera_index)
        return

    log.info("Webcam started (camera %d). Press Q=quit, S=screenshot.", camera_index)
    frame_count = 0
    last_detections = []
    last_annotated = None

    while True:
        ret, frame = cap.read()
        if not ret:
            log.warning("Failed to read frame — camera disconnected?")
            break

        frame_count += 1

        # Run detection only every N frames to reduce API calls
        if frame_count % detector.config.frame_skip == 0:
            try:
                last_detections = detector.detect(frame)
            except Exception as e:
                log.error("Detection error: %s", e)

        last_annotated = detector.draw(frame, last_detections)

        cv2.imshow("FaceID — Webcam  (Q=quit  S=screenshot)", last_annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            shot_path = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(shot_path, last_annotated)
            log.info("Screenshot saved → %s", shot_path)

    cap.release()
    cv2.destroyAllWindows()
    log.info("Webcam closed after %d frames.", frame_count)


def run_video(detector: FaceDetector, video_path: str, save_path: Optional[str] = None):
    """
    Run detection on a video file and save annotated output.
    Press Q to stop early.
    """
    path = Path(video_path)
    if not path.exists():
        log.error("Video not found: %s", video_path)
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = save_path or str(path.with_name(path.stem + "_detected.mp4"))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    log.info("Processing video: %s (%d frames @ %.1f fps)", path.name, total, fps)
    frame_count = 0
    last_detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % detector.config.frame_skip == 0:
            try:
                last_detections = detector.detect(frame)
            except Exception as e:
                log.error("Frame %d detection error: %s", frame_count, e)

        annotated = detector.draw(frame, last_detections)
        writer.write(annotated)

        if frame_count % 50 == 0:
            log.info("  %d / %d frames processed ...", frame_count, total)

        cv2.imshow("FaceID — Video Processing (Q=stop early)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            log.info("Processing stopped early by user.")
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    log.info("Done. Annotated video saved → %s", out_path)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        log.error("ROBOFLOW_API_KEY environment variable not set.")
        log.error("  export ROBOFLOW_API_KEY=your_key_here")
        sys.exit(1)

    config = DetectorConfig(api_key=api_key)
    detector = FaceDetector(config)

    mode = sys.argv[1] if len(sys.argv) > 1 else "webcam"

    if mode == "webcam":
        run_webcam(detector)
    elif mode == "image":
        if len(sys.argv) < 3:
            log.error("Usage: python detector.py image <path/to/image.jpg>")
            sys.exit(1)
        run_image(detector, sys.argv[2])
    elif mode == "video":
        if len(sys.argv) < 3:
            log.error("Usage: python detector.py video <path/to/video.mp4>")
            sys.exit(1)
        run_video(detector, sys.argv[2])
    else:
        print("Usage:")
        print("  python detector.py webcam")
        print("  python detector.py image  <path>")
        print("  python detector.py video  <path>")
        sys.exit(1)


if __name__ == "__main__":
    main()
