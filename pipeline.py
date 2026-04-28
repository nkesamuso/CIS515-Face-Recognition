"""
FaceID System — Full Pipeline (Phase 1 + 2)
--------------------------------------------
Combines Roboflow face detection with FaceNet identity matching.
Use this as the entry point for webcam or image inference once
the identity database has been enrolled.

Usage:
    python pipeline.py webcam
    python pipeline.py image path/to/photo.jpg
"""

import logging
import os
import sys
import time
from pathlib import Path

import cv2

from detector import DetectorConfig, FaceDetector, run_image
from identity import IdentityConfig, IdentityMatcher

log = logging.getLogger("faceid.pipeline")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("faceid.log", encoding="utf-8"),
    ],
)


def run_pipeline_webcam(detector: FaceDetector, matcher: IdentityMatcher, camera_index: int = 0):
    """
    Live webcam loop with Phase 1 detection + Phase 2 identity matching.
    Press Q to quit, S to screenshot.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        log.error("Cannot open camera %d.", camera_index)
        return

    log.info("Pipeline webcam started. Press Q=quit, S=screenshot.")
    frame_count = 0
    last_detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            log.warning("Lost camera feed.")
            break

        frame_count += 1

        if frame_count % detector.config.frame_skip == 0:
            try:
                # Phase 1 — detect faces
                detections = detector.detect(frame)

                # Phase 2 — identify each face
                if detections:
                    crops = detector.crop_faces(frame, detections)
                    detections = matcher.identify_detections(frame, detections, crops)

                last_detections = detections
            except Exception as e:
                log.error("Pipeline error: %s", e)

        # Draw annotated frame
        annotated = detector.draw(frame, last_detections)
        cv2.imshow("FaceID Pipeline  (Q=quit  S=screenshot)", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            shot = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(shot, annotated)
            log.info("Screenshot saved → %s", shot)

    cap.release()
    cv2.destroyAllWindows()
    log.info("Pipeline closed after %d frames.", frame_count)


def run_pipeline_image(detector: FaceDetector, matcher: IdentityMatcher, image_path: str):
    """
    Run the full pipeline on a single image file.
    """
    path = Path(image_path)
    if not path.exists():
        log.error("Image not found: %s", image_path)
        return

    image = cv2.imread(str(path))
    if image is None:
        log.error("Could not read image: %s", image_path)
        return

    log.info("Running full pipeline on %s ...", path.name)

    # Phase 1
    detections = detector.detect(image)
    log.info("Phase 1: %d face(s) detected.", len(detections))

    # Phase 2
    if detections:
        crops = detector.crop_faces(image, detections)
        detections = matcher.identify_detections(image, detections, crops)
        for d in detections:
            status = f"→ {d.name} ({d.confidence:.1%})" if d.is_identified() else "→ Unknown"
            log.info("  Face #%d %s", d.index, status)
    else:
        log.info("No faces detected.")

    annotated = detector.draw(image, detections)
    out_path = str(path.with_name(path.stem + "_identified" + path.suffix))
    cv2.imwrite(out_path, annotated)
    log.info("Saved → %s", out_path)

    cv2.imshow("FaceID — Full Pipeline (press any key)", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        log.error("Set ROBOFLOW_API_KEY environment variable first.")
        sys.exit(1)

    det_config = DetectorConfig(api_key=api_key)
    id_config = IdentityConfig()

    detector = FaceDetector(det_config)
    matcher = IdentityMatcher(id_config)

    if not matcher.db:
        log.error("Identity database is empty. Run:  python identity.py enroll")
        sys.exit(1)

    matcher.summary()

    mode = sys.argv[1] if len(sys.argv) > 1 else "webcam"

    if mode == "webcam":
        run_pipeline_webcam(detector, matcher)
    elif mode == "image":
        if len(sys.argv) < 3:
            log.error("Usage: python pipeline.py image <path>")
            sys.exit(1)
        run_pipeline_image(detector, matcher, sys.argv[2])
    else:
        print("Usage:")
        print("  python pipeline.py webcam")
        print("  python pipeline.py image <path>")


if __name__ == "__main__":
    main()
