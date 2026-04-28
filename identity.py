"""
FaceID System — Phase 2: Identity Matching
-------------------------------------------
Builds a face embedding database from enrollment photos,
then matches detected faces against known identities using
FaceNet embeddings + cosine similarity.

Folder structure expected:
    known_faces/
        Alice/
            photo1.jpg
            photo2.jpg
        Kini/
            photo1.jpg
            ...

Usage:
    # Build the database from known_faces/
    python identity.py enroll

    # Test matching on a single image
    python identity.py match path/to/photo.jpg
"""

import logging
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

log = logging.getLogger("faceid.identity")

# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class IdentityConfig:
    """Tunable settings for the identity matching stage."""
    known_faces_dir: str = "known_faces"       # Root folder of enrollment images
    db_path: str = "identity_db.pkl"           # Where embeddings are saved
    match_threshold: float = 0.72              # Cosine similarity threshold (0–1)
                                               # Lower = stricter, higher = more lenient
    min_enroll_images: int = 3                 # Warn if a person has fewer than this
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ── Identity database entry ───────────────────────────────────────────────────

@dataclass
class IdentityRecord:
    """Stores all embeddings for one person."""
    name: str
    embeddings: list = field(default_factory=list)   # List of 512-d numpy vectors
    image_count: int = 0

    @property
    def mean_embedding(self) -> np.ndarray:
        """Average embedding across all enrollment images — more robust than single."""
        return np.mean(self.embeddings, axis=0)


# ── Match result ──────────────────────────────────────────────────────────────

@dataclass
class MatchResult:
    """Result of matching one face crop against the database."""
    name: str
    confidence: float          # Cosine similarity score (0–1)
    is_known: bool             # True if above threshold

    @property
    def label(self) -> str:
        if self.is_known:
            return f"{self.name}  ({self.confidence:.0%})"
        return f"Unknown  ({self.confidence:.0%})"


# ── Core identity matcher ─────────────────────────────────────────────────────

class IdentityMatcher:
    """
    Manages the enrollment database and runs identity matching.

    Workflow:
        1. enroll()  — scan known_faces/ and build identity_db.pkl
        2. match()   — given a face crop, return the best MatchResult
        3. identify_detections() — convenience wrapper for the full pipeline
    """

    SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, config: IdentityConfig):
        self.config = config
        self.db: dict[str, IdentityRecord] = {}

        log.info("Loading FaceNet model (device: %s) ...", config.device)
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(config.device)
        log.info("FaceNet ready.")

        # MTCNN is used only during enrollment to align enrollment photos.
        # At inference time, Roboflow already gave us the crop, so MTCNN is skipped.
        self.mtcnn = MTCNN(
            image_size=160,
            margin=20,
            keep_all=False,
            device=config.device,
        )

        # Load existing DB if present
        if Path(config.db_path).exists():
            self._load_db()

    # ── Embedding ──────────────────────────────────────────────────────────

    def _get_embedding(self, face_tensor: torch.Tensor) -> np.ndarray:
        """Run FaceNet on a preprocessed face tensor, return 512-d numpy vector."""
        with torch.no_grad():
            embedding = self.resnet(face_tensor.unsqueeze(0).to(self.config.device))
        return embedding.cpu().numpy().squeeze()

    def _align_and_embed(self, image_path: Path) -> Optional[np.ndarray]:
        """
        Load an enrollment image, detect + align the face with MTCNN,
        then generate a FaceNet embedding.
        Returns None if no face is detected.
        """
        try:
            pil_img = Image.open(image_path).convert("RGB")
            face_tensor = self.mtcnn(pil_img)
            if face_tensor is None:
                log.warning("  No face detected in %s — skipping.", image_path.name)
                return None
            return self._get_embedding(face_tensor)
        except Exception as e:
            log.error("  Error processing %s: %s", image_path.name, e)
            return None

    def _embed_crop(self, bgr_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate an embedding from a raw BGR face crop (from the detector).
        Resizes to 160×160 and normalises before passing through FaceNet.
        """
        try:
            rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (160, 160))
            tensor = torch.tensor(resized).permute(2, 0, 1).float()
            # Normalise to [-1, 1]
            tensor = (tensor / 127.5) - 1.0
            return self._get_embedding(tensor)
        except Exception as e:
            log.error("Failed to embed face crop: %s", e)
            return None

    # ── Database persistence ───────────────────────────────────────────────

    def _save_db(self):
        with open(self.config.db_path, "wb") as f:
            pickle.dump(self.db, f)
        log.info("Identity database saved → %s  (%d people)", self.config.db_path, len(self.db))

    def _load_db(self):
        with open(self.config.db_path, "rb") as f:
            self.db = pickle.load(f)
        log.info("Identity database loaded — %d known person(s): %s",
                 len(self.db), ", ".join(self.db.keys()))

    # ── Enrollment ─────────────────────────────────────────────────────────

    def enroll(self):
        """
        Scan known_faces/ and build the embedding database.
        Each subfolder name becomes the person's identity label.

        known_faces/
            Alice/   ← folder name = identity
                img1.jpg
                img2.jpg
            Kini/
                img1.jpg
        """
        root = Path(self.config.known_faces_dir)
        if not root.exists():
            log.error("known_faces directory not found: %s", root.resolve())
            return

        person_dirs = [d for d in root.iterdir() if d.is_dir()]
        if not person_dirs:
            log.error("No person subfolders found in %s", root)
            return

        log.info("Starting enrollment — found %d person(s).", len(person_dirs))
        self.db = {}

        for person_dir in sorted(person_dirs):
            name = person_dir.name
            images = [f for f in person_dir.iterdir() if f.suffix.lower() in self.SUPPORTED_EXTS]

            if not images:
                log.warning("No images found for %s — skipping.", name)
                continue

            if len(images) < self.config.min_enroll_images:
                log.warning("%s has only %d image(s) — recommend at least %d for accuracy.",
                            name, len(images), self.config.min_enroll_images)

            log.info("Enrolling %s (%d image(s)) ...", name, len(images))
            record = IdentityRecord(name=name)

            for img_path in images:
                embedding = self._align_and_embed(img_path)
                if embedding is not None:
                    record.embeddings.append(embedding)
                    record.image_count += 1

            if record.embeddings:
                self.db[name] = record
                log.info("  ✓ %s — %d valid embedding(s) stored.", name, record.image_count)
            else:
                log.warning("  ✗ %s — no valid embeddings, skipping.", name)

        self._save_db()
        log.info("Enrollment complete — %d person(s) in database.", len(self.db))

    # ── Matching ───────────────────────────────────────────────────────────

    def match(self, bgr_crop: np.ndarray) -> MatchResult:
        """
        Match a face crop against the enrollment database.

        Args:
            bgr_crop: BGR numpy face crop from the detector

        Returns:
            MatchResult with name, confidence, and is_known flag
        """
        if not self.db:
            log.warning("Database is empty — run enroll() first.")
            return MatchResult(name="Unknown", confidence=0.0, is_known=False)

        query_embedding = self._embed_crop(bgr_crop)
        if query_embedding is None:
            return MatchResult(name="Unknown", confidence=0.0, is_known=False)

        best_name = "Unknown"
        best_score = 0.0

        for name, record in self.db.items():
            score = float(cosine_similarity(query_embedding.reshape(1, -1), record.mean_embedding.reshape(1, -1))[0][0])
            log.debug("  vs %s → similarity=%.3f", name, score)
            if score > best_score:
                best_score = score
                best_name = name

        is_known = best_score >= self.config.match_threshold
        if not is_known:
            best_name = "Unknown"

        log.debug("Match result: %s (%.1f%%)", best_name, best_score * 100)
        return MatchResult(name=best_name, confidence=best_score, is_known=is_known)

    def identify_detections(self, image: np.ndarray, detections: list, crops: list) -> list:
        """
        Convenience method: match all face crops and update Detection names in place.

        Args:
            image:      Original BGR image (unused here, kept for API consistency)
            detections: List of Detection objects from Phase 1
            crops:      List of (Detection, crop_bgr) tuples from detector.crop_faces()

        Returns:
            Updated detections list with .name and .confidence filled in.
        """
        det_map = {det.index: det for det in detections}

        for det, crop in crops:
            result = self.match(crop)
            det_map[det.index].name = result.name
            # Overwrite confidence with identity confidence if identified,
            # keep detection confidence if unknown
            if result.is_known:
                det_map[det.index].confidence = result.confidence

        return detections

    # ── Database info ──────────────────────────────────────────────────────

    def summary(self):
        """Print a summary of the current enrollment database."""
        if not self.db:
            log.info("Database is empty.")
            return
        log.info("─── Identity Database ───────────────────")
        for name, record in self.db.items():
            log.info("  %-20s  %d embedding(s)", name, record.image_count)
        log.info("─────────────────────────────────────────")


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("faceid.log", encoding="utf-8"),
        ],
    )

    config = IdentityConfig()
    matcher = IdentityMatcher(config)

    mode = sys.argv[1] if len(sys.argv) > 1 else "summary"

    if mode == "enroll":
        matcher.enroll()
        matcher.summary()

    elif mode == "match":
        if len(sys.argv) < 3:
            log.error("Usage: python identity.py match <path/to/face_crop.jpg>")
            sys.exit(1)
        crop = cv2.imread(sys.argv[2])
        if crop is None:
            log.error("Cannot read image: %s", sys.argv[2])
            sys.exit(1)
        result = matcher.match(crop)
        print(f"\nResult: {result.label}")
        print(f"  Name       : {result.name}")
        print(f"  Similarity : {result.confidence:.1%}")
        print(f"  Identified : {'Yes' if result.is_known else 'No'}")

    elif mode == "summary":
        matcher.summary()

    else:
        print("Usage:")
        print("  python identity.py enroll            # build embedding database")
        print("  python identity.py match <image>     # test match on a crop")
        print("  python identity.py summary           # show database contents")


if __name__ == "__main__":
    main()
