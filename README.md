# FaceID System — Face Detection & Identity Recognition

A comprehensive face recognition system that detects faces in images and webcam streams, then matches them against a database of known identities using FaceNet embeddings.

## Project Status

**Current Phase:** Phase 1 & 2 Complete
- [x] Phase 1: Face Detection using Roboflow API
- [x] Phase 2: Face Embedding + Identity Matching (FaceNet)
- [ ] Phase 3: Enhanced UI & Analytics
- [ ] Phase 4: Advanced Features & Optimization

## Features

- **Real-time Face Detection** — Detects faces in webcam streams and images using Roboflow's face detection model
- **Identity Matching** — Matches detected faces against a database of known identities using FaceNet embeddings
- **Streamlit Web Interface** — User-friendly interface for uploading images and webcam detection
- **Face Enrollment** — Build a face embedding database from a folder of labeled images
- **Configurable Matching Threshold** — Adjust sensitivity for identity matching

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get Your Roboflow API Key
1. Sign up at https://roboflow.com
2. Go to Settings → API Keys and copy your key
3. The model used: `face-detection-mik1i/1` (public, no training needed)

### 3. Prepare Known Faces (Optional)
Create a `known_faces` folder with the following structure:
```
known_faces/
    Alice/
        photo1.jpg
        photo2.jpg
    Bob/
        photo1.jpg
        ...
```

## Usage

### Run the Streamlit Web Interface
```bash
export ROBOFLOW_API_KEY=your_key_here
streamlit run app.py
```
Then open http://localhost:8501 in your browser.

### Enroll Faces (Build Database)
```bash
python identity.py enroll
```
This scans the `known_faces/` directory and creates embeddings for all faces.

### Test Identity Matching on a Single Image
```bash
python identity.py match path/to/photo.jpg
```

### Run Webcam Detection (Standalone)
```bash
export ROBOFLOW_API_KEY=your_key_here
python detector.py webcam
```

### Run Detection on a Single Image
```bash
export ROBOFLOW_API_KEY=your_key_here
python detector.py image path/to/photo.jpg
```

## Project Structure

- **`app.py`** — Streamlit web interface with image upload and webcam tabs
- **`detector.py`** — Face detection using Roboflow API, with webcam and image helpers
- **`identity.py`** — FaceNet-based identity matching, embedding generation, and database management
- **`pipeline.py`** — Orchestrates detection and identity matching workflow
- **`requirements.txt`** — Python dependencies
- **`known_faces/`** — Directory for storing enrollment face images (organized by identity)
- **`identity_db.pkl`** — Serialized database of face embeddings (auto-generated)

## Configuration

### Face Detection (`detector.py`)
- Model: Roboflow's face-detection-mik1i/1
- Confidence threshold: Configurable
- API key: Set via `ROBOFLOW_API_KEY` environment variable

### Identity Matching (`identity.py`)
- Embedding model: FaceNet (InceptionResnetV1)
- Similarity metric: Cosine similarity
- Match threshold: 0.72 (adjustable)
- Database: `identity_db.pkl`

## Requirements

Key dependencies:
- **streamlit** — Web interface
- **opencv-python-headless** — Image processing
- **torch** — Deep learning framework
- **facenet-pytorch** — FaceNet model and embeddings
- **scikit-learn** — Similarity calculations
- **requests** — API calls to Roboflow

See `requirements.txt` for all dependencies.
