# FaceID System — Phase 1: Face Detection

## Setup

```bash
pip install -r requirements.txt
```

## Get Your Roboflow API Key
1. Sign up at https://roboflow.com
2. Go to Settings → API Keys → Copy your key
3. The model used is: `face-detection-mik1i/1` (public, no training needed)

## Run the Streamlit Interface
```bash
streamlit run app.py
```
Then open http://localhost:8501 in your browser.

## Run Webcam Detection (standalone, real-time)
```bash
export ROBOFLOW_API_KEY=your_key_here
python detector.py webcam
```

## Run on a Single Image (standalone)
```bash
export ROBOFLOW_API_KEY=your_key_here
python detector.py image path/to/photo.jpg
```

## What's Included
- `detector.py` — Core detection class + webcam/image helpers
- `app.py` — Streamlit UI with image upload & webcam tabs
- `requirements.txt` — Python dependencies

## Phase Roadmap
- [x] Phase 1: Face Detection (Roboflow)
- [ ] Phase 2: Face Embedding + Identity Matching (DeepFace/FaceNet)
- [ ] Phase 3: Name Tag Overlay
- [ ] Phase 4: Enrollment UI + Full Pipeline
