# Real-Time Face Recognition System (Python + OpenCV)

A real-time face detection and recognition system using Haar Cascades and LBPH.

## Features
- Face detection using Haar Cascade
- LBPH face recognition
- Dataset capture using webcam
- Training pipeline for face recognition model
- Live recognition with confidence filtering & multi-frame stability

## How to Run
1. Install dependencies: pip install -r requirements.txt

2. Capture dataset: python capture_dataset.py

3. Train model: python train_model.py

4. Run real-time recognition: python recognize.py


## Important
- `dataset/` and `trainer.yml` are ignored for privacy.
- These must be generated locally before running the project.

## Future Improvements
- Deep learning face recognition (FaceNet / ArcFace)
- Attendance system integration
- Web dashboard
- Better face detector (DNN / MTCNN)