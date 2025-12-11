import cv2
import os
import numpy as np

data_path = "dataset"

# LBPH Face Recognizer (from opencv-contrib)
recognizer = cv2.face.LBPHFaceRecognizer_create()

face_samples = []
ids = []

image_files = [f for f in os.listdir(data_path) if f.endswith(".jpg") or f.endswith(".png")]

for file_name in image_files:
    # Example filename: User.1.1.jpg
    path = os.path.join(data_path, file_name)
    # Read image in grayscale
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # Extract ID from file name: User.<id>.<count>.jpg
    try:
        parts = file_name.split(".")
        person_id = int(parts[1])  # "1" from User.1.1.jpg
    except Exception as e:
        print(f"[!] Filename format error for {file_name}: {e}")
        continue

    face_samples.append(img)
    ids.append(person_id)

if len(face_samples) == 0:
    print("[!] No images found in dataset. Run capture_dataset.py first.")
    exit()

print(f"[*] Training model on {len(face_samples)} images...")

recognizer.train(face_samples, np.array(ids))

# Save the trained model
recognizer.write("trainer.yml")

print("[*] Training complete. Model saved as trainer.yml")
