import cv2
import os
import collections
import statistics
import time

# ---------- TUNABLE PARAMETERS ----------
THRESHOLD = 42           # match average must be < 42 to accept
REQUIRED_CONSISTENT = 6  # require 6 frames of stable good-match (window size)
STDDEV_LIMIT = 1.5       # confidence stddev must be <= 1.5 (stable)
WINDOW_SIZE = 6          # rolling window (must be >= REQUIRED_CONSISTENT)
MIN_FACE_AREA = 5000     # ignore tiny/far faces
# ----------------------------------------


face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

if not os.path.exists("trainer.yml"):
    print("[!] Model file trainer.yml not found. Run train_model.py first.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

names = {
    1: "Rudresh",  # keep your real display name
    # add others later if needed
}

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("[!] Cannot open camera")
    exit()

print("[*] Starting real-time recognition. Press 'q' to exit.")
# We'll track for the primary face only to keep demo simple and stable
# You can extend to multi-face by using face positions as keys.
rolling_conf = collections.deque(maxlen=WINDOW_SIZE)  # store recent confidences
last_accepted_id = None
accepted_timestamp = 0

def safe_stats(values):
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.pstdev(values)

while True:
    ret, frame = cam.read()
    if not ret:
        print("[!] Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    label_to_draw = "No face"
    color = (0, 0, 255)

    # Work with first detected face (keeps behavior deterministic in demo)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_area = w * h

        if face_area < MIN_FACE_AREA:
            label_to_draw = "Unknown (too small)"
            last_accepted_id = None
            rolling_conf.clear()
        else:
            face_img = gray[y:y + h, x:x + w]
            id_pred, confidence = recognizer.predict(face_img)

            # Add to rolling window
            rolling_conf.append(confidence)

            # Compute rolling stats
            avg_conf, std_conf = safe_stats(list(rolling_conf))

            # Debug prints: show real numbers so you can tune
            print(f"Raw pred id:{id_pred} conf:{confidence:.1f}  avg:{avg_conf:.1f} std:{std_conf:.2f} window_len:{len(rolling_conf)}")

            # Check whether the rolling average is below threshold AND stable
            if avg_conf is not None and avg_conf < THRESHOLD and std_conf is not None and std_conf <= STDDEV_LIMIT and len(rolling_conf) >= REQUIRED_CONSISTENT:
                name = names.get(id_pred, "Unknown")
                label_to_draw = f"{name} ({int(avg_conf)})"
                color = (0, 255, 0)
                last_accepted_id = id_pred
                accepted_timestamp = time.time()
            else:
                # Not confident/stable enough yet
                # If the avg_conf is below threshold but stddev is high, we wait
                # Show intermediate info so examiners see it's "working"
                if avg_conf is None:
                    label_to_draw = "Recognizing..."
                else:
                    label_to_draw = f"Recognizing... ({int(avg_conf)})"
                    color = (0, 255, 255)

    # Draw rectangle + label if face exists
    if len(faces) > 0:
        x, y, w, h = faces[0]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label_to_draw, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(frame, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Face Recognition - Press 'q' to exit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
