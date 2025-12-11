import cv2
import os

# Make sure dataset folder exists
if not os.path.exists("dataset"):
    os.makedirs("dataset")

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Set a numeric ID for the person (1 for you, you can add others later)
person_id = 1

cam = cv2.VideoCapture(0)

print("[*] Starting camera...")
print("[*] Look at the camera. Press 'q' to stop early.")

count = 0
max_images = 80  # Number of images to capture

while True:
    ret, frame = cam.read()
    if not ret:
        print("[!] Failed to grab frame from camera")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Draw rectangle on original frame (for preview)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Crop and save face region in grayscale
        count += 1
        face_img = gray[y:y + h, x:x + w]

        # Save as dataset/User.<id>.<count>.jpg
        img_path = f"dataset/User.{person_id}.{count}.jpg"
        cv2.imwrite(img_path, face_img)

        cv2.putText(frame, f"Image {count}/{max_images}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Capturing Dataset - Press 'q' to exit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= max_images:
        print("[*] Finished capturing images.")
        break

cam.release()
cv2.destroyAllWindows()
