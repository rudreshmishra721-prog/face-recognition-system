import cv2
import os

if not os.path.exists("dataset"):
    os.makedirs("dataset")
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

person_id = 1

cam = cv2.VideoCapture(0)

print("[*] Starting camera...")
print("[*] Look at the camera. Press 'q' to stop early.")

count = 0
max_images = 80  
while True:
    ret, frame = cam.read()
    if not ret:
        print("[!] Failed to grab frame from camera")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        count += 1
        face_img = gray[y:y + h, x:x + w]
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
