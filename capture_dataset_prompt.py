import cv2, os

if not os.path.exists("dataset"):
    os.makedirs("dataset")

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

person_id = input("Enter numeric person id (e.g. 2): ").strip()
try:
    person_id = int(person_id)
except:
    print("Invalid id")
    exit()

cam = cv2.VideoCapture(0)
print("[*] Camera started. Press 'q' to stop early.")

count = 0
max_images = 80

while True:
    ret, frame = cam.read()
    if not ret:
        print("[!] Can't read camera")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y + h, x:x + w]
        cv2.imwrite(f"dataset/User.{person_id}.{count}.jpg", face_img)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, f"ID:{person_id} Img:{count}/{max_images}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Dataset Capture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= max_images:
        break

cam.release()
cv2.destroyAllWindows()
print(f"Saved {count} images for ID {person_id}")
