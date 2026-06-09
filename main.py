import math
import time
import cv2
import cvzone
from ultralytics import YOLO

# ✅ Two models: face detector + anti-spoofing
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
spoof_model = YOLO(r"C:\Users\Ashok\PycharmProjects\Anti-spoofing\models\l_version_1_300.pt")

classNames = ["fake", "real"]
confidence_threshold = 0.6

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

prev_frame_time = time.time()

while True:
    new_frame_time = time.time()
    success, img = cap.read()

    if not success or img is None:
        print("Failed to grab frame")
        continue

    # ✅ Step 1: Detect faces first using OpenCV
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        # ✅ Step 2: Crop only the face region
        face_crop = img[y:y+h, x:x+w]

        if face_crop.size == 0:
            continue

        # ✅ Step 3: Run anti-spoofing ONLY on the face crop
        results = spoof_model(face_crop, verbose=False)

        label = "unknown"
        conf_val = 0
        color = (255, 255, 0)

        for r in results:
            boxes = r.boxes
            if len(boxes) == 0:
                # No detection inside face — draw neutral box
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 0), 2)
                cvzone.putTextRect(img, "Analyzing...", (x, y - 10), scale=1, thickness=2)
                continue

            # ✅ Pick only the highest confidence detection
            best_box = max(boxes, key=lambda b: b.conf[0])
            conf_val = math.ceil((best_box.conf[0] * 100)) / 100
            cls = int(best_box.cls[0])

            if conf_val >= confidence_threshold:
                label = classNames[cls]
                color = (0, 255, 0) if label == "real" else (0, 0, 255)

                # Draw on original image at face location
                cvzone.cornerRect(img, (x, y, w, h), colorC=color, colorR=color)
                cvzone.putTextRect(img, f'{label.upper()} {int(conf_val * 100)}%',
                                   (max(0, x), max(35, y)),
                                   scale=2, thickness=3,
                                   colorR=color, colorB=color)
            else:
                # Low confidence — show neutral
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 0), 2)
                cvzone.putTextRect(img, f"Low conf: {int(conf_val*100)}%",
                                   (max(0, x), max(35, y)), scale=1, thickness=2)

    # ✅ FPS Display
    elapsed = new_frame_time - prev_frame_time
    if elapsed > 0:
        fps = 1 / elapsed
        prev_frame_time = new_frame_time
        cvzone.putTextRect(img, f'FPS: {int(fps)}', (10, 50), scale=1, thickness=2)

    cv2.imshow("Anti-Spoofing", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()