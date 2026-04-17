import cvzone
from cvzone.FaceDetectionModule import FaceDetector
import cv2

# Initialize the webcam
cap = cv2.VideoCapture(0)  # Use 0 for the default webcam
if not cap.isOpened():
    raise Exception("Could not open webcam. Check the camera index or connection.")

# Initialize the FaceDetector object
detector = FaceDetector(minDetectionCon=0.5, modelSelection=0)

while True:
    # Read the current frame from the webcam
    success, img = cap.read()

    # Validate the captured frame
    if not success or img is None:
        print("Failed to capture frame. Skipping this iteration...")
        continue

    # Detect faces in the image
    img, bboxs = detector.findFaces(img, draw=False)

    # Check if any face is detected
    if bboxs:
        for bbox in bboxs:
            center = bbox["center"]
            x, y, w, h = bbox['bbox']
            score = int(bbox['score'][0] * 100)

            # Draw data
            cv2.circle(img, center, 5, (255, 0, 255), cv2.FILLED)
            cvzone.putTextRect(img, f'{score}%', (x, y - 10))
            cvzone.cornerRect(img, (x, y, w, h))

    # Display the image in a window named 'Image'
    cv2.imshow("Image", img)

    # Exit the loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
