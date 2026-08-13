from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/detect/ppe_detection/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # Run detection
    results = model.predict(
        source=frame,
        conf=0.5,
        verbose=False
    )

    # Draw detections
    annotated_frame = results[0].plot()

    # Show result
    cv2.imshow("PPE Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()