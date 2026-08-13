from ultralytics import YOLO

model = YOLO("runs/detect/ppe_detection-2/weights/best.pt")

results = model.predict(
    source="test2.jpg",
    conf=0.5,
    save=True
)

print("Detection completed!")