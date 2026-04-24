from ultralytics import YOLO

# Load base model
model = YOLO("yolov8n.pt")

# Train model on your dataset
model.train(
    data="dataset/data.yaml",
    epochs=20,
    imgsz=640
)