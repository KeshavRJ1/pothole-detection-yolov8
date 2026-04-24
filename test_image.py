from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model("images/bus.jpg")

results[0].show()