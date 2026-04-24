from ultralytics import YOLO

model = YOLO("runs/detect/train4/weights/best.pt")

results = model("dataset/train/images", conf=0.05, save=True)

print(results[0].boxes)