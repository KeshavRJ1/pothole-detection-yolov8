import os
import cv2
import csv
from datetime import datetime
from ultralytics import YOLO

model = YOLO("runs/detect/train4/weights/best.pt")

image_folder = "images"
output_folder = "detected_potholes"
os.makedirs(output_folder, exist_ok=True)

csv_file = os.path.join(output_folder, "detections_demo.csv")

if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename",
            "confidence",
            "width",
            "height",
            "area",
            "size_level",
            "timestamp"
        ])

for file in os.listdir(image_folder):
    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    path = os.path.join(image_folder, file)
    image = cv2.imread(path)

    if image is None:
        continue

    results = model(image, conf=0.3, verbose=False)
    annotated = image.copy()

    best_conf = 0
    best_data = None

    if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            box_w = x2 - x1
            box_h = y2 - y1
            area = box_w * box_h

            if area < 5000:
                size_level = "Small"
            elif area < 20000:
                size_level = "Medium"
            else:
                size_level = "Large"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                annotated,
                f"pothole {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            if conf > best_conf:
                best_conf = conf
                best_data = (box_w, box_h, area, size_level)

    cv2.imshow("Test Detection", annotated)
    key = cv2.waitKey(1000)
    if key == 27:
        break

    if best_data is not None:
        base_name = os.path.splitext(file)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{base_name}_{timestamp}.jpg"
        filepath = os.path.join(output_folder, filename)

        cv2.imwrite(filepath, annotated)

        box_w, box_h, area, size_level = best_data

        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                filename,
                round(best_conf, 3),
                box_w,
                box_h,
                area,
                size_level,
                timestamp
            ])

        print(f"Saved: {filename}")
    else:
        print(f"No detection in: {file}")

cv2.destroyAllWindows()
print("All images processed.")