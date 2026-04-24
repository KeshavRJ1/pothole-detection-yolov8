from ultralytics import YOLO
import cv2
import csv
import os
from datetime import datetime
import json
from config import CAMERA_URL

cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)

def load_current_location():
    if os.path.exists("current_location.json"):
        with open("current_location.json", "r") as f:
            data = json.load(f)
            return data.get("latitude", ""), data.get("longitude", "")
    return "", ""

# Load trained pothole model
model = YOLO("runs/detect/train4/weights/best.pt")

if not cap.isOpened():
    print("Phone camera stream not opening")
    exit()

# Create folders
os.makedirs("detected_potholes", exist_ok=True)

# CSV file for dashboard data
csv_file = "detected_potholes/detections_clean.csv"

# Create CSV header if file does not exist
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

frame_count = 0
save_interval = 30   # save every 20 frames to avoid duplicates

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame from phone camera")
        break

    frame = cv2.resize(frame, (640, 480))
    frame_count += 1

    # Create one display frame for all cases
    display_frame = frame.copy()
    h, w, _ = display_frame.shape

    # Always draw road detection zone
    cv2.line(display_frame, (0, h // 2), (w, h // 2), (0, 255, 255), 2)
    cv2.putText(
        display_frame,
        "Road detection zone",
        (10, h // 2 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    best_conf = 0
    best_data = None

    # Process only every 3rd frame
    if frame_count % 3 == 0:
        results = model(frame, conf=0.8, imgsz=416, verbose=False)

        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                box_w = x2 - x1
                box_h = y2 - y1
                center_y = (y1 + y2) // 2
                area = box_w * box_h

                # Filter detections
                if center_y > h // 2 and box_w > box_h * 0.8 and conf >= 0.8:
                    if area < 5000:
                        size_level = "Small"
                    elif area < 20000:
                        size_level = "Medium"
                    else:
                        size_level = "Large"

                    # Draw pothole on same display frame
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(
                        display_frame,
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

    # Save only if valid detection found and after interval
    if best_data is not None and frame_count % save_interval == 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pothole_{timestamp}.jpg"
        filepath = os.path.join("detected_potholes", filename)

        cv2.imwrite(filepath, display_frame)

        box_w, box_h, area, size_level = best_data
        latitude, longitude = load_current_location()

        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                filename,
                round(best_conf, 3),
                box_w,
                box_h,
                area,
                size_level,
                latitude,
                longitude,
                timestamp
            ])

        print(f"Saved: {filename} | GPS: {latitude}, {longitude}")

    # Show only one frame
    cv2.imshow("Pothole Detection Save System", display_frame)

    key = cv2.waitKey(1)
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()