from ultralytics import YOLO
import cv2
from config import CAMERA_URL

cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)

# Load trained pothole model
model = YOLO("runs/detect/train4/weights/best.pt")

if not cap.isOpened():
    print("Phone camera stream not opening")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame from phone camera")
        import time
        time.sleep(0.1)  # Brief pause before retry
        continue

    h, w, _ = frame.shape

    # Run pothole detection
    results = model(frame, conf=0.8, verbose=False)

    annotated = frame.copy()

    if len(results) > 0 and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            box_w = x2 - x1
            box_h = y2 - y1
            center_y = (y1 + y2) // 2

            # Filtering rule
            if center_y > h // 2 and box_w > box_h * 0.8 and conf >= 0.8:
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

    # Show road zone line
    cv2.line(annotated, (0, h // 2), (w, h // 2), (0, 255, 255), 2)
    cv2.putText(
        annotated,
        "Road detection zone",
        (10, h // 2 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.imshow("Live Pothole Detection - Phone Camera", annotated)

    key = cv2.waitKey(1)
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()