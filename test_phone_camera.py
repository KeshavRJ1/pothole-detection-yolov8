import cv2

phone_camera_url = "http://192.168.0.102:8080/video"

cap = cv2.VideoCapture(phone_camera_url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("Phone camera not opening")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    cv2.imshow("Phone Camera Test", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()