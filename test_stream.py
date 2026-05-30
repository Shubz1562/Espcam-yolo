import cv2

ESP32_URL = "http://10.112.159.19:81/stream"  # 👈 your stream URL

cap = cv2.VideoCapture(ESP32_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("❌ Could not open stream.")
else:
    print("✅ Stream opened successfully. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No frame received. Check connection.")
        break

    cv2.imshow("ESP32-CAM Stream Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
