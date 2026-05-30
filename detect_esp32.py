import cv2
import supervision as sv
from ultralytics import YOLO

# === Your ESP32-CAM stream URL ===
ESP32_URL = "http://10.112.159.252:81/stream"

# Open ESP32-CAM stream
video = cv2.VideoCapture(ESP32_URL)
video.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Load YOLOv8 model (nano = fastest)
model = YOLO("yolov8n.pt")

# Setup annotators
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# ⚙ Get frame size for saving video
ret, frame = video.read()
if not ret:
    print("⚠ Could not read initial frame. Check camera connection.")
    exit()

height, width = frame.shape[:2]

# 🎬 Setup video writer (output file)
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # codec
out = cv2.VideoWriter('output.avi', fourcc, 10, (width, height))

print("🚀 Starting ESP32-CAM Object Detection and Recording...")
print("💡 Press 'Q' to stop and save the video.")

while True:
    ret, frame = video.read()
    if not ret:
        print("⚠ Could not read frame. Check ESP32-CAM connection.")
        break

    # Run YOLO detection
    results = model(frame)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = detections[detections.confidence > 0.5]

    # Generate labels
    labels = [results.names[int(cid)] for cid in detections.class_id]

    # Draw bounding boxes and labels
    frame = box_annotator.annotate(scene=frame, detections=detections)
    frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)

    # Add "Press Q to Quit" text on screen
    cv2.putText(frame, "Press 'Q' to Quit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Write frame to output video
    out.write(frame)

    # Show live video
    cv2.imshow("ESP32-CAM Detection + Recording", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:  # Q or ESC to quit
        print("🛑 Stopping and saving video...")
        break

# 🧹 Cleanup
video.release()
out.release()
cv2.destroyAllWindows()
print("✅ Video saved as 'output.avi' in your project folder.")
