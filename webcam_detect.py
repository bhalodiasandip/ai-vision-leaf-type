from ultralytics import YOLO
import cv2
import json

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

saved = False  # flag to avoid multiple saves

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.25)

    # Check if any object detected
    if len(results[0].boxes) > 0 and not saved:
        annotated_frame = results[0].plot()

        # Save image
        cv2.imwrite("detected_output.jpg", annotated_frame)
        print("✅ Detection found. Image saved as detected_output.jpg")
        # Bounding box coordinates
        
        box = results[0].boxes[0]  # first detected object
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Center point
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Fake depth (area of bounding box)
        z_value = int((x2 - x1) * (y2 - y1))
        data = {
            "x": center_x,
            "y": center_y,
            "z": z_value
        }

        json_output = json.dumps(data)
        print("📦 JSON Output:", json_output)

        saved = True
        break  # Exit loop automatically

    # Optional: show live feed (remove if not needed)
    cv2.imshow("Leaf Detection - Live", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()