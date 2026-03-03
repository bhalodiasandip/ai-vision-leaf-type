from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

results = model("both.jpg", conf=0.10)
# print(results)
# Get annotated frame
annotated_frame = results[0].plot()

# Save output image instead of imshow
cv2.imwrite("output_detected.jpg", annotated_frame)

print("Detection saved as output_detected.jpg")