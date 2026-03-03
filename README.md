# 🌿 AI Vision for Agri Weeding Robot (India)

This project is an AI-based vision system designed for agricultural weeding applications in Indian farms.

It detects leaves (currently:
- **Asopalav**
- **Jamfal**

using YOLO object detection and outputs object location as structured JSON (x, y, z) coordinates.

---

## 🚀 Features

- Leaf detection using YOLO (Ultralytics)
- Dataset augmentation using Albumentations
- Webcam-based real-time detection
- Automatic image capture on detection
- JSON output of detected object's center coordinates
- Designed as Vision Module for Agri Robot pipeline

---

## 📁 Project Structure
leaf_dataset/
├── images/
├── labels/
├── leaf_dataset.yaml

augment_dataset.py
detect_leaf_test.py
webcam_detect.py
requirements.txt


---

## ⚙️ Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

yolo task=detect mode=train model=yolov8n.pt data=leaf_dataset/leaf_dataset.yaml epochs=50 imgsz=640

#Real-Time Webcam Detection
python detect_leaf_test.py

#Output
#output_detected.jpg
#{"x": 312, "y": 178, "z": 14560}
```
JSON Output Meaning
x → Center X pixel
y → Center Y pixel
z → Bounding box area (used as pseudo-depth)

This data is intended for:
AI Vision → EC Engineer → Control Engineer → Mechanical System

Vision for Agri Robot (India)
Goal:
Detect weeds
Provide coordinate output
Enable precise robotic weeding
Keep system affordable for Indian farmers

Future Improvements
Real depth estimation (stereo camera / LiDAR)
Multi-crop support
Robust field generalization
Pixel-to-mm coordinate calibration
Edge deployment optimization