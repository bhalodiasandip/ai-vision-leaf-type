import os
import cv2
import albumentations as A

# Paths
image_path = "leaf_dataset/images/train/jamfal_train.jpg"
label_path = "leaf_dataset/labels/train/jamfal_train.txt"

output_img_dir = "leaf_dataset/images/train"
output_lbl_dir = "leaf_dataset/labels/train"

# Read original image
image = cv2.imread(image_path)
h, w = image.shape[:2]

# Read YOLO label
with open(label_path, "r") as f:
    line = f.readline().strip().split()

class_id = int(line[0])
x_center = float(line[1])
y_center = float(line[2])
width = float(line[3])
height = float(line[4])

# Convert YOLO -> Pascal VOC format
x1 = int((x_center - width / 2) * w)
y1 = int((y_center - height / 2) * h)
x2 = int((x_center + width / 2) * w)
y2 = int((y_center + height / 2) * h)

bbox = [x1, y1, x2, y2]

# Define augmentation pipeline
transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomBrightnessContrast(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.GaussianBlur(p=0.3),
        A.RandomScale(scale_limit=0.2, p=0.5),
    ],
    bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]),
)

# Generate 50 variations
for i in range(50,100):
    augmented = transform(
        image=image,
        bboxes=[bbox],
        class_labels=[class_id],
    )

    aug_img = augmented["image"]
    aug_bbox = augmented["bboxes"][0]

    # Convert back to YOLO format
    x1, y1, x2, y2 = aug_bbox
    x_center = ((x1 + x2) / 2) / w
    y_center = ((y1 + y2) / 2) / h
    width = (x2 - x1) / w
    height = (y2 - y1) / h

    # Save image
    img_name = f"leaf_aug_{i}.jpg"
    lbl_name = f"leaf_aug_{i}.txt"

    cv2.imwrite(os.path.join(output_img_dir, img_name), aug_img)

    # Save label
    with open(os.path.join(output_lbl_dir, lbl_name), "w") as f:
        f.write(f"{class_id} {x_center} {y_center} {width} {height}")

print("Augmentation complete. 50 images generated.")