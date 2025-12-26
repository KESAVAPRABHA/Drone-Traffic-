from ultralytics import YOLO
import cv2
import csv
import os
from tqdm import tqdm

# Load YOLOv8 nano (lightweight)
model = YOLO("yolov8n.pt")

# Image folder
image_dir = "data/visdrone/VisDrone2019-DET-val/images"

# Output CSV
os.makedirs("analytics", exist_ok=True)
csv_path = "analytics/vehicle_counts_all.csv"

# Vehicle classes (COCO)
vehicle_classes = [2, 3, 5, 7]

# Create CSV
with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Image_Name", "Vehicle_Count"])

    for img_name in tqdm(os.listdir(image_dir)):
        if not img_name.lower().endswith((".jpg", ".png")):
            continue

        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        results = model(img, verbose=False)

        count = 0
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if cls_id in vehicle_classes and conf > 0.25:
                count += 1

        writer.writerow([img_name, count])

print("✅ Vehicle counting completed for all images")
