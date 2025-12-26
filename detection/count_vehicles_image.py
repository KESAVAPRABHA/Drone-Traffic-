from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Load image
img_path = "data/visdrone/VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg"
img = cv2.imread(img_path)

# Run detection
results = model(img)

# Vehicle class IDs
vehicle_classes = [2, 3, 5, 7]

vehicle_count = 0

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])

    if cls_id in vehicle_classes and conf > 0.25:
        vehicle_count += 1

print("Total vehicles detected:", vehicle_count)

# Show output
annotated = results[0].plot()
cv2.imshow("Vehicle Detection & Counting", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
