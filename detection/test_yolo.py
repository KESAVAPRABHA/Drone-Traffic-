from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # nano model

# Load one VisDrone image
img_path = "data/visdrone/VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg"
img = cv2.imread(img_path)

# Run detection
results = model(img)

# Show output
annotated = results[0].plot()
cv2.imshow("Detection", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
