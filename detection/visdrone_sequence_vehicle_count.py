from ultralytics import YOLO
import cv2
import csv
import os

# Load YOLOv8 nano
model = YOLO("yolov8n.pt")

# VisDrone sequence path
sequence_path = r"C:\traffic_project\data\videos\VisDrone2019-VID-val\sequences\uav0000137_00458_v"
#uav0000117_02622_v

# Output CSV
os.makedirs("analytics", exist_ok=True)
csv_path = "analytics/visdrone_video_counts.csv"

# Vehicle classes (COCO)
vehicle_classes = [2, 3, 5, 7]

# Get sorted frame list
frames = sorted([
    f for f in os.listdir(sequence_path)
    if f.endswith(".jpg")
])

fps = 25  # assumed frame rate
frame_id = 0

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Frame", "Vehicle_Count", "Timestamp(s)"])

    for frame_name in frames:
        frame_path = os.path.join(sequence_path, frame_name)
        frame = cv2.imread(frame_path)

        if frame is None:
            continue

        results = model(frame, verbose=False)

        count = 0
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id in vehicle_classes and conf > 0.25:
                count += 1

        timestamp = round(frame_id / fps, 2)
        writer.writerow([frame_id, count, timestamp])

        # Display
        annotated = results[0].plot()
        cv2.putText(
            annotated,
            f"Vehicles: {count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("VisDrone Real-Time Vehicle Counting", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_id += 1

cv2.destroyAllWindows()
print("✅ VisDrone video sequence processing completed")
