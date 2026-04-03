import cv2
import json
import csv
import os
from datetime import datetime
from ultralytics import YOLO
from utils import point_inside_polygon, bbox_center, draw_polygon_with_label

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Load slot configuration
with open("slots_config.json", "r") as f:
    config = json.load(f)

slots = config["slots"]
vehicle_classes = ["car", "motorcycle", "truck", "bus"]
status_colors = {
    "vacant": (0, 255, 0),
    "occupied": (0, 0, 255),
    "mismatch": (0, 165, 255)
}

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)
log_file = "logs/parking_log.csv"

# Initialize CSV log
if not os.path.exists(log_file):
    with open(log_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Total Vacant", "Vacant Car", "Vacant Motorcycle", "Vacant Truck", "Slot Details"])

# Start video stream
cap = cv2.VideoCapture(0)

print("Running... Press Ctrl+C or 'q' to stop.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        detections = results.boxes

        vehicle_detections = []

        for box in detections:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            if label in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center = bbox_center((x1, y1, x2, y2))
                vehicle_detections.append({
                    "label": label,
                    "bbox": (x1, y1, x2, y2),
                    "center": center
                })
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        # Track vacant slots
        total_vacant = 0
        vacant_by_type = {"car": [], "motorcycle": [], "truck": []}

        # Check each slot
        for slot in slots:
            slot_id = slot["id"]
            slot_type = slot["type"]
            polygon = slot["points"]
            slot_status = "vacant"
            color = status_colors["vacant"]

            match_found = False
            for vehicle in vehicle_detections:
                if point_inside_polygon(vehicle["center"], polygon):
                    if vehicle["label"] == slot_type:
                        slot_status = f"occupied: {vehicle['label']}"
                        color = status_colors["occupied"]
                    else:
                        slot_status = f"mismatch: {vehicle['label']}"
                        color = status_colors["mismatch"]
                    match_found = True
                    break

            if not match_found:
                total_vacant += 1
                if slot_type in vacant_by_type:
                    vacant_by_type[slot_type].append({
                        "id": slot_id,
                        "coords": polygon
                    })

            draw_polygon_with_label(frame, polygon, color, f"{slot_id} | {slot_status}")

        # Show frame
        cv2.imshow("Parking Monitor", frame)

        # Log to CSV
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_file, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                total_vacant,
                len(vacant_by_type["car"]),
                len(vacant_by_type["motorcycle"]),
                len(vacant_by_type["truck"]),
                json.dumps(vacant_by_type)
            ])

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("Stopped manually.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Session ended. Logs saved to logs/parking_log.csv")
