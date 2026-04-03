import cv2
import numpy as np
import time
import math
from datetime import datetime

# Sample fixed parking slots metadata (you can load this from a JSON or config)
# Each slot has: id, polygon points, size_class, status ("Occupied" or "Vacant")
parking_slots = [
    {"id": "S1", "points": [(100, 100), (200, 100), (200, 200), (100, 200)], "size": "Small", "status": "Vacant"},
    {"id": "S2", "points": [(250, 100), (350, 100), (350, 210), (250, 210)], "size": "Medium", "status": "Vacant"},
    {"id": "S3", "points": [(400, 100), (550, 100), (550, 230), (400, 230)], "size": "Large", "status": "Occupied"},
    # Add more slots as needed
]

# Mapping vehicle type to required slot size classes (smallest acceptable size)
vehicle_slot_map = {
    "motorcycle": ["Small", "Medium", "Large"],
    "car": ["Medium", "Large"],
    "truck": ["Large"]
}

# Helper function: calculate polygon center
def polygon_center(points):
    pts = np.array(points, np.int32)
    M = cv2.moments(pts)
    if M['m00'] == 0:
        return np.mean(pts, axis=0)
    cx = int(M['m10']/M['m00'])
    cy = int(M['m01']/M['m00'])
    return (cx, cy)

# Helper: Euclidean distance between two points
def euclidean_dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

# Simulated function: gets vehicle detections from YOLOv8 (replace with real detection)
def get_vehicle_detections(frame):
    # Return list of dicts with keys: 'bbox'=(x1,y1,x2,y2), 'type'=vehicle_type string
    # Example simulated detections (random or fixed)
    # For real use, run YOLOv8 inference and parse outputs here
    return [
        {"bbox": (120, 150, 180, 210), "type": "car"},
        # Add more detections here
    ]

def draw_polygon(frame, points, color, thickness=2):
    pts = np.array(points, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thickness)

def main_loop():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        vehicle_detections = get_vehicle_detections(frame)

        recommended_slot_info = None
        min_distance = float('inf')

        # Process each detected vehicle
        for vehicle in vehicle_detections:
            v_type = vehicle["type"]
            bbox = vehicle["bbox"]
            # Calculate vehicle center
            v_center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

            # Find suitable vacant slots by size
            suitable_sizes = vehicle_slot_map.get(v_type, [])
            suitable_slots = [s for s in parking_slots if s["status"] == "Vacant" and s["size"] in suitable_sizes]

            # Find nearest suitable slot
            for slot in suitable_slots:
                slot_center = polygon_center(slot["points"])
                dist = euclidean_dist(v_center, slot_center)
                if dist < min_distance:
                    min_distance = dist
                    recommended_slot_info = {
                        "vehicle_type": v_type,
                        "slot_id": slot["id"],
                        "slot_coords": slot["points"],
                        "slot_center": slot_center
                    }

            # Draw vehicle bbox and label
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 255, 0), 2)
            cv2.putText(frame, v_type.upper(), (bbox[0], bbox[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Draw parking slots polygons and status
        for slot in parking_slots:
            color = (0, 255, 0) if slot["status"] == "Vacant" else (0, 0, 255)
            draw_polygon(frame, slot["points"], color)
            center = polygon_center(slot["points"])
            cv2.putText(frame, f'{slot["id"]} ({slot["size"]})', (center[0]-40, center[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Show recommended slot info on frame
        if recommended_slot_info:
            rec = recommended_slot_info
            # Draw recommended slot polygon in blue
            draw_polygon(frame, rec["slot_coords"], (255, 0, 0), thickness=3)
            text = f"Recommended Slot → {rec['slot_id']} Coord: {rec['slot_center']} for {rec['vehicle_type'].upper()}"
            cv2.putText(frame, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 0, 0), 2)

        cv2.imshow("Parking Slot Recommendation", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Stopped by user.")
            break

        # Auto restart every 20 seconds
        if time.time() - start_time > 20:
            print("Restarting detection process...")
            start_time = time.time()
            # You can reset/reload variables here if needed
            # For demo, nothing special needed

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_loop()
