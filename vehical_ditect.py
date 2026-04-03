import cv2
import torch
import numpy as np
import time

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.conf = 0.4  # confidence threshold

# Define vehicle classes based on COCO
VEHICLE_CLASSES = {'car', 'motorcycle', 'bus', 'truck'}

# Initialize camera (0 = default webcam or change to RTSP/CCTV URL)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Press Ctrl+C in terminal to stop.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Resize frame for faster processing
        input_frame = cv2.resize(frame, (640, 480))

        # Run detection
        results = model(input_frame)

        # Convert to pandas dataframe
        detections = results.pandas().xyxy[0]

        closest_vehicle = None
        max_area = 0

        for _, row in detections.iterrows():
            label = row['name']
            if label in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
                area = (x2 - x1) * (y2 - y1)

                # Update closest vehicle (based on largest area)
                if area > max_area:
                    max_area = area
                    closest_vehicle = (x1, y1, x2, y2, label)

        # Draw bounding box for closest vehicle
        if closest_vehicle:
            x1, y1, x2, y2, label = closest_vehicle
            cv2.rectangle(input_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(input_frame, f'{label.upper()}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Display output
        cv2.imshow('Vehicle Detection', input_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nStopping detection...")

finally:
    cap.release()
    cv2.destroyAllWindows()
