# Parking

A practical computer-vision repo for parking-slot monitoring, vehicle detection, and occupancy logging.

## Why It’s Useful

`parking` focuses on a clear real-world problem: look at a live feed, identify vehicles, compare them against known slot zones, and keep a running log of what is free, occupied, or mismatched.

## What It Does

- detects vehicles with YOLO-based models
- compares detections against configured parking polygons
- identifies vacant, occupied, and mismatched slots
- logs session results for later analysis

## Project Structure

```text
parking/
|-- slots_ditect.py
|-- slot_return.py
|-- vehical_ditect.py
|-- requirements.txt
`-- README.md
```

## Requirements

- Python 3.8+
- OpenCV-compatible camera input
- YOLO model weights and slot configuration files expected by the scripts

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Locally

Start the slot-monitoring workflow:

```bash
python slots_ditect.py
```

Related scripts:

```bash
python slot_return.py
python vehical_ditect.py
```

## How It Works

- `slots_ditect.py` runs the core detection loop, checks slot polygons, and records vacancy information.
- `slot_return.py` and `vehical_ditect.py` support adjacent parking-detection workflows.
- OpenCV handles video input while YOLO handles the vehicle-recognition side.

## Best Fit

This repo is useful for prototyping smart parking dashboards, occupancy logging, and camera-based monitoring workflows.
