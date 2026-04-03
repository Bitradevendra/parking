# parking

`parking` is a Python computer-vision project for parking-slot monitoring and vehicle detection using YOLO-based models.

## Overview

The project reads camera frames, detects vehicles, compares detections against configured parking slots, and logs occupancy results for monitoring and analysis.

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
- camera input supported by OpenCV
- model weights and slot configuration files required by the scripts

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running The Project

Start the slot-monitoring script:

```bash
python slots_ditect.py
```

Depending on your workflow, you may also use:

```bash
python slot_return.py
python vehical_ditect.py
```

## How It Works

- `slots_ditect.py` runs detection, checks whether vehicles fall inside configured slots, and logs parking occupancy
- `slot_return.py` and `vehical_ditect.py` support related parking-detection workflows
- OpenCV and YOLO are used for the image-processing pipeline
