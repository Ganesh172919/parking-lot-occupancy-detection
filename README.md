# parking-lot-occupancy-detection
Low latency parking slot detector using a live streaming camera URL.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python parking_realtime.py --url <camera_stream_url>
```

## Features
- Real‑time detection of empty and occupied slots
- ONNX model (yolov5s) for fast inference
- CSV output of slot coordinates
``` 
