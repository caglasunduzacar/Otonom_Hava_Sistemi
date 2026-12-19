from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path('/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml')
if __name__ == '__main__':
    YOLO('yolov8s.pt').train(data=str(DATA_YAML), epochs=60, imgsz=640, batch=16, seed=123, close_mosaic=10, exist_ok=True, plots=True)
