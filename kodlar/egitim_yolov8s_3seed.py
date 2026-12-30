from pathlib import Path
from ultralytics import YOLO

SAVE_DIR = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/runs")

# Kaynak: /content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/runs/yolov8s_seed42/args.yaml
model = YOLO("yolov8s.pt")
model.train(
    data="/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV (1)/fixed_data.yaml",
    epochs=100,
    patience=20,
    imgsz=640,
    batch=16,
    optimizer="AdamW",
    lr0=0.001,
    cos_lr=True,
    box=7.5,
    cls=0.5,
    seed=42,
    project=str(SAVE_DIR),
    name="yolov8s_seed42",
    exist_ok=True,
)

# Kaynak: /content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/runs/yolov8s_seed123/args.yaml
model = YOLO("yolov8s.pt")
model.train(
    data="/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml",
    epochs=100,
    patience=20,
    imgsz=640,
    batch=16,
    optimizer="AdamW"
    lr0=0.001,
    cos_lr=True,
    box=7.5,
    cls=0.5,
    seed=123,
    project=str(SAVE_DIR),
    name="yolov8s_seed123",
    exist_ok=True,
)

# Kaynak: /content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/runs/yolov8s_seed777/args.yaml
model = YOLO("yolov8s.pt")
model.train(
    data="/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml",
    epochs=100,
    patience=20,
    imgsz=640,
    batch=16,
    optimizer="AdamW",
    lr0=0.001,
    cos_lr=True,
    box=7.5,
    cls=0.5,
    seed=777,
    project=str(SAVE_DIR),
    name="yolov8s_seed777",
    exist_ok=True,
)
