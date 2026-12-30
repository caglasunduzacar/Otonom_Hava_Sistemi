from pathlib import Path
from ultralytics import YOLO

BASE_WEIGHTS = "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/content_runs_yedek/yolov8s_seed123/weights/best.pt"
DATA_YAML = "/content/Sabit_Split_UAV/fixed_data.yaml"
SAVE_DIR = Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_Runs/ft")

model = YOLO(BASE_WEIGHTS)
model.train(
    data=DATA_YAML,
    epochs=25,
    imgsz=640,
    batch=16,
    lr0=1e-4,
    cls=2.5,
    box=7.5,
    seed=123,
    project=str(SAVE_DIR),
    name="yolov8s_seed123_ft",
    exist_ok=True,
)
