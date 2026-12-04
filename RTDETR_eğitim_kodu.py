# VERİ ÖN İŞLEMELİ RTDETR EĞİTİM KODU.


import os
import yaml
from ultralytics import RTDETR

ORIG_YAML = "/content/drive/MyDrive/UAV_YOLO_GitHub_Clean/dataset_labels/Uav-Military-Object-Detectio-1_data.yaml"
DATASET_ROOT = "/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1"
FIXED_YAML = "/content/rtdetr_preprocessed.yaml"

PROJECT_SAVE_DIR = "/content/drive/MyDrive/bitirme_projesi/runs_rtdetr"
RUN_NAME = "rtdetr_l_uav_ortak_sartlar"

with open(ORIG_YAML, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg["path"] = DATASET_ROOT
cfg["train"] = "train/images"
cfg["val"] = "valid/images"
if os.path.exists(os.path.join(DATASET_ROOT, "test_synthetic/images")):
    cfg["test"] = "test_synthetic/images"

with open(FIXED_YAML, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

print("Train var mı?:", os.path.exists(os.path.join(DATASET_ROOT, cfg["train"])))
print("Val var mı?:", os.path.exists(os.path.join(DATASET_ROOT, cfg["val"])))

model = RTDETR("rtdetr-l.pt")

train_results = model.train(
    data=FIXED_YAML,
    epochs=60,
    patience=15,
    imgsz=640,
    batch=16,
    seed=42,
    cos_lr=True,
    close_mosaic=10,
    hsv_h=0.015,
    hsv_s=0.70,
    hsv_v=0.45,
    scale=0.55,
    degrees=5.0,
    translate=0.10,
    fliplr=0.5,
    mosaic=1.0,
    copy_paste=0.15,
    amp=True,
    device=0,
    project=PROJECT_SAVE_DIR,
    name=RUN_NAME,
    exist_ok=True
)
