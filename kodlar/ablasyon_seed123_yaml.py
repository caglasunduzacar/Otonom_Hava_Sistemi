from pathlib import Path
import yaml
from ultralytics import YOLO

ARGS_FILES = {
    "no_hsv": Path("/content/drive/MyDrive/UAV_YOLO_Project/Ablasyon_Seed123_v84239/yolov8s_seed123_no_hsv/args.yaml"),
    "no_mosaic": Path("/content/drive/MyDrive/UAV_YOLO_Project/Ablasyon_Seed123_v84239/yolov8s_seed123_no_mosaic/args.yaml"),
}
SAVE_DIR = Path("/content/drive/MyDrive/UAV_YOLO_Project/Ablasyon_Seed123_v84239")

for tag, cfg_path in ARGS_FILES.items():
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model = YOLO(cfg.get("model", "yolov8s.pt"))
    model.train(
        cfg=str(cfg_path),
        project=str(SAVE_DIR),
        name=f"yolov8s_seed123_{tag}_repro",
        exist_ok=True,
    )
