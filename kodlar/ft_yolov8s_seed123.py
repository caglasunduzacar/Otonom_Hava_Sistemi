from pathlib import Path
from ultralytics import YOLO

BASE_CKPT = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/content_runs_yedek/yolov8s_seed123/weights/best.pt")
FT_CKPT = Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_Runs/ft/yolov8s_seed123_ft/weights/best.pt")
DATA_YAML = "/content/Sabit_Split_UAV/fixed_data.yaml"
RUN_FT_IF_MISSING = False

if FT_CKPT.exists():
    print(f"[MEVCUT] {FT_CKPT}")
elif RUN_FT_IF_MISSING and BASE_CKPT.exists():
    model = YOLO(str(BASE_CKPT))
    model.train(
        data=DATA_YAML, epochs=25, imgsz=640, batch=16,
        lr0=1e-4, cls=2.5, box=7.5, seed=123,
        project=str(FT_CKPT.parent.parent.parent), name="yolov8s_seed123_ft", exist_ok=True
    )
else:
    print(f"[EKSIK] {FT_CKPT} | Base: {BASE_CKPT.exists()}")
