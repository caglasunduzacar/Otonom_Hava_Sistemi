from pathlib import Path
from ultralytics import YOLO

DATA_YAML = "/content/Sabit_Split_UAV/fixed_data.yaml"
SEEDS = [42, 123, 777]
DRIVE_ROOT = Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_Runs/yolov9s")
RUN_TRAIN_IF_MISSING = False

for seed in SEEDS:
    ckpt = DRIVE_ROOT / f"yolov9s_seed{seed}" / "weights" / "best.pt"
    if ckpt.exists():
        print(f"[MEVCUT] {ckpt}")
        continue
    if RUN_TRAIN_IF_MISSING:
        model = YOLO("yolov9s.pt")
        model.train(
            data=DATA_YAML, epochs=50, imgsz=640, batch=16,
            seed=seed, project=str(DRIVE_ROOT), name=f"yolov9s_seed{seed}", exist_ok=True
        )
    else:
        print(f"[EKSIK] {ckpt}")
