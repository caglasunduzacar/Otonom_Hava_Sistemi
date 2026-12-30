from pathlib import Path
from ultralytics import YOLO

DATA_YAML = "/content/Sabit_Split_UAV/fixed_data.yaml"
SEEDS = [42, 123, 777]
SAVE_DIR = Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_Runs/yolo11s")

for seed in SEEDS:
    model = YOLO("yolo11s.pt")
    model.train(
        data=DATA_YAML,
        epochs=50,
        imgsz=640,
        batch=16,
        seed=seed,
        project=str(SAVE_DIR),
        name=f"yolo11s_seed{seed}",
        exist_ok=True,
    )
