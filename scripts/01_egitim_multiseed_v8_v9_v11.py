from pathlib import Path
from ultralytics import YOLO

# Sabit veri ayrimi: 1.705 train / 956 valid / 238 test
DATA_YAML = Path('fixed_data.yaml')
MODELS = {'yolov8s': 'yolov8s.pt', 'yolov9s': 'yolov9s.pt', 'yolo11s': 'yolo11s.pt'}
SEEDS = [42, 123, 777]

for arch, weights in MODELS.items():
    for seed in SEEDS:
        YOLO(weights).train(
            data=str(DATA_YAML),
            epochs=60,
            imgsz=640,
            batch=16,
            seed=seed,
            close_mosaic=10,
            project='runs_multiseed',
            name=f'{arch}_seed{seed}',
            exist_ok=True,
            plots=True,
        )
