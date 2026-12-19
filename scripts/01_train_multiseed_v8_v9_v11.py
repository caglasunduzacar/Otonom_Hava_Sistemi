from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path('fixed_data.yaml')  # 1705 train / 956 valid / 238 test
for arch in ['yolov8s', 'yolov9s', 'yolo11s']:
    for seed in [42, 123, 777]:
        YOLO(f'{arch}.pt').train(
            data=str(DATA_YAML), epochs=60, imgsz=640, batch=16,
            seed=seed, close_mosaic=10, project='runs_multiseed',
            name=f'{arch}_seed{seed}', exist_ok=True, plots=True
        )
