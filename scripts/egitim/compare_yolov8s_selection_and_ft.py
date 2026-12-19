from pathlib import Path
import pandas as pd
from ultralytics import YOLO
DATA = Path('/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml')
rows = []
for lbl, pt in [('base', Path('yolov8s_best.pt')), ('ft', Path('best_finetuned.pt'))]:
    if pt.exists():
        ev = YOLO(str(pt)).val(data=str(DATA), split='test', imgsz=640, conf=0.25, iou=0.50, plots=False, verbose=False)
        rows.append({'varyant': lbl, 'mAP50': float(ev.box.map50), 'mAP50_95': float(ev.box.map)})
pd.DataFrame(rows).to_csv('results/05_yolov8s_secim_ve_ft_karsilastirma/base_vs_ft.csv', index=False)
