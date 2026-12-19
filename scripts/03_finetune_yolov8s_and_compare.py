from pathlib import Path
import pandas as pd
from ultralytics import YOLO

DATA_YAML = Path('fixed_data.yaml')
BASE_PT, FT_PT = Path('yolov8s_best.pt'), Path('best_finetuned.pt')
# Referans FT egitimi:
# YOLO(str(BASE_PT)).train(data=str(DATA_YAML), epochs=20, imgsz=640, batch=16, lr0=1e-4, close_mosaic=10, project='runs_ft', name='yolov8s_ft', exist_ok=True)
rows = []
for lbl, p in [('base', BASE_PT), ('finetuned', FT_PT)]:
    ev = YOLO(str(p)).val(data=str(DATA_YAML), split='test', imgsz=640, conf=0.25, iou=0.50, plots=False, verbose=False)
    rows.append({'varyant': lbl, 'P': ev.box.mp, 'R': ev.box.mr, 'mAP50': ev.box.map50, 'mAP50_95': ev.box.map})
pd.DataFrame(rows).to_csv('results/05_yolov8s_secim_ve_ft_karsilastirma/yolov8s_base_vs_ft_conf025.csv', index=False)
