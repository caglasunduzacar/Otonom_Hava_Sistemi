from pathlib import Path
import pandas as pd
from ultralytics import YOLO

DATA_YAML = Path('fixed_data.yaml')
BASE_PT = Path('yolov8s_best.pt')
FT_PT = Path('best_finetuned.pt')

# Fine-tuning egitim komutu (dusuk ogrenme orani ile ince ayar):
# YOLO(str(BASE_PT)).train(data=str(DATA_YAML), epochs=20, imgsz=640, batch=16, lr0=1e-4, close_mosaic=10, project='runs_ft', name='yolov8s_ft', exist_ok=True)

rows = []
for etiket, agirlik in [('yolov8s_base', BASE_PT), ('yolov8s_finetuned', FT_PT)]:
    ev = YOLO(str(agirlik)).val(data=str(DATA_YAML), split='test', imgsz=640, conf=0.25, iou=0.50, plots=False, verbose=False)
    rows.append({
        'varyant': etiket,
        'Precision': round(float(ev.box.mp), 4),
        'Recall': round(float(ev.box.mr), 4),
        'mAP50': round(float(ev.box.map50), 4),
        'mAP50_95': round(float(ev.box.map), 4),
    })
pd.DataFrame(rows).to_csv('results/05_yolov8s_secim_ve_ft_karsilastirma/yolov8s_base_vs_ft_conf025.csv', index=False)
