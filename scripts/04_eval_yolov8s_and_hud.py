import json
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, pandas as pd, yaml
from sklearn.metrics import auc, roc_curve
from ultralytics import YOLO

DATA_YAML, BEST_PT = Path('fixed_data.yaml'), Path('yolov8s_best.pt')
model = YOLO(str(BEST_PT))
model.val(data=str(DATA_YAML), split='test', imgsz=640, conf=0.25, iou=0.50, plots=True, project='results/06_yolov8s_en_iyi_roc_matris', name='val_test', exist_ok=True)
