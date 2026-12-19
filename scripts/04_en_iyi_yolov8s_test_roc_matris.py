import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import auc, roc_curve
from ultralytics import YOLO

DATA_YAML = Path('fixed_data.yaml')
BEST_PT = Path('yolov8s_best.pt')
OUT = Path('results/06_yolov8s_en_iyi_roc_matris')
OUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(BEST_PT))
model.val(data=str(DATA_YAML), split='test', imgsz=640, conf=0.25, iou=0.50, plots=True, project=str(OUT), name='val_test', exist_ok=True)
