# RTDETR TEST KODU.


!pip install -q ultralytics pyyaml

import os
import glob
import yaml
from google.colab import drive
from ultralytics import RTDETR

if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

DATA_YAML = '/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1/data.yaml'
if not os.path.exists(DATA_YAML):
    raise FileNotFoundError(f"❌ data.yaml bulunamadı: {DATA_YAML}")

with open(DATA_YAML, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}

# Geçerli test split varsa 'test', yoksa 'val' kullan
eval_split = 'val'
if cfg.get('test'):
    t_cand = cfg['test'] if os.path.isabs(cfg['test']) else os.path.join(os.path.dirname(DATA_YAML), cfg['test'])
    if os.path.exists(t_cand):
        eval_split = 'test'

best_candidates = [
    '/content/drive/MyDrive/bitirme_projesi/runs_rtdetr/rtdetr_l_uav_ortak_sartlar/weights/best.pt',
    '/content/drive/MyDrive/UAV_YOLO_Project/RTDETR_Dengeli/rtdetr_l_dengeli_35ep/weights/best.pt',
]
best_pt = next((p for p in best_candidates if os.path.exists(p)), None)

if not best_pt:
    pts = sorted(
        [p for p in (
            glob.glob('/content/drive/MyDrive/**/best.pt', recursive=True) +
            glob.glob('/content/runs/**/best.pt', recursive=True)
        ) if 'rtdetr' in p.lower()],
        key=os.path.getmtime,
        reverse=True
    )
    if not pts:
        raise FileNotFoundError("❌ RT-DETR için best.pt ağırlığı bulunamadı!")
    best_pt = pts[0]

print(f"✅ Kullanılan ağırlık: {best_pt} | Split: '{eval_split}'")

model = RTDETR(best_pt)
res = model.val(
    data=DATA_YAML,
    split=eval_split,
    conf=0.25,
    iou=0.6,
    imgsz=640,
    batch=16,
    plots=True,
    name='rtdetr_l_test_ozet'
)

p = float(res.box.mp)
r = float(res.box.mr)
f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
m50 = float(res.box.map50)
m95 = float(res.box.map)

print("=" * 75)
print("RT-DETR-L TEST SONUÇLARI (conf=0.25, iou=0.6)")
print("=" * 75)
print(f"Precision     : {p:.4f}")
print(f"Recall        : {r:.4f}")
print(f"F1-Score      : {f1:.4f}")
print(f"mAP@0.5       : {m50:.4f}")
print(f"mAP@0.5:0.95  : {m95:.4f}")
print(f"Hız (ms)      : {res.speed}")

for idx, cname in res.names.items():
    print(
        f"  - {cname:8s} | P: {res.box.p[idx]:.4f} | R: {res.box.r[idx]:.4f} | "
        f"mAP@0.5: {res.box.ap50[idx]:.4f} | mAP@0.5:0.95: {res.box.ap[idx]:.4f}"
    )
