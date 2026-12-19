import json
from pathlib import Path
import cv2
import pandas as pd
import yaml
from ultralytics import YOLO

# 0: Tehdit -> Yuksek Risk | 1: Notr veya 2: Dost -> Orta Risk | Tespit yok -> Dusuk Risk
def risk_hesapla(siniflar):
    if 0 in siniflar:
        return 'Yuksek'
    if (1 in siniflar) or (2 in siniflar):
        return 'Orta'
    return 'Dusuk'

DATA_YAML = Path('fixed_data.yaml')
BEST_PT = Path('yolov8s_best.pt')
OUT = Path('results/07_durumsal_farkindalik_hud')
OUT.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(DATA_YAML.read_text(encoding='utf-8'))
img_dir = Path(cfg.get('test', DATA_YAML.parent / 'test_split/images'))
model = YOLO(str(BEST_PT))

kayitlar = []
for i, img_p in enumerate(sorted(img_dir.glob('*'))):
    if img_p.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
        continue
    res = model.predict(str(img_p), imgsz=640, conf=0.25, iou=0.50, verbose=False)[0]
    cls_list = res.boxes.cls.cpu().numpy().astype(int).tolist() if (res.boxes is not None and len(res.boxes) > 0) else []
    risk = risk_hesapla(cls_list)
    kayitlar.append({
        'gorsel': img_p.name,
        'risk_seviyesi': risk,
        'Tehdit_sayisi': cls_list.count(0),
        'Notr_sayisi': cls_list.count(1),
        'Dost_sayisi': cls_list.count(2),
    })
    if i < 12:
        kare = res.plot()
        cv2.putText(kare, f'DURUMSAL FARKINDALIK RISK: {risk.upper()}', (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if risk=='Yuksek' else (0, 200, 255), 2)
        cv2.imwrite(str(OUT / f'hud_ornek_{i+1:02d}_{risk}_{img_p.name}'), kare)

df = pd.DataFrame(kayitlar)
df.to_csv(OUT / 'hud_3seviye_test_conf025.csv', index=False)
(OUT / 'hud_3seviye_ozet.json').write_text(json.dumps(df['risk_seviyesi'].value_counts().to_dict(), indent=2, ensure_ascii=False), encoding='utf-8')
