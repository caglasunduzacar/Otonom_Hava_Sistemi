# Untitled4.ipynb - TEST KODU


# --- Hucre 5 ---
from pathlib import Path
import random
import shutil
import yaml

# Kısayol klasöründeki gerçek data.yaml yolunu kontrol edin:
SOURCE_YAML = Path(
    "/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1/data.yaml"
)
assert SOURCE_YAML.exists(), f"Kaynak data.yaml bulunamadı: {SOURCE_YAML}"

OUT_DIR = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV")
TEST_RATIO = 0.20  # mevcut valid setinin %20'si test, %80'i yeni valid olur
SEED = 42

cfg = yaml.safe_load(SOURCE_YAML.read_text(encoding="utf-8"))
base_dir = Path(cfg["path"]) if cfg.get("path") else SOURCE_YAML.parent


def resolve_split_dir(entry):
  p = Path(entry)
  if not p.is_absolute():
    p = (base_dir / p).resolve()
  return p


orig_valid_img_dir = resolve_split_dir(cfg["val"])
orig_valid_lbl_dir = orig_valid_img_dir.parent / "labels"
if not orig_valid_lbl_dir.exists() and orig_valid_img_dir.name == "images":
  orig_valid_lbl_dir = orig_valid_img_dir.parent.parent / "labels"

img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
all_imgs = sorted(
    [p for p in orig_valid_img_dir.rglob("*") if p.suffix.lower() in img_exts]
)
assert len(all_imgs) > 0, f"Doğrulama görseli bulunamadı: {orig_valid_img_dir}"

rng = random.Random(SEED)
shuffled = all_imgs.copy()
rng.shuffle(shuffled)

n_test = max(1, int(len(shuffled) * TEST_RATIO))
test_imgs_list = sorted(shuffled[:n_test])
new_val_imgs_list = sorted(shuffled[n_test:])

new_val_img_out = OUT_DIR / "valid" / "images"
new_val_lbl_out = OUT_DIR / "valid" / "labels"
new_test_img_out = OUT_DIR / "test_split" / "images"
new_test_lbl_out = OUT_DIR / "test_split" / "labels"

for d in [new_val_img_out, new_val_lbl_out, new_test_img_out, new_test_lbl_out]:
  d.mkdir(parents=True, exist_ok=True)


def copy_items(img_list, dst_img_dir, dst_lbl_dir):
  copied_lbl = 0
  for img_path in img_list:
    shutil.copy2(img_path, dst_img_dir / img_path.name)
    lbl_path = orig_valid_lbl_dir / f"{img_path.stem}.txt"
    if lbl_path.exists():
      shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
      copied_lbl += 1
  return copied_lbl


val_lbl_count = copy_items(new_val_imgs_list, new_val_img_out, new_val_lbl_out)
test_lbl_count = copy_items(test_imgs_list, new_test_img_out, new_test_lbl_out)

train_path = resolve_split_dir(cfg["train"])

fixed_cfg = {
    "path": str(OUT_DIR),
    "train": str(train_path),
    "val": str(new_val_img_out),
    "test": str(new_test_img_out),
    "nc": cfg.get("nc", 3),
    "names": cfg.get("names", ["Tehdit", "Dost", "Notr"]),
}

FIXED_YAML = OUT_DIR / "fixed_data.yaml"
FIXED_YAML.write_text(
    yaml.safe_dump(fixed_cfg, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)

print(f"Eski valid görsel sayısı : {len(all_imgs)}")
print(f"Yeni valid görsel sayısı : {len(new_val_imgs_list)} (etiket: {val_lbl_count})")
print(f"Yeni test görsel sayısı  : {len(test_imgs_list)} (etiket: {test_lbl_count})")
print("Sabit YAML hazır         :", FIXED_YAML)


# --- Hucre 7 ---
from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from google.colab import drive
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

my_drive = Path("/content/drive/MyDrive")
found_yamls = list(my_drive.rglob("fixed_data.yaml"))
assert len(found_yamls) > 0, "fixed_data.yaml bulunamadı!"

FIXED_YAML = found_yamls[0]
cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))

train_p = Path(str(cfg.get("train", "")))
if not train_p.exists():
    cand_trains = [
        p for p in my_drive.rglob("images")
        if p.parent.name.lower() == "train" and "uav" in str(p).lower()
    ]
    if cand_trains:
        cfg["train"] = str(cand_trains[0].resolve())
        cfg["path"] = str(FIXED_YAML.parent.resolve())
        cfg["val"] = str((FIXED_YAML.parent / "valid" / "images").resolve())
        cfg["test"] = str((FIXED_YAML.parent / "test_split" / "images").resolve())

# İstenen sınıf eşleşmesi: 0: Tehdit, 1: Notr, 2: Dost
target_names = {0: "Tehdit", 1: "Notr", 2: "Dost"}
cfg["nc"] = 3
cfg["names"] = target_names
FIXED_YAML.write_text(
    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)
assert cfg.get("names") == target_names

# Modeli buradan seçin: "yolov8s" veya "yolov9s"
MODEL_TAG = "yolov8s"
WEIGHTS = f"{MODEL_TAG}.pt"
SEED = 42

OUT_ROOT = my_drive / "Yeni_Proje_UAV_YOLO_3Seed"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

device = 0 if torch.cuda.is_available() else "cpu"
print(f"CUDA aktif mi   : {torch.cuda.is_available()}")
print(f"Çalışma cihazı  : {device}")
print(f"Kullanılan YAML : {FIXED_YAML}")
print(f"Sınıflar        : {cfg.get('names')}")
print(f"Model / Seed    : {MODEL_TAG} / {SEED}")

run_name = f"{MODEL_TAG}_seed{SEED}"
run_dir = OUT_ROOT / "runs" / run_name
last_pt = run_dir / "weights" / "last.pt"

if last_pt.exists():
    print(f"Yarım kalan eğitim bulundu, devam ediliyor: {last_pt}")
    model = YOLO(str(last_pt))
    results = model.train(resume=True, device=device)
else:
    print(f"Yeni eğitim başlıyor: {run_name}")
    model = YOLO(WEIGHTS)
    results = model.train(
        data=str(FIXED_YAML),
        epochs=100,
        patience=20,
        imgsz=640,
        batch=16,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        dropout=0.1,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        seed=SEED,
        device=device,
        project=str(OUT_ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

save_dir = Path(results.save_dir)
best_pt = save_dir / "weights" / "best.pt"
results_csv = save_dir / "results.csv"

seed_out_dir = OUT_ROOT / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

if best_pt.exists():
    shutil.copy2(best_pt, seed_out_dir / "best.pt")
if results_csv.exists():
    shutil.copy2(results_csv, seed_out_dir / "results.csv")

map50, map50_95 = None, None
if results_csv.exists():
    df = pd.read_csv(results_csv)
    c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
    c5095 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
    if c50 and len(df) > 0:
        map50 = float(df[c50].max())
    if c5095 and len(df) > 0:
        map50_95 = float(df[c5095].max())

ozet_df = pd.DataFrame([{
    "model": MODEL_TAG,
    "seed": SEED,
    "best_mAP50": map50,
    "best_mAP50_95": map50_95,
    "best_pt": str(seed_out_dir / "best.pt"),
}])
ozet_csv = OUT_ROOT / f"{MODEL_TAG}_seed{SEED}_ozet.csv"
ozet_df.to_csv(ozet_csv, index=False)
print(ozet_df.to_string(index=False))
print("Kaydedildi:", ozet_csv)


# --- Hucre 8 ---
from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

FIXED_YAML = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
assert FIXED_YAML.exists(), f"fixed_data.yaml bulunamadı: {FIXED_YAML}"

cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))
target_names = {0: "Tehdit", 1: "Notr", 2: "Dost"}
cfg["nc"] = 3
cfg["names"] = target_names
FIXED_YAML.write_text(
    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)

MODEL_TAG = "yolov8s"
WEIGHTS = "yolov8s.pt"
SEED = 123  # İkinci seed

OUT_ROOT = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

device = 0 if torch.cuda.is_available() else "cpu"
print(f"CUDA aktif mi   : {torch.cuda.is_available()}")
print(f"Çalışma cihazı  : {device}")
print(f"Kullanılan YAML : {FIXED_YAML}")
print(f"Sınıflar        : {cfg.get('names')}")
print(f"Model / Seed    : {MODEL_TAG} / {SEED}")

run_name = f"{MODEL_TAG}_seed{SEED}"
run_dir = OUT_ROOT / "runs" / run_name
last_pt = run_dir / "weights" / "last.pt"

if last_pt.exists():
    print(f"Yarım kalan eğitim bulundu, devam ediliyor: {last_pt}")
    model = YOLO(str(last_pt))
    results = model.train(resume=True, device=device)
else:
    print(f"Yeni eğitim başlıyor: {run_name}")
    model = YOLO(WEIGHTS)
    results = model.train(
        data=str(FIXED_YAML),
        epochs=100,
        patience=20,
        imgsz=640,
        batch=16,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        dropout=0.1,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        seed=SEED,
        device=device,
        project=str(OUT_ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

save_dir = Path(results.save_dir)
best_pt = save_dir / "weights" / "best.pt"
results_csv = save_dir / "results.csv"

seed_out_dir = OUT_ROOT / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

if best_pt.exists():
    shutil.copy2(best_pt, seed_out_dir / "best.pt")
if results_csv.exists():
    shutil.copy2(results_csv, seed_out_dir / "results.csv")

map50, map50_95 = None, None
if results_csv.exists():
    df = pd.read_csv(results_csv)
    c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
    c5095 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
    if c50 and len(df) > 0:
        map50 = float(df[c50].max())
    if c5095 and len(df) > 0:
        map50_95 = float(df[c5095].max())

ozet_df = pd.DataFrame([{
    "model": MODEL_TAG,
    "seed": SEED,
    "best_mAP50": map50,
    "best_mAP50_95": map50_95,
    "best_pt": str(seed_out_dir / "best.pt"),
}])
ozet_csv = OUT_ROOT / f"{MODEL_TAG}_seed{SEED}_ozet.csv"
ozet_df.to_csv(ozet_csv, index=False)
print(ozet_df.to_string(index=False))
print("Kaydedildi:", ozet_csv)


# --- Hucre 9 ---
from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

FIXED_YAML = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
assert FIXED_YAML.exists(), f"fixed_data.yaml bulunamadı: {FIXED_YAML}"

cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))
target_names = {0: "Tehdit", 1: "Notr", 2: "Dost"}
cfg["nc"] = 3
cfg["names"] = target_names
FIXED_YAML.write_text(
    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)

MODEL_TAG = "yolov8s"
WEIGHTS = "yolov8s.pt"
SEED = 777  # Üçüncü seed

OUT_ROOT = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

device = 0 if torch.cuda.is_available() else "cpu"
print(f"CUDA aktif mi   : {torch.cuda.is_available()}")
print(f"Çalışma cihazı  : {device}")
print(f"Kullanılan YAML : {FIXED_YAML}")
print(f"Sınıflar        : {cfg.get('names')}")
print(f"Model / Seed    : {MODEL_TAG} / {SEED}")

run_name = f"{MODEL_TAG}_seed{SEED}"
run_dir = OUT_ROOT / "runs" / run_name
last_pt = run_dir / "weights" / "last.pt"

if last_pt.exists():
    print(f"Yarım kalan eğitim bulundu, devam ediliyor: {last_pt}")
    model = YOLO(str(last_pt))
    results = model.train(resume=True, device=device)
else:
    print(f"Yeni eğitim başlıyor: {run_name}")
    model = YOLO(WEIGHTS)
    results = model.train(
        data=str(FIXED_YAML),
        epochs=100,
        patience=20,
        imgsz=640,
        batch=16,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        dropout=0.1,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        seed=SEED,
        device=device,
        project=str(OUT_ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

save_dir = Path(results.save_dir)
best_pt = save_dir / "weights" / "best.pt"
results_csv = save_dir / "results.csv"

seed_out_dir = OUT_ROOT / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

if best_pt.exists():
    shutil.copy2(best_pt, seed_out_dir / "best.pt")
if results_csv.exists():
    shutil.copy2(results_csv, seed_out_dir / "results.csv")

map50, map50_95 = None, None
if results_csv.exists():
    df = pd.read_csv(results_csv)
    c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
    c5095 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
    if c50 and len(df) > 0:
        map50 = float(df[c50].max())
    if c5095 and len(df) > 0:
        map50_95 = float(df[c5095].max())

ozet_df = pd.DataFrame([{
    "model": MODEL_TAG,
    "seed": SEED,
    "best_mAP50": map50,
    "best_mAP50_95": map50_95,
    "best_pt": str(seed_out_dir / "best.pt"),
}])
ozet_csv = OUT_ROOT / f"{MODEL_TAG}_seed{SEED}_ozet.csv"
ozet_df.to_csv(ozet_csv, index=False)
print(ozet_df.to_string(index=False))
print("Kaydedildi:", ozet_csv)


# --- Hucre 13 ---
!pip install -q ultralytics

import os
from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

# 1. Drive'ı bağla ve T4 GPU'yu doğrula
drive.mount("/content/drive", force_remount=True)
assert torch.cuda.is_available(), "GPU aktif değil!"
print("Aktif GPU:", torch.cuda.get_device_name(0))

my_drive = Path("/content/drive/MyDrive")

# 2. YOLOv8s başlangıç ağırlığını (seed=42 veya mevcut en iyi YOLOv8s best.pt) otomatik bul
v8_candidates = [
    p for p in my_drive.rglob("best.pt")
    if "yolov8s" in str(p).lower() and "finetune" not in str(p).lower() and "ft_" not in str(p).lower()
]
# Önceliği seed42'ye ver
seed42_list = [p for p in v8_candidates if "seed42" in str(p).lower()]
assert len(v8_candidates) > 0, "Drive içinde YOLOv8s best.pt bulunamadı!"
INIT_BEST_PT = seed42_list[0] if seed42_list else sorted(v8_candidates)[0]

# 3. Sabit bölünme YAML dosyasını (fixed_data.yaml) otomatik bul
fixed_candidates = sorted(my_drive.rglob("fixed_data.yaml"))
assert len(fixed_candidates) > 0, "Drive içinde fixed_data.yaml bulunamadı!"
FIXED_YAML = fixed_candidates[0]

print("Başlangıç Ağırlığı :", INIT_BEST_PT)
print("Kullanılan YAML    :", FIXED_YAML)

OUT_DIR = my_drive / "Yeni_Proje_UAV_YOLO_3Seed" / "yolov8s_finetuned"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 4. Kontrollü Fine-Tuning (Sabit split ve standartlara uygun düşük lr0 ile)
model = YOLO(str(INIT_BEST_PT))

results = model.train(
    data=str(FIXED_YAML),
    epochs=35,
    patience=12,
    imgsz=640,
    batch=16,
    optimizer="AdamW",
    lr0=0.00025,
    lrf=0.01,
    cos_lr=True,
    weight_decay=0.0005,
    dropout=0.1,
    close_mosaic=10,
    hsv_h=0.015,
    hsv_s=0.65,
    hsv_v=0.45,
    seed=42,
    device=0,
    workers=2,
    project=str(OUT_DIR / "runs"),
    name="yolov8s_ft_seed42",
    exist_ok=True,
    verbose=True,
)

# 5. Fine-tuned ağırlık ve metrikleri Drive'a yedekle
ft_best = Path(results.save_dir) / "weights" / "best.pt"
ft_csv  = Path(results.save_dir) / "results.csv"

if ft_best.exists():
    shutil.copy2(ft_best, OUT_DIR / "best_finetuned.pt")
    print("KAYDEDİLDİ ->", OUT_DIR / "best_finetuned.pt")
if ft_csv.exists():
    shutil.copy2(ft_csv, OUT_DIR / "results_finetuned.csv")
    print("KAYDEDİLDİ ->", OUT_DIR / "results_finetuned.csv")

# 6. Doğrulama kümesi (valid - 956 görsel) üzerinde final değerlendirme
val_metrics = YOLO(str(OUT_DIR / "best_finetuned.pt")).val(
    data=str(FIXED_YAML),
    split="val",
    imgsz=640,
    batch=16,
    device=0,
    plots=True,
    exist_ok=True,
)
print(f"FT Valid Box(P)  : {float(val_metrics.box.mp):.4f}")
print(f"FT Valid Recall  : {float(val_metrics.box.mr):.4f}")
print(f"FT Valid mAP50   : {float(val_metrics.box.map50):.4f}")
print(f"FT Valid mAP50-95: {float(val_metrics.box.map):.4f}")


# --- Hucre 14 ---
!pip install -q ultralytics scikit-learn matplotlib pandas pyyaml pillow

from pathlib import Path
import shutil
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import auc, roc_curve
from ultralytics import YOLO
from google.colab import drive

drive.mount("/content/drive", force_remount=True)
assert torch.cuda.is_available(), "GPU aktif değil!"

my_drive = Path("/content/drive/MyDrive")

# 1) Fine-tuned YOLOv8s ağırlığını (yoksa YOLOv8s best.pt) ve fixed_data.yaml'ı bul
ft_candidates = sorted(
    [p for p in my_drive.rglob("*.pt") if "finetuned" in p.name.lower() or "ft_" in str(p).lower()],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
v8_candidates = sorted(
    [p for p in my_drive.rglob("best.pt") if "yolov8s" in str(p).lower()],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
assert len(ft_candidates) > 0 or len(v8_candidates) > 0, "YOLOv8s ağırlığı bulunamadı!"
WEIGHTS_PATH = ft_candidates[0] if ft_candidates else v8_candidates[0]

yaml_candidates = sorted(my_drive.rglob("fixed_data.yaml"))
assert len(yaml_candidates) > 0, "fixed_data.yaml bulunamadı!"
SRC_YAML = yaml_candidates[0]

cfg = yaml.safe_load(SRC_YAML.read_text(encoding="utf-8"))
split_root = SRC_YAML.parent

# Yolları mevcut Drive yapısına göre yerel YAML'a yaz
val_imgs = split_root / "valid" / "images"
test_imgs = split_root / "test_split" / "images"
train_imgs = None
if "train" in cfg and Path(str(cfg["train"])).exists():
    train_imgs = Path(str(cfg["train"]))
else:
    for p in split_root.parent.rglob("images"):
        if p.parent.name.lower() == "train":
            train_imgs = p
            break

assert test_imgs.exists(), f"Test görsel klasörü bulunamadı: {test_imgs}"

local_yaml = Path("/content/eval_fixed_data.yaml")
local_yaml.write_text(
    yaml.safe_dump(
        {
            "path": str(split_root),
            "train": str(train_imgs) if train_imgs else str(val_imgs),
            "val": str(val_imgs),
            "test": str(test_imgs),
            "nc": 3,
            "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
        },
        sort_keys=False,
        allow_unicode=True,
    ),
    encoding="utf-8",
)

OUT_ROOT = Path("/content/test_degerlendirme")
DRIVE_OUT = my_drive / "Yeni_Proje_UAV_YOLO_3Seed" / "test_rapor_ciktilari"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
DRIVE_OUT.mkdir(parents=True, exist_ok=True)

print("Kullanılan Ağırlık:", WEIGHTS_PATH)
print("Test Görsel Klasörü:", test_imgs)

model = YOLO(str(WEIGHTS_PATH))

# 2) Sabit test_split (238 görsel) üzerinde değerlendirme ve grafik üretimi
val_res = model.val(
    data=str(local_yaml),
    split="test",
    imgsz=640,
    batch=16,
    device=0,
    plots=True,
    project=str(OUT_ROOT),
    name="test_metrikler",
    exist_ok=True,
    verbose=True,
)

class_names = {0: "Tehdit", 1: "Notr", 2: "Dost"}
nc = 3
rows = []
for i in range(nc):
    p_i = float(val_res.box.p[i]) if len(val_res.box.p) > i else np.nan
    r_i = float(val_res.box.r[i]) if len(val_res.box.r) > i else np.nan
    ap50_i = float(val_res.box.ap50[i]) if len(val_res.box.ap50) > i else np.nan
    ap_i = float(val_res.box.ap[i]) if len(val_res.box.ap) > i else np.nan
    f1_i = (2 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0 else 0.0
    rows.append({
        "Sinif": f"{i}: {class_names[i]}",
        "Precision": round(p_i, 4),
        "Recall": round(r_i, 4),
        "F1": round(f1_i, 4),
        "mAP50": round(ap50_i, 4),
        "mAP50-95": round(ap_i, 4),
    })

genel_p = float(val_res.box.mp)
genel_r = float(val_res.box.mr)
genel_f1 = (2 * genel_p * genel_r / (genel_p + genel_r)) if (genel_p + genel_r) > 0 else 0.0
rows.append({
    "Sinif": "all (Genel)",
    "Precision": round(genel_p, 4),
    "Recall": round(genel_r, 4),
    "F1": round(genel_f1, 4),
    "mAP50": round(float(val_res.box.map50), 4),
    "mAP50-95": round(float(val_res.box.map), 4),
})

df_metrics = pd.DataFrame(rows)
print("\n=== TEST (238 GÖRSEL) SINIFLANDIRMA VE TESPİT ÖLÇÜTLERİ ===")
print(df_metrics.to_string(index=False))
df_metrics.to_csv(DRIVE_OUT / "test_sinif_olcutleri.csv", index=False)

# 3) Tahmin kutularıyla görselleri kaydet ve ROC / AUC analizi için eşleşmeleri topla
pred_dir = OUT_ROOT / "test_tahmin_gorselleri"
preds = model.predict(
    source=str(test_imgs),
    imgsz=640,
    conf=0.25,
    iou=0.5,
    device=0,
    save=True,
    project=str(OUT_ROOT),
    name="test_tahmin_gorselleri",
    exist_ok=True,
    verbose=False,
)

def box_iou_xyxy(b1, b2):
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

lbl_dir = test_imgs.parent / "labels"
y_true_cls = []
y_scores_per_cls = {0: [], 1: [], 2: []}

for r in preds:
    img_p = Path(r.path)
    h, w = r.orig_shape
    lbl_p = lbl_dir / f"{img_p.stem}.txt"

    gt_boxes = []
    if lbl_p.exists():
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 5:
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                gt_boxes.append((
                    cid,
                    [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h],
                ))

    pred_boxes = []
    if r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for box, cf, pc in zip(xyxy, confs, clss):
            pred_boxes.append((pc, float(cf), box.tolist()))

    # Her GT kutuyu en yüksek IoU'lu tahminle eşleştir
    matched_gt = set()
    for pc, cf, pbox in sorted(pred_boxes, key=lambda x: x[1], reverse=True):
        best_iou = 0.0
        best_idx = -1
        for idx, (gcid, gbox) in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iv = box_iou_xyxy(pbox, gbox)
            if iv > best_iou:
                best_iou = iv
                best_idx = idx
        if best_iou >= 0.50 and best_idx >= 0:
            matched_gt.add(best_idx)
            gcid = gt_boxes[best_idx][0]
            y_true_cls.append(gcid)
            for c_id in range(nc):
                y_scores_per_cls[c_id].append(cf if pc == c_id else 0.0)
        else:
            # Eşleşmeyen FP aday
            y_true_cls.append(-1)
            for c_id in range(nc):
                y_scores_per_cls[c_id].append(cf if pc == c_id else 0.0)

    # Yakalanamayan FN GT kutular
    for idx, (gcid, _) in enumerate(gt_boxes):
        if idx not in matched_gt:
            y_true_cls.append(gcid)
            for c_id in range(nc):
                y_scores_per_cls[c_id].append(0.0)

y_true_arr = np.array(y_true_cls)
plt.figure(figsize=(7, 6))
aucs = []
for c_id in range(nc):
    y_bin = (y_true_arr == c_id).astype(int)
    scores = np.array(y_scores_per_cls[c_id])
    if y_bin.sum() > 0 and len(np.unique(scores)) > 1:
        fpr, tpr, _ = roc_curve(y_bin, scores)
        c_auc = auc(fpr, tpr)
        aucs.append(c_auc)
        plt.plot(fpr, tpr, lw=2, label=f"{c_id}: {class_names[c_id]} (AUC = {c_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele (AUC = 0.500)")
macro_auc = float(np.mean(aucs)) if aucs else np.nan
plt.title(f"Test (238 Görsel) One-vs-Rest ROC Eğrileri | Macro-AUC = {macro_auc:.3f}")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
roc_path = OUT_ROOT / "roc_curves_multiclass.png"
plt.tight_layout()
plt.savefig(roc_path, dpi=200)
plt.show()

# 4) Üretilen tüm grafik ve tahmin görsellerini Drive'a yedekle
shutil.copytree(OUT_ROOT / "test_metrikler", DRIVE_OUT / "test_metrikler", dirs_exist_ok=True)
shutil.copytree(pred_dir, DRIVE_OUT / "test_tahmin_gorselleri", dirs_exist_ok=True)
shutil.copy2(roc_path, DRIVE_OUT / "roc_curves_multiclass.png")

# 5) Karmaşıklık matrisi ve örnek tahmin görsellerini Colab'da doğrudan göster
for g_name in ["confusion_matrix_normalized.png", "confusion_matrix.png", "PR_curve.png", "F1_curve.png"]:
    gp = OUT_ROOT / "test_metrikler" / g_name
    if gp.exists():
        img = Image.open(gp)
        plt.figure(figsize=(7, 5))
        plt.imshow(img)
        plt.axis("off")
        plt.title(g_name)
        plt.show()

sample_preds = sorted(pred_dir.glob("*"))[:6]
if sample_preds:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, sp in zip(axes.flat, sample_preds):
        ax.imshow(Image.open(sp))
        ax.set_title(sp.name, fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(sample_preds):]:
        ax.axis("off")
    plt.suptitle("Test Kümesi (238 Görsel) — Örnek Tahmin Çıktıları", fontsize=12)
    plt.tight_layout()
    sample_grid_path = OUT_ROOT / "ornek_tahmin_grid.png"
    plt.savefig(sample_grid_path, dpi=180)
    shutil.copy2(sample_grid_path, DRIVE_OUT / "ornek_tahmin_grid.png")
    plt.show()

print("\nTüm test çıktıları Drive'a kaydedildi:", DRIVE_OUT)


# --- Hucre 15 ---
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

WEIGHTS_PATH = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov8s_finetuned/best_finetuned.pt")
TEST_IMGS    = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/test_split/images")
DRIVE_OUT    = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/test_rapor_ciktilari")
DRIVE_OUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(WEIGHTS_PATH))
preds = model.predict(
    source=str(TEST_IMGS),
    imgsz=640,
    conf=0.40,   # Daha temiz kutular için güven eşiği 0.40
    iou=0.50,
    device=0,
    save=True,
    project="/content/test_degerlendirme",
    name="temiz_tahminler_conf040",
    exist_ok=True,
    verbose=False,
)

# Her sınıf (0: Tehdit, 1: Notr, 2: Dost) için en yüksek güven skorlu 3'er görsel seç
secilenler = {0: [], 1: [], 2: []}
for r in preds:
    if r.boxes is None or len(r.boxes) == 0:
        continue
    clss = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    saved_img = Path(r.save_dir) / Path(r.path).name
    for cid in [0, 1, 2]:
        mask = (clss == cid)
        if mask.any():
            max_cf = float(confs[mask].max())
            secilenler[cid].append((max_cf, saved_img, int(mask.sum())))

sinif_adlari = {0: "Tehdit", 1: "Notr", 2: "Dost"}
fig, axes = plt.subplots(3, 3, figsize=(16, 14))

for row_idx, cid in enumerate([0, 1, 2]):
    # Aynı görsel tekrar etmesin diye tekilleştir ve en yüksek skorlu 3 görseli al
    gorulen = set()
    en_iyiler = []
    for cf, img_p, adet in sorted(secilenler[cid], key=lambda x: x[0], reverse=True):
        if img_p not in gorulen and img_p.exists():
            gorulen.add(img_p)
            en_iyiler.append((cf, img_p, adet))
        if len(en_iyiler) == 3:
            break

    for col_idx in range(3):
        ax = axes[row_idx, col_idx]
        if col_idx < len(en_iyiler):
            cf, img_p, adet = en_iyiler[col_idx]
            ax.imshow(Image.open(img_p))
            ax.set_title(f"{sinif_adlari[cid]} | Adet: {adet} | Max Güven: {cf:.2f}", fontsize=10, fontweight="bold")
        ax.axis("off")

plt.suptitle("Test Kümesi (238 Görsel) — Tehdit, Notr ve Dost Örnek Tahminleri (conf=0.40)", fontsize=13, fontweight="bold")
plt.tight_layout()

out_png = DRIVE_OUT / "tehdit_notr_dost_ornek_tahminler.png"
plt.savefig(out_png, dpi=200)
plt.show()
print("Kaydedildi ->", out_png)


# --- Hucre 17 ---
from pathlib import Path
import math
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from ultralytics import YOLO

WEIGHTS_PATH = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov8s_finetuned/best_finetuned.pt")
TEST_IMGS    = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/test_split/images")
DRIVE_OUT    = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/durumsal_farkindalik_ciktilari")
HUD_DIR      = DRIVE_OUT / "hud_gorselleri"
HUD_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(WEIGHTS_PATH))

# Güven eşiği 0.45 ile gürültüsüz tespit al
preds = model.predict(
    source=str(TEST_IMGS),
    imgsz=640,
    conf=0.45,
    iou=0.50,
    device=0,
    verbose=False,
)

rapor_satirlari = []
kritik_ornekler = []

for r in preds:
    img_path = Path(r.path)
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    diag = math.hypot(w, h)

    tehditler, notrler, dostlar = [], [], []

    if r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)

        for box, cf, cid in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            item = {"box": (x1, y1, x2, y2), "conf": float(cf), "center": (cx, cy)}

            if cid == 0:
                tehditler.append(item)
                color, label = (0, 0, 255), f"TEHDIT {cf:.2f}"
            elif cid == 1:
                notrler.append(item)
                color, label = (0, 215, 255), f"NOTR {cf:.2f}"
            else:
                dostlar.append(item)
                color, label = (0, 200, 0), f"DOST {cf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Uzamsal yakınlık kontrolü (Tehdit ile Dost arasındaki en kısa normalize mesafe)
    min_mesafe_orani = None
    yakin_temas = False
    if tehditler and dostlar:
        mesafeler = [
            math.hypot(t["center"][0] - d["center"][0], t["center"][1] - d["center"][1]) / diag
            for t in tehditler for d in dostlar
        ]
        min_mesafe_orani = round(min(mesafeler), 3)
        if min_mesafe_orani < 0.30:
            yakin_temas = True

    # Durumsal Farkındalık Kural Motoru
    if len(tehditler) > 0 and yakin_temas:
        risk_seviyesi = "KRITIK - YAKIN TEMAS"
        eylem = "Acil Alarm: Dost unsur yakininda tehdit tespit edildi!"
        hud_renk = (0, 0, 220)
    elif len(tehditler) > 0:
        risk_seviyesi = "YUKSEK - TEHDIT MEVCUT"
        eylem = f"{len(tehditler)} adet tehdit unsuru izleniyor."
        hud_renk = (0, 69, 255)
    elif len(notrler) > 0:
        risk_seviyesi = "ORTA - GOZLEM"
        eylem = f"{len(notrler)} adet notr unsur tespit edildi, takip et."
        hud_renk = (0, 180, 220)
    else:
        risk_seviyesi = "DUSUK - GUVENLI"
        eylem = "Tehdit yok. Normal devriye devam ediyor."
        hud_renk = (0, 160, 0)

    # Görselin üstüne Durumsal Farkındalık Bilgi Paneli (HUD) ekle
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (20, 20, 20), -1)
    img = cv2.addWeighted(overlay, 0.72, img, 0.28, 0)

    ust_satir = f"DURUM: {risk_seviyesi} | Tehdit:{len(tehditler)} Notr:{len(notrler)} Dost:{len(dostlar)}"
    cv2.putText(img, ust_satir, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_renk, 2)
    cv2.putText(img, f"KARAR: {eylem}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

    out_img_path = HUD_DIR / img_path.name
    cv2.imwrite(str(out_img_path), img)

    if len(tehditler) > 0 and len(kritik_ornekler) < 4:
        kritik_ornekler.append(out_img_path)

    rapor_satirlari.append({
        "gorsel": img_path.name,
        "tehdit_sayisi": len(tehditler),
        "notr_sayisi": len(notrler),
        "dost_sayisi": len(dostlar),
        "min_tehdit_dost_mesafe": min_mesafe_orani,
        "risk_seviyesi": risk_seviyesi,
        "karar_onerisi": eylem,
    })

df_sa = pd.DataFrame(rapor_satirlari)
csv_out = DRIVE_OUT / "durumsal_farkindalik_raporu.csv"
df_sa.to_csv(csv_out, index=False, encoding="utf-8-sig")

print("=== DURUMSAL FARKINDALIK ÖZET DAĞILIMI (238 TEST GÖRSELİ) ===")
print(df_sa["risk_seviyesi"].value_counts())
print("\nCSV Rapor Kaydedildi ->", csv_out)

# İlk 4 kritik/yüksek riskli HUD görselini Colab'da göster
if kritik_ornekler:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, kp in zip(axes.flat, kritik_ornekler):
        ax.imshow(Image.open(kp))
        ax.set_title(kp.name, fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(kritik_ornekler):]:
        ax.axis("off")
    plt.suptitle("Durumsal Farkındalık Katmanı — Örnek HUD Çıktıları", fontsize=12, fontweight="bold")
    plt.tight_layout()
    hud_grid = DRIVE_OUT / "durumsal_farkindalik_hud_ornekler.png"
    plt.savefig(hud_grid, dpi=180)
    plt.show()


# --- Hucre 22 ---
import math
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import yaml

MY_DRIVE = Path("/content/drive/MyDrive")
assert MY_DRIVE.exists(), "Google Drive bağlı değil! Önce drive.mount('/content/drive') çalıştır."

# 1) fixed_data.yaml dosyasını Drive'da otomatik bul
yaml_list = sorted(MY_DRIVE.rglob("fixed_data.yaml"))
assert len(yaml_list) > 0, "Drive içinde fixed_data.yaml bulunamadı!"
FIXED_YAML = yaml_list[0]
SPLIT_ROOT = FIXED_YAML.parent
cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))

# 2) Fine-tuned ve taban YOLOv8s ağırlıklarını otomatik bul
pt_all = sorted(MY_DRIVE.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
ft_cands = [p for p in pt_all if "finetuned" in p.name.lower() or "ft" in str(p).lower()]
base_cands = [p for p in pt_all if "yolov8s" in str(p).lower() and p not in ft_cands]

assert len(ft_cands) > 0 or len(base_cands) > 0, "Drive içinde .pt ağırlık dosyası bulunamadı!"
FT_WEIGHTS = ft_cands[0] if ft_cands else base_cands[0]
BASE_WEIGHTS = base_cands[0] if base_cands else None

OUT_REV = SPLIT_ROOT.parent / "revizyon_kanit_ciktilari"
OUT_REV.mkdir(parents=True, exist_ok=True)

print("Bulunan FIXED_YAML :", FIXED_YAML)
print("Bulunan FT_WEIGHTS :", FT_WEIGHTS)
print("Bulunan BASE_WEIGHTS:", BASE_WEIGHTS)

# 3) Split klasörlerini çöz (mutlak veya göreli yol fark etmez)
def resolve_dir(val, fallback_sub):
    if val:
        p = Path(val)
        if not p.is_absolute():
            p = (SPLIT_ROOT / p).resolve()
        if p.exists():
            return p
    return SPLIT_ROOT / fallback_sub / "images"

val_img_dir = resolve_dir(cfg.get("val"), "valid")
test_img_dir = resolve_dir(cfg.get("test"), "test_split")
train_img_dir = resolve_dir(cfg.get("train"), "train")

# 4) Sınıf dağılımı ve aynı karede Tehdit (0) + Dost (2) birlikte geçiş sayısı
for sname, idir in [("train", train_img_dir), ("valid", val_img_dir), ("test_split", test_img_dir)]:
    if not idir or not idir.exists():
        print(f"[{sname}] klasörü bulunamadı: {idir}")
        continue
    ldir = idir.parent / "labels"
    imgs = sorted([p for p in idir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
    cnt = Counter()
    co_td = 0
    for im in imgs:
        lp = ldir / f"{im.stem}.txt"
        if not lp.exists():
            continue
        cset = set()
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                c = int(float(ps[0]))
                cnt[c] += 1
                cset.add(c)
        if 0 in cset and 2 in cset:
            co_td += 1
    tot = sum(cnt.values())
    print(f"\n[{sname}] Görsel: {len(imgs)} | Nesne: {tot} | Tehdit+Dost aynı karede: {co_td}")
    for c in [0, 1, 2]:
        pct = (100 * cnt[c] / tot) if tot else 0.0
        print(f"  Sınıf {c}: {cnt[c]} (%{pct:.2f})")

# 5) Valid üzerinde max-F1 conf eşiği seçimi ve test_split tek nokta değerlendirmesi
eval_yaml = Path("/content/rev_eval_auto.yaml")
eval_yaml.write_text(
    yaml.safe_dump(
        {
            "path": str(SPLIT_ROOT),
            "train": str(val_img_dir),
            "val": str(val_img_dir),
            "test": str(test_img_dir),
            "nc": 3,
            "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
        },
        sort_keys=False,
    ),
    encoding="utf-8",
)

ft_model = YOLO(str(FT_WEIGHTS))
val_res = ft_model.val(
    data=str(eval_yaml),
    split="val",
    imgsz=640,
    batch=16,
    device=0,
    plots=True,
    project=str(OUT_REV),
    name="valid_curves",
    exist_ok=True,
    verbose=False,
)

mean_f1 = val_res.box.f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1))
OPT_CONF = round(float(best_idx / 1000.0), 3)
print(f"\nOptimal tek çalışma eşiği (valid max mean-F1): conf = {OPT_CONF} (F1 = {mean_f1[best_idx]:.4f})")

def box_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    u = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1]) + max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1]) - inter
    return inter / u if u > 0 else 0.0

lbl_test_dir = test_img_dir.parent / "labels"
preds_test = ft_model.predict(source=str(test_img_dir), imgsz=640, conf=OPT_CONF, iou=0.50, device=0, verbose=False)

cm = np.zeros((4, 4), dtype=int)
fn_areas = []
img_stats = []

for r in preds_test:
    ip = Path(r.path)
    h, w = r.orig_shape
    lp = lbl_test_dir / f"{ip.stem}.txt"
    gts = []
    if lp.exists():
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                c = int(float(ps[0]))
                xc, yc, bw, bh = map(float, ps[1:5])
                gts.append((c, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], bw * bh))

    pr_list = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box, cf, pc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            pr_list.append((pc, float(cf), box.tolist()))

    matched_gt = set()
    tp_c, fp_c, fn_c = Counter(), Counter(), Counter()
    for pc, cf, pbox in sorted(pr_list, key=lambda x: x[1], reverse=True):
        best_i, best_j = 0.0, -1
        for j, (gc, gbox, _) in enumerate(gts):
            if j in matched_gt:
                continue
            iv = box_iou(pbox, gbox)
            if iv > best_i:
                best_i, best_j = iv, j
        if best_i >= 0.50 and best_j >= 0:
            matched_gt.add(best_j)
            gc = gts[best_j][0]
            cm[pc, gc] += 1
            if pc == gc:
                tp_c[gc] += 1
            else:
                fp_c[pc] += 1
                fn_c[gc] += 1
        else:
            cm[pc, 3] += 1
            fp_c[pc] += 1

    for j, (gc, _, area_rel) in enumerate(gts):
        if j not in matched_gt:
            cm[3, gc] += 1
            fn_c[gc] += 1
            fn_areas.append(area_rel * 100.0)

    img_stats.append((tp_c, fp_c, fn_c))

print(f"\n=== TEST_SPLIT KARMAŞIKLIK MATRİSİ (conf = {OPT_CONF}) ===")
print(pd.DataFrame(cm, index=["Pred_Tehdit", "Pred_Notr", "Pred_Dost", "Pred_BG(FN)"],
                   columns=["True_Tehdit", "True_Notr", "True_Dost", "True_BG(FP)"]))

rng = np.random.default_rng(42)
n_i = len(img_stats)
b_p, b_r, b_f = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
for _ in range(1000):
    idxs = rng.integers(0, n_i, size=n_i)
    ts, fs, ns = Counter(), Counter(), Counter()
    for idx in idxs:
        t, f, n = img_stats[idx]
        ts.update(t); fs.update(f); ns.update(n)
    for c in [0, 1, 2]:
        p = ts[c] / (ts[c] + fs[c]) if (ts[c] + fs[c]) > 0 else 0.0
        rec = ts[c] / (ts[c] + ns[c]) if (ts[c] + ns[c]) > 0 else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        b_p[c].append(p); b_r[c].append(rec); b_f[c].append(f1)

print(f"\n=== SINIF ÖLÇÜTLERİ VE %95 BOOTSTRAP GA (conf = {OPT_CONF}) ===")
for c, cname in [(0, "Tehdit"), (1, "Notr"), (2, "Dost")]:
    tp = cm[c, c]
    fp = cm[c, :].sum() - tp
    fn = cm[:, c].sum() - tp
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
    p_ci = np.percentile(b_p[c], [2.5, 97.5])
    r_ci = np.percentile(b_r[c], [2.5, 97.5])
    f_ci = np.percentile(b_f[c], [2.5, 97.5])
    print(f"  {c}-{cname:6s} | P={p:.4f} [{p_ci[0]:.3f}-{p_ci[1]:.3f}] | R={rec:.4f} [{r_ci[0]:.3f}-{r_ci[1]:.3f}] | F1={f1:.4f} [{f_ci[0]:.3f}-{f_ci[1]:.3f}]")

if fn_areas:
    arr = np.array(fn_areas)
    print(f"\nFN Alan Analizi (n={len(arr)}): Medyan=%{np.median(arr):.2f}, < %1 görüntü alanı oranı=%{100 * (arr < 1.0).mean():.1f}")


# --- Hucre 23 ---
import math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from ultralytics import YOLO
import yaml

MY_DRIVE = Path("/content/drive/MyDrive")
assert MY_DRIVE.exists(), "Google Drive bağlı değil! Önce drive.mount('/content/drive') çalıştır."

# 1) Drive'daki tüm .yaml dosyalarını listele ve en uygununu seç
all_yamls = sorted(list(MY_DRIVE.rglob("*.yaml")) + list(MY_DRIVE.rglob("*.yml")))
print("Bulunan tüm YAML dosyaları:")
for y in all_yamls:
    print(" -", y)

assert len(all_yamls) > 0, "Drive içinde hiç .yaml/.yml dosyası bulunamadı!"

# Öncelik sırası: fixed_data -> uav/sabit/proje -> ilk yaml
def yaml_score(p: Path) -> int:
    s = str(p).lower()
    sc = 0
    if "fixed" in s: sc += 100
    if "sabit" in s: sc += 50
    if "uav" in s or "military" in s or "3seed" in s: sc += 30
    if "3seed_calismasi" in s or "yedek" in s: sc -= 20
    return sc

DATA_YAML = max(all_yamls, key=yaml_score)
cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("\nSeçilen DATA_YAML:", DATA_YAML)
print("YAML içeriği:", cfg)

# 2) En güncel ağırlık (.pt) dosyasını seç (öncelik: finetuned / yolov8s / best.pt)
all_pts = [p for p in MY_DRIVE.rglob("*.pt") if p.is_file() and p.stat().st_size > 1_000_000]
assert len(all_pts) > 0, "Drive içinde geçerli bir .pt ağırlık dosyası bulunamadı!"

def pt_score(p: Path):
    s = str(p).lower()
    is_ft = 1 if ("finetuned" in s or "_ft" in s) else 0
    is_v8 = 1 if "yolov8s" in s else 0
    is_best = 1 if p.name == "best.pt" else 0
    return (is_ft, is_v8, is_best, p.stat().st_mtime)

WEIGHTS_PATH = max(all_pts, key=pt_score)
print("Seçilen Ağırlık:", WEIGHTS_PATH)

# 3) Görsel klasörlerini bul
def find_split_dir(key_name: str, fallback_names: list[str]):
    val = cfg.get(key_name)
    if val:
        p = Path(val)
        if not p.is_absolute():
            p = (DATA_YAML.parent / p).resolve()
        if p.exists():
            return p
    for fn in fallback_names:
        cands = [d for d in MY_DRIVE.rglob(fn) if d.is_dir() and ("images" in [x.name for x in d.iterdir()] or any(x.suffix.lower() in {".jpg", ".png", ".jpeg"} for x in d.iterdir()))]
        for c in cands:
            if (c / "images").exists():
                return c / "images"
            return c
    return None

val_imgs = find_split_dir("val", ["valid", "Val", "val"])
test_imgs = find_split_dir("test", ["test_split", "test", "Test"])
train_imgs = find_split_dir("train", ["train", "Train"])
print("train_imgs:", train_imgs)
print("val_imgs  :", val_imgs)
print("test_imgs :", test_imgs)

# 4) Sınıf dağılımları ve Tehdit(0)+Dost(2) birlikte geçen kare sayısı
for sname, idir in [("train", train_imgs), ("valid", val_imgs), ("test", test_imgs)]:
    if not idir or not idir.exists():
        continue
    ldir = idir.parent / "labels"
    if not ldir.exists() and idir.parent.parent.exists():
        ldir = idir.parent.parent / "labels"
    imgs = sorted([p for p in idir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
    cnt = Counter()
    co_td = 0
    for im in imgs:
        lp = ldir / f"{im.stem}.txt"
        if not lp.exists():
            continue
        cset = set()
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                c = int(float(ps[0]))
                cnt[c] += 1
                cset.add(c)
        if 0 in cset and 2 in cset:
            co_td += 1
    tot = sum(cnt.values())
    print(f"\n[{sname}] Görsel: {len(imgs)} | Nesne: {tot} | Aynı karede Tehdit(0)+Dost(2): {co_td}")
    for c in [0, 1, 2]:
        pct = (100 * cnt[c] / tot) if tot else 0.0
        print(f"  Sınıf {c}: {cnt[c]} (%{pct:.2f})")

# 5) Valid üzerinde max-F1 conf seçimi ve test üzerinde tek eşik değerlendirmesi
OUT_REV = MY_DRIVE / "Yeni_Proje_UAV_YOLO_3Seed" / "revizyon_kanit_ciktilari"
OUT_REV.mkdir(parents=True, exist_ok=True)

eval_yaml = Path("/content/eval_auto.yaml")
eval_yaml.write_text(
    yaml.safe_dump(
        {
            "path": str(DATA_YAML.parent),
            "train": str(val_imgs or test_imgs),
            "val": str(val_imgs or test_imgs),
            "test": str(test_imgs or val_imgs),
            "nc": 3,
            "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
        },
        sort_keys=False,
    ),
    encoding="utf-8",
)

model = YOLO(str(WEIGHTS_PATH))
val_res = model.val(data=str(eval_yaml), split="val", imgsz=640, batch=16, device=0, plots=True,
                    project=str(OUT_REV), name="valid_curves", exist_ok=True, verbose=False)

mean_f1 = val_res.box.f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1))
OPT_CONF = round(float(best_idx / 1000.0), 3)
print(f"\nSeçilen tek çalışma eşiği (valid max mean-F1): conf = {OPT_CONF} (F1 = {mean_f1[best_idx]:.4f})")

def box_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    u = max(0.0, b1[2]-b1[0])*max(0.0, b1[3]-b1[1]) + max(0.0, b2[2]-b2[0])*max(0.0, b2[3]-b2[1]) - inter
    return inter / u if u > 0 else 0.0

target_eval_imgs = test_imgs or val_imgs
lbl_eval_dir = target_eval_imgs.parent / "labels"
preds = model.predict(source=str(target_eval_imgs), imgsz=640, conf=OPT_CONF, iou=0.50, device=0, verbose=False)

cm = np.zeros((4, 4), dtype=int)
fn_areas = []
img_stats = []

for r in preds:
    ip = Path(r.path)
    h, w = r.orig_shape
    lp = lbl_eval_dir / f"{ip.stem}.txt"
    gts = []
    if lp.exists():
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                c = int(float(ps[0]))
                xc, yc, bw, bh = map(float, ps[1:5])
                gts.append((c, [(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h], bw * bh))

    pr_list = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box, cf, pc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            pr_list.append((pc, float(cf), box.tolist()))

    matched_gt = set()
    tp_c, fp_c, fn_c = Counter(), Counter(), Counter()
    for pc, cf, pbox in sorted(pr_list, key=lambda x: x[1], reverse=True):
        best_i, best_j = 0.0, -1
        for j, (gc, gbox, _) in enumerate(gts):
            if j in matched_gt:
                continue
            iv = box_iou(pbox, gbox)
            if iv > best_i:
                best_i, best_j = iv, j
        if best_i >= 0.50 and best_j >= 0:
            matched_gt.add(best_j)
            gc = gts[best_j][0]
            cm[pc, gc] += 1
            if pc == gc: tp_c[gc] += 1
            else: fp_c[pc] += 1; fn_c[gc] += 1
        else:
            cm[pc, 3] += 1
            fp_c[pc] += 1

    for j, (gc, _, area_rel) in enumerate(gts):
        if j not in matched_gt:
            cm[3, gc] += 1
            fn_c[gc] += 1
            fn_areas.append(area_rel * 100.0)

    img_stats.append((tp_c, fp_c, fn_c))

print(f"\n=== KARMAŞIKLIK MATRİSİ (conf = {OPT_CONF}) ===")
print(pd.DataFrame(cm, index=["Pred_Tehdit", "Pred_Notr", "Pred_Dost", "Pred_BG(FN)"],
                   columns=["True_Tehdit", "True_Notr", "True_Dost", "True_BG(FP)"]))

rng = np.random.default_rng(42)
n_i = len(img_stats)
b_p, b_r, b_f = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
for _ in range(1000):
    idxs = rng.integers(0, n_i, size=n_i)
    ts, fs, ns = Counter(), Counter(), Counter()
    for idx in idxs:
        t, f, n = img_stats[idx]
        ts.update(t); fs.update(f); ns.update(n)
    for c in [0, 1, 2]:
        p = ts[c] / (ts[c] + fs[c]) if (ts[c] + fs[c]) > 0 else 0.0
        rec = ts[c] / (ts[c] + ns[c]) if (ts[c] + ns[c]) > 0 else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        b_p[c].append(p); b_r[c].append(rec); b_f[c].append(f1)

print(f"\n=== SINIF ÖLÇÜTLERİ VE %95 BOOTSTRAP GA (conf = {OPT_CONF}) ===")
for c, cname in [(0, "Tehdit"), (1, "Notr"), (2, "Dost")]:
    tp = cm[c, c]
    fp = cm[c, :].sum() - tp
    fn = cm[:, c].sum() - tp
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
    p_ci = np.percentile(b_p[c], [2.5, 97.5])
    r_ci = np.percentile(b_r[c], [2.5, 97.5])
    f_ci = np.percentile(b_f[c], [2.5, 97.5])
    print(f"  {c}-{cname:6s} | P={p:.4f} [{p_ci[0]:.3f}-{p_ci[1]:.3f}] | R={rec:.4f} [{r_ci[0]:.3f}-{r_ci[1]:.3f}] | F1={f1:.4f} [{f_ci[0]:.3f}-{f_ci[1]:.3f}]")

if fn_areas:
    arr = np.array(fn_areas)
    print(f"\nFN Alan Analizi (n={len(arr)}): Medyan=%{np.median(arr):.2f}, < %1 görüntü alanı oranı=%{100 * (arr < 1.0).mean():.1f}")


# --- Hucre 24 ---
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from ultralytics import YOLO

MY_DRIVE = Path("/content/drive/MyDrive")
assert MY_DRIVE.exists(), "Google Drive bağlı değil! Önce drive.mount('/content/drive') çalıştır."

print("=== MYDRIVE KÖK KLASÖR VE DOSYALARI ===")
for p in sorted(MY_DRIVE.iterdir()):
    print(" -", p.name, "[DIR]" if p.is_dir() else f"[FILE {p.stat().st_size}B]")

# 1) Mevcut .pt ağırlıklarını bul
pt_files = [p for p in MY_DRIVE.rglob("*.pt") if p.is_file() and p.stat().st_size > 100_000]
print(f"\nBulunan .pt sayısı: {len(pt_files)}")
for p in sorted(pt_files, key=lambda x: x.stat().st_mtime, reverse=True)[:15]:
    print(" PT:", p)

# 2) Mevcut 'images' ve 'labels' klasörlerini bul
img_dirs = [d for d in MY_DRIVE.rglob("images") if d.is_dir() and any(d.iterdir())]
print(f"\nBulunan dolu 'images' klasörü sayısı: {len(img_dirs)}")
for d in img_dirs[:15]:
    print(" IMGS:", d)

assert len(pt_files) > 0, "Drive içinde .pt ağırlık dosyası bulunamadı!"
assert len(img_dirs) > 0, "Drive içinde görsel içeren 'images' klasörü bulunamadı!"

# En güncel ağırlığı ve uygun test/valid görsel klasörünü seç
WEIGHTS = sorted(pt_files, key=lambda x: x.stat().st_mtime, reverse=True)[0]
test_cands = [d for d in img_dirs if "test" in str(d).lower()]
val_cands = [d for d in img_dirs if "val" in str(d).lower()]
EVAL_IMGS = test_cands[0] if test_cands else (val_cands[0] if val_cands else img_dirs[0])

# Etiket klasörünü bul
lbl_cand = EVAL_IMGS.parent / "labels"
if not lbl_cand.exists():
    lbl_cand = EVAL_IMGS.parent.parent / "labels"

print("\nSeçilen Ağırlık :", WEIGHTS)
print("Seçilen Görseller:", EVAL_IMGS)
print("Etiket Klasörü   :", lbl_cand, "| Var mı:", lbl_cand.exists())

# 3) Sınıf dağılımı (varsa labels üzerinden)
if lbl_cand.exists():
    cnt = Counter()
    txt_files = list(lbl_cand.rglob("*.txt"))
    for tf in txt_files:
        for ln in tf.read_text(encoding="utf-8", errors="ignore").splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                cnt[int(float(ps[0]))] += 1
    print("Etiket sınıf sayıları:", dict(sorted(cnt.items())), "| Toplam nesne:", sum(cnt.values()))

# 4) Tek eşik (conf=0.25) ile tahmin ve özet
model = YOLO(str(WEIGHTS))
preds = model.predict(source=str(EVAL_IMGS), imgsz=640, conf=0.25, iou=0.50, device=0, verbose=False)
print(f"Tahmin yapılan görsel sayısı: {len(preds)}")


# --- Hucre 26 ---
import time
import math
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO
import yaml

# === YOLLAR (Gerekirse kendi Drive klasörüne göre kontrol et) ===
FIXED_YAML = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
PROJE_DIR  = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed")
FT_WEIGHTS = PROJE_DIR / "yolov8s_finetuned" / "best_finetuned.pt"
BASE_WEIGHTS = PROJE_DIR / "yolov8s_seed123" / "weights" / "best.pt"  # Farklıysa path'i güncelle
OUT_REV    = PROJE_DIR / "revizyon_kanit_ciktilari"
OUT_REV.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))
base_dir = Path(cfg["path"]) if cfg.get("path") else FIXED_YAML.parent

def resolve_dir(val):
    p = Path(val)
    return p if p.is_absolute() else (base_dir / p).resolve()

splits = {k: resolve_dir(cfg[k]) for k in ["train", "val", "test"] if k in cfg}

# 1) PERCEPTUAL HASH (dHash / pHash) İLE SIZINTI & YAKIN KOPYA KONTROLÜ
def compute_dhash(img_path: Path, hash_size=8) -> int:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return -1
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()

hashes = {}
for sname, sdir in splits.items():
    imgs = sorted([p for p in sdir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    hashes[sname] = [(p.name, compute_dhash(p)) for p in imgs]

print("=== 1. PERCEPTUAL HASH (dHash) SIZINTI TARAMASI (Hamming <= 4) ===")
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    exact, near = 0, 0
    b_vals = [h for _, h in hashes[b] if h != -1]
    for _, ha in hashes[a]:
        if ha == -1:
            continue
        dists = [hamming_dist(ha, hb) for hb in b_vals]
        if dists:
            md = min(dists)
            if md == 0:
                exact += 1
            elif md <= 4:
                near += 1
    print(f"  {a:5s} <-> {b:5s} | Birebir (d=0): {exact} | Yakın kopya (1<=d<=4): {near}")

# 2) GÖRSEL BAŞINA ÇOKLU SINIF VE AYNI KAREDE TEHDİT + DOST ANALİZİ
print("\n=== 2. ALT KÜMELERDE ÇOKLU SINIF VE TEHDİT+DOST BİRLİKTE GEÇİŞ ANALİZİ ===")
for sname, sdir in splits.items():
    lbl_dir = sdir.parent / "labels"
    imgs = sorted([p for p in sdir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    co_td, multi_cls, empty_cnt = 0, 0, 0
    cls_img_presence = Counter()
    for im in imgs:
        lp = lbl_dir / f"{im.stem}.txt"
        if not lp.exists():
            continue
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_cnt += 1
            continue
        cset = {int(float(ln.split()[0])) for ln in lines if len(ln.split()) >= 5}
        for c in cset:
            cls_img_presence[c] += 1
        if len(cset) > 1:
            multi_cls += 1
        if 0 in cset and 2 in cset:
            co_td += 1
    print(f"  [{sname:5s}] Toplam görsel: {len(imgs)} | Boş: {empty_cnt} | Çok sınıflı kare: {multi_cls} | Tehdit(0)+Dost(2) aynı karede: {co_td} | Sınıf içeren görsel: {dict(sorted(cls_img_presence.items()))}")

# 3) VALID ÜZERİNDE TEK OPTİMAL CONF EŞİĞİ SEÇİMİ (F1-CONF EĞRİSİ)
ft_model = YOLO(str(FT_WEIGHTS))
val_res = ft_model.val(data=str(FIXED_YAML), split="val", imgsz=640, batch=16, device=0, plots=True, project=str(OUT_REV), name="valid_eval", exist_ok=True, verbose=False)
# Ultralytics F1 curve: shape (nc, 1000), x-axis linspace(0, 1, 1000)
f1_curve = val_res.box.f1_curve  # (3, 1000)
mean_f1 = f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1))
OPT_CONF = round(float(best_idx / 1000.0), 3)
print(f"\n=== 3. VALID F1-CONF EĞRİSİNDEN SEÇİLEN TEK ÇALIŞMA EŞİĞİ ===")
print(f"  Optimal Tek Eşik (valid max mean-F1): conf = {OPT_CONF} (valid mean-F1 = {mean_f1[best_idx]:.4f})")

# 4) TEK EŞİKTE (OPT_CONF) TEST_SPLIT KARMAŞIKLIK MATRİSİ, P/R/F1, %95 BOOTSTRAP GA VE FN BOYUT ANALİZİ
def box_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def evaluate_single_threshold(model_obj, img_dir: Path, conf_th: float, iou_th: float = 0.50, tag: str = "Model"):
    lbl_dir = img_dir.parent / "labels"
    imgs = sorted([p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    preds = model_obj.predict(source=str(img_dir), imgsz=640, conf=conf_th, iou=iou_th, device=0, verbose=False)

    # 4x4 matris: satırlar tahmin [0, 1, 2, BG(FN)], sütunlar gerçek [0, 1, 2, BG(FP)]
    cm = np.zeros((4, 4), dtype=int)
    fn_areas = []
    per_img_stats = []  # bootstrap için (tp_c, fp_c, fn_c)
    hud_counts = Counter()

    for r in preds:
        ip = Path(r.path)
        h, w = r.orig_shape
        lp = lbl_dir / f"{ip.stem}.txt"
        gts = []
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                ps = ln.strip().split()
                if len(ps) >= 5:
                    c = int(float(ps[0]))
                    xc, yc, bw, bh = map(float, ps[1:5])
                    x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
                    x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
                    gts.append((c, [x1, y1, x2, y2], bw * bh))

        pr_list = []
        if r.boxes is not None and len(r.boxes) > 0:
            for box, cf, pc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                pr_list.append((pc, float(cf), box.tolist()))

        # HUD durumu aynı conf_th ile hesapla
        t_boxes = [b for pc, _, b in pr_list if pc == 0]
        n_boxes = [b for pc, _, b in pr_list if pc == 1]
        d_boxes = [b for pc, _, b in pr_list if pc == 2]
        if t_boxes:
            min_d = 1.0
            diag = math.hypot(w, h)
            for tb in t_boxes:
                tx, ty = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
                for db in d_boxes:
                    dx, dy = (db[0] + db[2]) / 2, (db[1] + db[3]) / 2
                    min_d = min(min_d, math.hypot(tx - dx, ty - dy) / diag)
            if d_boxes and min_d < 0.30:
                hud_counts["KRITIK - YAKIN TEMAS"] += 1
            else:
                hud_counts["YUKSEK - TEHDIT MEVCUT"] += 1
        elif n_boxes:
            hud_counts["ORTA - GOZLEM"] += 1
        else:
            hud_counts["DUSUK - GUVENLI"] += 1

        # Greedy IoU eşleştirme (yüksek conf öncelikli)
        pr_sorted = sorted(pr_list, key=lambda x: x[1], reverse=True)
        matched_gt = set()
        tp_c, fp_c, fn_c = Counter(), Counter(), Counter()
        for pc, cf, pbox in pr_sorted:
            best_iou, best_j = 0.0, -1
            for j, (gc, gbox, _) in enumerate(gts):
                if j in matched_gt:
                    continue
                iou_v = box_iou(pbox, gbox)
                if iou_v > best_iou:
                    best_iou, best_j = iou_v, j
            if best_iou >= iou_th and best_j >= 0:
                matched_gt.add(best_j)
                gc = gts[best_j][0]
                cm[pc, gc] += 1
                if pc == gc:
                    tp_c[gc] += 1
                else:
                    fp_c[pc] += 1
                    fn_c[gc] += 1
            else:
                cm[pc, 3] += 1
                fp_c[pc] += 1

        for j, (gc, _, area_rel) in enumerate(gts):
            if j not in matched_gt:
                cm[3, gc] += 1
                fn_c[gc] += 1
                fn_areas.append(area_rel * 100.0)  # görüntü alanı %'si

        per_img_stats.append((tp_c, fp_c, fn_c))

    # %95 Bootstrap Güven Aralığı (1000 örneklem)
    rng = np.random.default_rng(42)
    n_imgs = len(per_img_stats)
    boot_p, boot_r, boot_f1 = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
    for _ in range(1000):
        idxs = rng.integers(0, n_imgs, size=n_imgs)
        tps, fps, fns = Counter(), Counter(), Counter()
        for idx in idxs:
            t, f, n = per_img_stats[idx]
            tps.update(t); fps.update(f); fns.update(n)
        for c in [0, 1, 2]:
            p = tps[c] / (tps[c] + fps[c]) if (tps[c] + fps[c]) > 0 else 0.0
            rec = tps[c] / (tps[c] + fns[c]) if (tps[c] + fns[c]) > 0 else 0.0
            f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
            boot_p[c].append(p); boot_r[c].append(rec); boot_f1[c].append(f1)

    print(f"\n=== 4. [{tag}] TEK EŞİK (conf={conf_th}) TEST_SPLIT KARMAŞIKLIK MATRİSİ ===")
    df_cm = pd.DataFrame(
        cm,
        index=["Pred_Tehdit", "Pred_Notr", "Pred_Dost", "Pred_BG(FN)"],
        columns=["True_Tehdit", "True_Notr", "True_Dost", "True_BG(FP)"],
    )
    print(df_cm)

    print(f"\n--- [{tag}] Sınıf Bazlı Ölçütler ve %95 Bootstrap GA (conf={conf_th}) ---")
    for c, cname in [(0, "Tehdit"), (1, "Notr"), (2, "Dost")]:
        tp = cm[c, c]
        fp = cm[c, :].sum() - tp
        fn = cm[:, c].sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        p_ci = np.percentile(boot_p[c], [2.5, 97.5])
        r_ci = np.percentile(boot_r[c], [2.5, 97.5])
        f_ci = np.percentile(boot_f1[c], [2.5, 97.5])
        print(f"  {c}-{cname:6s} | TP={tp:3d} FP={fp:3d} FN={fn:3d} | P={p:.4f} [{p_ci[0]:.3f}-{p_ci[1]:.3f}] | R={rec:.4f} [{r_ci[0]:.3f}-{r_ci[1]:.3f}] | F1={f1:.4f} [{f_ci[0]:.3f}-{f_ci[1]:.3f}]")

    print(f"  HUD Dağılımı (conf={conf_th}): {dict(hud_counts)}")
    if fn_areas:
        arr = np.array(fn_areas)
        print(f"  Kaçırılan (FN) Nesne Alanı (n={len(arr)}): Medyan=%{np.median(arr):.2f}, Ort=%{np.mean(arr):.2f}, Küçük (<%1 görüntü alanı) oranı=%{100*(arr < 1.0).mean():.1f}")

evaluate_single_threshold(ft_model, splits["test"], conf_th=OPT_CONF, tag="YOLOv8s_FineTuned")

if BASE_WEIGHTS.exists():
    base_model = YOLO(str(BASE_WEIGHTS))
    evaluate_single_threshold(base_model, splits["test"], conf_th=OPT_CONF, tag="YOLOv8s_Taban_Seed123")
else:
    print(f"\n[Bilgi] Taban ağırlık yolu bulunamadı, kontrol edin: {BASE_WEIGHTS}")

# 5) 3 MİMARİNİN PARAMETRE, GFLOPs VE ÇIKARIM SÜRESİ (ms) KIYASI
print("\n=== 5. MİMARİ KARMAŞIKLIK VE HIZ KIYASI (T4 GPU, imgsz=640) ===")
dummy = np.zeros((640, 640, 3), dtype=np.uint8)
for mname, mfile in [("YOLOv8s", "yolov8s.pt"), ("YOLOv9s", "yolov9s.pt"), ("YOLO11s", "yolo11s.pt")]:
    m = YOLO(mfile)
    info = m.info(verbose=False)  # (layers, params, gradients, flops)
    for _ in range(10):  # warmup
        m.predict(dummy, imgsz=640, device=0, verbose=False)
    t0 = time.perf_counter()
    for _ in range(50):
        m.predict(dummy, imgsz=640, device=0, verbose=False)
    dt_ms = (time.perf_counter() - t0) / 50 * 1000
    print(f"  {mname:8s} | Parametre: {info[1]:,d} | GFLOPs: {info[3]:.1f} | Ortalama Çıkarım: {dt_ms:.2f} ms ({1000/dt_ms:.1f} FPS)")


# --- Hucre 27 ---
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from ultralytics import YOLO
import yaml

# Gerekirse kendi Drive yolunu güncelle:
FIXED_YAML = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
FT_WEIGHTS = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov8s_finetuned/best_finetuned.pt")
OUT_DIR = Path("/content/tek_esik_kanit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))
root = Path(cfg["path"]) if cfg.get("path") else FIXED_YAML.parent
val_dir = (root / cfg["val"]).resolve() if not Path(cfg["val"]).is_absolute() else Path(cfg["val"])
test_dir = (root / cfg["test"]).resolve() if not Path(cfg["test"]).is_absolute() else Path(cfg["test"])

# 1) Aynı karede Tehdit(0) + Dost(2) sayısı
for name, d in [("train", (root / cfg["train"]).resolve()), ("val", val_dir), ("test", test_dir)]:
    lbl_d = d.parent / "labels"
    co_td = 0
    for lp in lbl_d.glob("*.txt"):
        cs = {int(float(ln.split()[0])) for ln in lp.read_text().splitlines() if len(ln.split()) >= 5}
        if 0 in cs and 2 in cs:
            co_td += 1
    print(f"[{name}] Aynı karede Tehdit(0) + Dost(2) içeren görüntü: {co_td}")

# 2) Valid F1-conf eğrisinden tek optimal eşik
model = YOLO(str(FT_WEIGHTS))
vres = model.val(data=str(FIXED_YAML), split="val", imgsz=640, batch=16, device=0, verbose=False)
mean_f1 = vres.box.f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1))
CONF_TH = round(float(best_idx / 1000.0), 3)
print(f"Tek çalışma eşiği (valid max mean-F1): conf = {CONF_TH} (F1 = {mean_f1[best_idx]:.4f})")

# 3) Test üzerinde aynı CONF_TH ile 4x4 matris ve P/R/F1
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0

lbl_test = test_dir.parent / "labels"
preds = model.predict(source=str(test_dir), imgsz=640, conf=CONF_TH, iou=0.50, device=0, verbose=False)
cm = np.zeros((4, 4), dtype=int)
fn_areas = []

for r in preds:
    h, w = r.orig_shape
    lp = lbl_test / f"{Path(r.path).stem}.txt"
    gts = []
    if lp.exists():
        for ln in lp.read_text().splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                c = int(float(ps[0]))
                xc, yc, bw, bh = map(float, ps[1:5])
                gts.append((c, [(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h], bw*bh*100.0))
    prs = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box, cf, pc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            prs.append((pc, float(cf), box.tolist()))
    matched = set()
    for pc, cf, pb in sorted(prs, key=lambda x: x[1], reverse=True):
        bi, bj = 0.0, -1
        for j, (gc, gb, _) in enumerate(gts):
            if j not in matched:
                iv = iou(pb, gb)
                if iv > bi:
                    bi, bj = iv, j
        if bi >= 0.50 and bj >= 0:
            matched.add(bj)
            cm[pc, gts[bj][0]] += 1
        else:
            cm[pc, 3] += 1
    for j, (gc, _, ar) in enumerate(gts):
        if j not in matched:
            cm[3, gc] += 1
            fn_areas.append(ar)

print("\n4x4 Matris (Satır: Pred [0,1,2,BG], Sütun: True [0,1,2,BG]):")
print(pd.DataFrame(cm, index=["Pred_Tehdit", "Pred_Notr", "Pred_Dost", "Pred_BG(FN)"],
                   columns=["True_Tehdit", "True_Notr", "True_Dost", "True_BG(FP)"]))

for c, nm in [(0, "Tehdit"), (1, "Notr"), (2, "Dost")]:
    tp = cm[c, c]
    fp = cm[c, :].sum() - tp
    fn = cm[:, c].sum() - tp
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    print(f"  {c}-{nm:6s}: TP={tp}, FP={fp}, FN={fn} -> P={p:.4f}, R={rec:.4f}, F1={f1:.4f}")

if fn_areas:
    arr = np.array(fn_areas)
    print(f"FN Alan (n={len(arr)}): Medyan=%{np.median(arr):.2f}, < %1 alan oranı=%{100*(arr<1.0).mean():.1f}")


# --- Hucre 30 ---
val_res = model.val(
    data=str(local_yaml),
    split="test",
    imgsz=640,
    batch=16,
    conf=0.25,
    iou=0.50,
    device=0,
    plots=True,
    project=str(OUT_ROOT),
    name="test_metrikler",
    exist_ok=True,
    verbose=True,
)


# --- Hucre 31 ---
from ultralytics import YOLO

model = YOLO(str(WEIGHTS_PATH))
val_res = model.val(
    data=str(local_yaml),
    split="test",
    imgsz=640,
    batch=16,
    conf=0.25,
    iou=0.50,
    device=0,
    plots=True,
    project=str(OUT_ROOT),
    name="test_metrikler",
    exist_ok=True,
    verbose=True,
)


# --- Hucre 32 ---
from pathlib import Path
import torch
from ultralytics import YOLO
import yaml

assert torch.cuda.is_available(), "GPU aktif değil!"

my_drive = Path("/content/drive/MyDrive")

# 1) Ağırlık (.pt) ve YAML (.yaml) dosyalarını ara
pt_files = sorted(
    [
        p
        for p in my_drive.rglob("*.pt")
        if p.is_file() and p.stat().st_size > 100_000
    ],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
yaml_files = sorted(
    [
        p
        for p in my_drive.rglob("*.yaml")
        if p.is_file() and ".config" not in str(p)
    ]
)

assert len(pt_files) > 0, (
    "Drive içinde .pt dosyası bulunamadı! Yolunu elle yazmalısın."
)
assert len(yaml_files) > 0, (
    "Drive içinde .yaml dosyası bulunamadı! Yolunu elle yazmalısın."
)

WEIGHTS_PATH = pt_files[0]
fixed_cands = [p for p in yaml_files if "fixed_data.yaml" in p.name]
SRC_YAML = fixed_cands[0] if fixed_cands else yaml_files[0]

cfg = yaml.safe_load(SRC_YAML.read_text(encoding="utf-8"))
split_root = SRC_YAML.parent

local_yaml = Path("/content/eval_fixed_data.yaml")
local_yaml.write_text(
    yaml.safe_dump(
        {
            "path": str(split_root),
            "train": str(split_root / "train" / "images"),
            "val": str(split_root / "valid" / "images"),
            "test": str(split_root / "test_split" / "images"),
            "nc": 3,
            "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
        },
        sort_keys=False,
        allow_unicode=True,
    ),
    encoding="utf-8",
)

print("WEIGHTS_PATH:", WEIGHTS_PATH)
print("local_yaml  :", local_yaml)

model = YOLO(str(WEIGHTS_PATH))
val_res = model.val(
    data=str(local_yaml),
    split="test",
    imgsz=640,
    batch=16,
    conf=0.25,
    iou=0.50,
    device=0,
    plots=True,
    project="/content/test_degerlendirme",
    name="test_metrikler",
    exist_ok=True,
    verbose=True,
)


# --- Hucre 34 ---
import math
from pathlib import Path
import shutil
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import auc, roc_curve
import torch
from ultralytics import YOLO
import yaml
from google.colab import drive

assert torch.cuda.is_available(), "GPU aktif değil!"
drive.mount("/content/drive", force_remount=True)

# 1) Ağırlık ve YAML yollarını otomatik bul (bulunamazsa yolunu doğrudan aşağıya yaz)
my_drive = Path("/content/drive/MyDrive")
pt_cands = sorted(
    [
        p
        for p in my_drive.rglob("*.pt")
        if p.is_file() and p.stat().st_size > 1_000_000
    ],
    key=lambda p: (
        "finetuned" in p.name.lower(),
        "best" in p.name.lower(),
        p.stat().st_mtime,
    ),
    reverse=True,
)
yaml_cands = sorted(my_drive.rglob("fixed_data.yaml"))

assert len(pt_cands) > 0, "Drive'da .pt dosyası bulunamadı! Yolunu elle yaz."
assert (
    len(yaml_cands) > 0
), "Drive'da fixed_data.yaml bulunamadı! Yolunu elle yaz."

WEIGHTS_PATH = pt_cands[0]
SRC_YAML = yaml_cands[0]
split_root = SRC_YAML.parent
val_imgs = split_root / "valid" / "images"
test_imgs = split_root / "test_split" / "images"

local_yaml = Path("/content/eval_single_conf.yaml")
local_yaml.write_text(
    yaml.safe_dump(
        {
            "path": str(split_root),
            "train": str(val_imgs),
            "val": str(val_imgs),
            "test": str(test_imgs),
            "nc": 3,
            "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
        },
        sort_keys=False,
        allow_unicode=True,
    ),
    encoding="utf-8",
)

OUT_DIR = Path("/content/tek_esik_sonuclar")
if OUT_DIR.exists():
  shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(WEIGHTS_PATH))
class_names = {0: "Tehdit", 1: "Notr", 2: "Dost"}

# 2) VALID (956 görsel) üzerinde F1-conf taraması (test sızıntısı olmadan eşik seçimi)
val_check = model.val(
    data=str(local_yaml),
    split="val",
    imgsz=640,
    batch=16,
    device=0,
    plots=True,
    project=str(OUT_DIR),
    name="valid_esik_analizi",
    exist_ok=True,
    verbose=False,
)

# F1 eğrisinden valid max-F1 eşiğini oku
f1_curve = val_check.box.f1_curve  # (nc, 1000)
mean_f1_per_conf = f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1_per_conf))
valid_best_conf = round(float(val_check.box.px[best_idx]), 2)
print(
    f"Valid (956 görsel) max-F1 eşiği: {valid_best_conf:.2f}"
    f" (Macro-F1={mean_f1_per_conf[best_idx]:.4f})"
)

# Tek ortak çalışma noktası: valid max-F1 eşiği (istersen 0.45 de yazabilirsin)
ORTAK_CONF = valid_best_conf
print(f"\n>>> SEÇİLEN TEK ORTAK GÜVEN EŞİĞİ (ORTAK_CONF): {ORTAK_CONF:.2f} <<<\n")

# 3) TEST (238 görsel) üzerinde AYNI ORTAK_CONF ile val() -> Matris + mAP
test_val = model.val(
    data=str(local_yaml),
    split="test",
    imgsz=640,
    batch=16,
    conf=ORTAK_CONF,
    iou=0.50,
    device=0,
    plots=True,
    project=str(OUT_DIR),
    name="test_tek_esik",
    exist_ok=True,
    verbose=False,
)

# 4) AYNI ORTAK_CONF ile ham matrisi yazdır ve matrisle %100 tutarlı P, R, F1 hesapla
cm = test_val.confusion_matrix.matrix.astype(int)  # 4x4: [Tehdit, Notr, Dost, BG]
print("=== KARMAŞIKLIK MATRİSİ (Satır=Tahmin, Sütun=Gerçek, BG dahil 4x4) ===")
cm_df = pd.DataFrame(
    cm,
    index=["Tahmin: Tehdit", "Tahmin: Notr", "Tahmin: Dost", "Tahmin: BG (FN)"],
    columns=["Gerçek: Tehdit", "Gerçek: Notr", "Gerçek: Dost", "Gerçek: BG (FP)"],
)
print(cm_df)

rows = []
for i in range(3):
  tp = int(cm[i, i])
  fn = int(cm[:, i].sum() - tp)
  fp = int(cm[i, :].sum() - tp)
  gt_tot = tp + fn
  p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
  r_val = tp / gt_tot if gt_tot > 0 else 0.0
  f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
  rows.append({
      "Sinif": f"{i}: {class_names[i]}",
      "Gercek_Nesne": gt_tot,
      "TP": tp,
      "FP (BG dahil)": fp,
      "FN (BG dahil)": fn,
      "Precision (Matris)": round(p_val, 4),
      "Recall (Matris)": round(r_val, 4),
      "F1 (Matris)": round(f1_val, 4),
      "mAP50": round(float(test_val.box.ap50[i]), 4),
      "mAP50-95": round(float(test_val.box.ap[i]), 4),
  })

df_unified = pd.DataFrame(rows)
macro_p = df_unified["Precision (Matris)"].mean()
macro_r = df_unified["Recall (Matris)"].mean()
macro_f1 = df_unified["F1 (Matris)"].mean()
print(f"\n=== TEK EŞİK (conf={ORTAK_CONF:.2f}) TEST ÖLÇÜTLERİ ===")
print(df_unified.to_string(index=False))
print(
    f"Makro Ortalama -> P: {macro_p:.4f} | R: {macro_r:.4f} | Macro-F1:"
    f" {macro_f1:.4f} | mAP@50: {float(test_val.box.map50):.4f} | mAP@50-95:"
    f" {float(test_val.box.map):.4f}"
)

# 5) AYNI ORTAK_CONF ile HUD ve 3x3 Örnek Görseller
preds_unified = model.predict(
    source=str(test_imgs),
    imgsz=640,
    conf=ORTAK_CONF,
    iou=0.50,
    device=0,
    save=True,
    project=str(OUT_DIR),
    name="tahminler_ortak_conf",
    exist_ok=True,
    verbose=False,
)

hud_rows = []
for r in preds_unified:
  img_path = Path(r.path)
  h, w = r.orig_shape
  diag = math.hypot(w, h)
  tehditler, notrler, dostlar = [], [], []
  if r.boxes is not None and len(r.boxes) > 0:
    for box, cf, cid in zip(
        r.boxes.xyxy.cpu().numpy(),
        r.boxes.conf.cpu().numpy(),
        r.boxes.cls.cpu().numpy().astype(int),
    ):
      cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
      if cid == 0:
        tehditler.append((cx, cy))
      elif cid == 1:
        notrler.append((cx, cy))
      else:
        dostlar.append((cx, cy))
  yakin = False
  if tehditler and dostlar:
    d_min = min(
        math.hypot(tx - dx, ty - dy) / diag
        for tx, ty in tehditler
        for dx, dy in dostlar
    )
    yakin = d_min < 0.30
  if tehditler and yakin:
    seviye = "Kritik – Yakın Temas"
  elif tehditler:
    seviye = "Yüksek – Tehdit Mevcut"
  elif notrler:
    seviye = "Orta – Gözlem"
  else:
    seviye = "Düşük – Güvenli"
  hud_rows.append({"gorsel": img_path.name, "risk_seviyesi": seviye})

df_hud = pd.DataFrame(hud_rows)
print(f"\n=== TEK EŞİK (conf={ORTAK_CONF:.2f}) HUD RİSK DAĞILIMI (N=238) ===")
print(df_hud["risk_seviyesi"].value_counts())


# --- Hucre 35 ---
import math
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from ultralytics import YOLO
import yaml
from google.colab import drive

assert torch.cuda.is_available(), "GPU aktif değil!"

# Eski /content/drive kalıntısı varsa temizle ve yeni noktaya bağla
if Path("/content/drive").is_symlink() or Path("/content/drive").exists():
  shutil.rmtree("/content/drive", ignore_errors=True)

MOUNT_DIR = Path("/content/drive_eval")
MOUNT_DIR.mkdir(parents=True, exist_ok=True)
drive.mount(str(MOUNT_DIR), force_remount=True)

my_drive = MOUNT_DIR / "MyDrive"

# 1) Ağırlık ve fixed_data.yaml dosyalarını bul
pt_cands = sorted(
    [
        p
        for p in my_drive.rglob("*.pt")
        if p.is_file() and p.stat().st_size > 1_000_000
    ],
    key=lambda p: (
        "finetuned" in p.name.lower(),
        "best" in p.name.lower(),
        p.stat().st_mtime,
    ),
    reverse=True,
)
yaml_cands = sorted(my_drive.rglob("fixed_data.yaml"))

assert len(pt_cands) > 0, "Drive'da .pt dosyası bulunamadı! Yolunu elle yaz."
assert (
    len(yaml_cands) > 0
), "Drive'da fixed_data.yaml bulunamadı! Yolunu elle yaz."

WEIGHTS_PATH = pt_cands[0]
SRC_YAML = yaml_cands[0]
split_root = SRC_YAML.parent
val_imgs = split_root / "valid" / "images"
test_imgs = split_root / "test_split" / "images"

local_yaml = Path("/content/eval_single_conf.yaml")
local_yaml.write_text(
    yaml.safe_dump(
        {
            "path": str(split_root),
            "train": str(val_imgs),
            "val": str(val_imgs),
            "test": str(test_imgs),
            "nc": 3,
            "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
        },
        sort_keys=False,
        allow_unicode=True,
    ),
    encoding="utf-8",
)

OUT_DIR = Path("/content/tek_esik_sonuclar")
if OUT_DIR.exists():
  shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(WEIGHTS_PATH))
class_names = {0: "Tehdit", 1: "Notr", 2: "Dost"}

# 2) VALID (956 görsel) üzerinde F1-conf eğrisinden ortak eşiği seç
val_check = model.val(
    data=str(local_yaml),
    split="val",
    imgsz=640,
    batch=16,
    device=0,
    plots=True,
    project=str(OUT_DIR),
    name="valid_esik_analizi",
    exist_ok=True,
    verbose=False,
)

f1_curve = val_check.box.f1_curve  # (nc, 1000)
mean_f1_per_conf = f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1_per_conf))
ORTAK_CONF = round(float(val_check.box.px[best_idx]), 2)
print("Kullanılan ağırlık:", WEIGHTS_PATH)
print(
    f"Valid max-F1 -> ORTAK_CONF = {ORTAK_CONF:.2f}"
    f" (Macro-F1={mean_f1_per_conf[best_idx]:.4f})"
)

# 3) TEST (238 görsel) üzerinde AYNI ORTAK_CONF ile val()
test_val = model.val(
    data=str(local_yaml),
    split="test",
    imgsz=640,
    batch=16,
    conf=ORTAK_CONF,
    iou=0.50,
    device=0,
    plots=True,
    project=str(OUT_DIR),
    name="test_tek_esik",
    exist_ok=True,
    verbose=False,
)

# 4) Matris + birebir tutarlı P, R, F1, mAP
cm = test_val.confusion_matrix.matrix.astype(int)
print(
    "\n=== KARMAŞIKLIK MATRİSİ (Satır=Tahmin, Sütun=Gerçek, BG dahil 4x4) ==="
)
cm_df = pd.DataFrame(
    cm,
    index=["Tahmin: Tehdit", "Tahmin: Notr", "Tahmin: Dost", "Tahmin: BG (FN)"],
    columns=["Gerçek: Tehdit", "Gerçek: Notr", "Gerçek: Dost", "Gerçek: BG (FP)"],
)
print(cm_df)

rows = []
for i in range(3):
  tp = int(cm[i, i])
  fn = int(cm[:, i].sum() - tp)
  fp = int(cm[i, :].sum() - tp)
  gt_tot = tp + fn
  p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
  r_val = tp / gt_tot if gt_tot > 0 else 0.0
  f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
  rows.append({
      "Sinif": f"{i}: {class_names[i]}",
      "Gercek": gt_tot,
      "TP": tp,
      "FP": fp,
      "FN": fn,
      "P": round(p_val, 4),
      "R": round(r_val, 4),
      "F1": round(f1_val, 4),
      "mAP50": round(float(test_val.box.ap50[i]), 4),
      "mAP50-95": round(float(test_val.box.ap[i]), 4),
  })

df_unified = pd.DataFrame(rows)
print(f"\n=== TEK EŞİK (conf={ORTAK_CONF:.2f}) TEST ÖLÇÜTLERİ ===")
print(df_unified.to_string(index=False))
print(
    "Makro P:",
    round(df_unified["P"].mean(), 4),
    "| Makro R:",
    round(df_unified["R"].mean(), 4),
    "| Macro-F1:",
    round(df_unified["F1"].mean(), 4),
    "| mAP@50:",
    round(float(test_val.box.map50), 4),
    "| mAP@50-95:",
    round(float(test_val.box.map), 4),
)

# 5) AYNI ORTAK_CONF ile HUD dağılımı
preds_unified = model.predict(
    source=str(test_imgs),
    imgsz=640,
    conf=ORTAK_CONF,
    iou=0.50,
    device=0,
    save=True,
    project=str(OUT_DIR),
    name="tahminler_ortak_conf",
    exist_ok=True,
    verbose=False,
)

hud_rows = []
for r in preds_unified:
  h, w = r.orig_shape
  diag = math.hypot(w, h)
  tehditler, notrler, dostlar = [], [], []
  if r.boxes is not None and len(r.boxes) > 0:
    for box, cid in zip(
        r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
    ):
      cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
      if cid == 0:
        tehditler.append((cx, cy))
      elif cid == 1:
        notrler.append((cx, cy))
      else:
        dostlar.append((cx, cy))
  yakin = False
  if tehditler and dostlar:
    d_min = min(
        math.hypot(tx - dx, ty - dy) / diag
        for tx, ty in tehditler
        for dx, dy in dostlar
    )
    yakin = d_min < 0.30
  if tehditler and yakin:
    seviye = "Kritik – Yakın Temas"
  elif tehditler:
    seviye = "Yüksek – Tehdit Mevcut"
  elif notrler:
    seviye = "Orta – Gözlem"
  else:
    seviye = "Düşük – Güvenli"
  hud_rows.append({"gorsel": Path(r.path).name, "risk_seviyesi": seviye})

print(f"\n=== TEK EŞİK (conf={ORTAK_CONF:.2f}) HUD RİSK DAĞILIMI (N=238) ===")
print(pd.DataFrame(hud_rows)["risk_seviyesi"].value_counts())

# Çıktıları Drive'a yedekle
drive_out = my_drive / "Yeni_Proje_UAV_YOLO_3Seed" / "tek_esik_nihai_test"
shutil.copytree(OUT_DIR, drive_out, dirs_exist_ok=True)
print("\nDrive'a yedeklendi:", drive_out)


# --- Hucre 36 ---
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

my_drive = Path("/content/drive/MyDrive")

# Ağırlık ve YAML yollarını bul
WEIGHTS_PATH = sorted(my_drive.rglob("best_finetuned.pt"))[0]
SRC_YAML = sorted(my_drive.rglob("fixed_data.yaml"))[0]
split_root = SRC_YAML.parent

local_yaml = Path("/content/audit_data.yaml")
local_yaml.write_text(yaml.safe_dump({
    "path": str(split_root),
    "train": str(split_root / "valid" / "images"),
    "val": str(split_root / "valid" / "images"),
    "test": str(split_root / "test_split" / "images"),
    "nc": 3,
    "names": {0: "Tehdit", 1: "Notr", 2: "Dost"},
}, sort_keys=False, allow_unicode=True), encoding="utf-8")

model = YOLO(str(WEIGHTS_PATH))

# 1) VALID kümesinde en iyi ortak güven eşiğini (conf*) F1 eğrisinden bul
val_res = model.val(data=str(local_yaml), split="val", imgsz=640, batch=16, device=0, verbose=False)
# Ultralytics f1_curve: (nc, 1000) -> x ekseni np.linspace(0, 1, 1000)
px = np.linspace(0, 1, val_res.box.f1_curve.shape[1])
mean_f1 = val_res.box.f1_curve.mean(axis=0)
best_idx = int(np.argmax(mean_f1))
OPT_CONF = round(float(px[best_idx]), 3)
print(f"=== 1. VALID OPTIMAL ORTAK ESIK (conf*) : {OPT_CONF} (Macro-F1: {mean_f1[best_idx]:.4f}) ===")

# 2) TEST_SPLIT (238 görsel) üzerinde TEK ORTAK ESIK (OPT_CONF) ile Matris + P/R/F1 + Bootstrap %95 GA
def box_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0

test_imgs_dir = split_root / "test_split" / "images"
test_lbls_dir = split_root / "test_split" / "labels"
preds = model.predict(source=str(test_imgs_dir), imgsz=640, conf=OPT_CONF, iou=0.50, device=0, verbose=False)

# Matris satır: tahmin (0,1,2,3=FN), sütun: gerçek (0,1,2,3=FP_bg)
cm = np.zeros((4, 4), dtype=int)
per_image_records = []
same_frame_td = 0

for r in preds:
    img_p = Path(r.path)
    h, w = r.orig_shape
    lbl_p = test_lbls_dir / f"{img_p.stem}.txt"
    gts = []
    if lbl_p.exists():
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            p = ln.strip().split()
            if len(p) >= 5:
                c = int(float(p[0]))
                xc, yc, bw, bh = map(float, p[1:5])
                gts.append((c, [(xc - bw/2)*w, (yc - bh/2)*h, (xc + bw/2)*w, (yc + bh/2)*h]))
    gt_classes = {g[0] for g in gts}
    if 0 in gt_classes and 2 in gt_classes:
        same_frame_td += 1

    ps = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box, cf, pc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            ps.append((pc, float(cf), box.tolist()))

    matched = set()
    img_tp = [0, 0, 0]
    img_fp = [0, 0, 0]
    img_fn = [0, 0, 0]

    for pc, cf, pbox in sorted(ps, key=lambda x: x[1], reverse=True):
        best_i, best_idx_g = 0.0, -1
        for idx_g, (gc, gbox) in enumerate(gts):
            if idx_g in matched:
                continue
            iv = box_iou(pbox, gbox)
            if iv > best_i:
                best_i, best_idx_g = iv, idx_g
        if best_i >= 0.50 and best_idx_g >= 0:
            matched.add(best_idx_g)
            gc = gts[best_idx_g][0]
            cm[pc, gc] += 1
            if pc == gc:
                img_tp[pc] += 1
            else:
                img_fp[pc] += 1
                img_fn[gc] += 1
        else:
            cm[pc, 3] += 1
            img_fp[pc] += 1

    for idx_g, (gc, _) in enumerate(gts):
        if idx_g not in matched:
            cm[3, gc] += 1
            img_fn[gc] += 1

    per_image_records.append((img_tp, img_fp, img_fn))

print("\n=== 2. ORTAK ESIKTE (conf* =", OPT_CONF, ") KARMAŞIKLIK MATRİSİ (Satır: Tahmin 0,1,2,FN | Sütun: Gerçek 0,1,2,FP_bg) ===")
print(pd.DataFrame(cm, index=["Tahmin_Tehdit", "Tahmin_Notr", "Tahmin_Dost", "Kacirilan_FN"],
                   columns=["Gercek_Tehdit", "Gercek_Notr", "Gercek_Dost", "ArkaPlan_FP"]))

print("\n=== 3. MATRİS İLE %100 TUTARLI SINIF ÖLÇÜTLERİ VE GÖRÜNTÜ BAZLI BOOTSTRAP %95 GA ===")
rng = np.random.default_rng(42)
n_imgs = len(per_image_records)
names = ["0: Tehdit", "1: Notr", "2: Dost"]
for c in range(3):
    tp = cm[c, c]
    fp = cm[c, :].sum() - tp
    fn = cm[:, c].sum() - tp
    p_val = tp / (tp + fp) if (tp + fp) > 0 else 0
    r_val = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_val = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0

    boot_f1 = []
    for _ in range(2000):
        idxs = rng.integers(0, n_imgs, size=n_imgs)
        btp = sum(per_image_records[i][0][c] for i in idxs)
        bfp = sum(per_image_records[i][1][c] for i in idxs)
        bfn = sum(per_image_records[i][2][c] for i in idxs)
        bp = btp / (btp + bfp) if (btp + bfp) > 0 else 0
        br = btp / (btp + bfn) if (btp + bfn) > 0 else 0
        boot_f1.append(2 * bp * br / (bp + br) if (bp + br) > 0 else 0)
    ci_low, ci_high = np.percentile(boot_f1, [2.5, 97.5])
    print(f"{names[c]} -> TP:{tp}, FP:{fp}, FN:{fn} | P:{p_val:.4f}, R:{r_val:.4f}, F1:{f1_val:.4f} (95% GA: [{ci_low:.4f}, {ci_high:.4f}])")

# 4) Görsel başına sınıf dağılımı ve aynı karede Tehdit+Dost sayısı
for sub in ["train", "valid", "test_split"]:
    ldir = split_root / sub / "labels"
    if not ldir.exists():
        continue
    only_or_has = {0: 0, 1: 0, 2: 0}
    both_td = 0
    total_f = 0
    for lf in ldir.glob("*.txt"):
        total_f += 1
        cs = {int(float(x.split()[0])) for x in lf.read_text().splitlines() if len(x.split()) >= 5}
        for c in cs:
            if c in only_or_has:
                only_or_has[c] += 1
        if 0 in cs and 2 in cs:
            both_td += 1
    print(f"\n[{sub}] Toplam etiket dosyası: {total_f} | Sınıf içeren kare sayısı: {only_or_has} | Aynı karede Tehdit+Dost: {both_td}")

# 5) pHash ile train - valid - test_split arası benzer görsel sızıntı taraması
from PIL import Image
def dhash(p):
    im = Image.open(p).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(im)
    diff = arr[:, 1:] > arr[:, :-1]
    return int("".join("1" if b else "0" for b in diff.flatten()), 2)

hashes = {}
for sub in ["train", "valid", "test_split"]:
    idir = split_root / sub / "images"
    if idir.exists():
        hashes[sub] = [(p.name, dhash(p)) for p in idir.glob("*.*")]

for s1, s2 in [("train", "test_split"), ("valid", "test_split"), ("train", "valid")]:
    if s1 in hashes and s2 in hashes:
        near = 0
        for _, h1 in hashes[s1]:
            for _, h2 in hashes[s2]:
                if (h1 ^ h2).bit_count() <= 4:
                    near += 1
                    break
        print(f"pHash benzerlik taraması ({s1} vs {s2}, hamming<=4): {near} görsel")


# --- Hucre 37 ---
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

base_dir = Path(
    "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/test_rapor_ciktilari/test_metrikler"
)

for baslik, dosya in [
    ("Şekil 7.3a — Normalize Karmaşıklık Matrisi", "confusion_matrix_normalized.png"),
    ("Şekil 7.3b — Ham Karmaşıklık Matrisi", "confusion_matrix.png"),
]:
  p = base_dir / dosya
  if p.exists():
    plt.figure(figsize=(8, 6))
    plt.imshow(Image.open(p))
    plt.axis("off")
    plt.title(baslik, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()
  else:
    print("Dosya bulunamadı:", p)


# --- Hucre 38 ---
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

my_drive = Path("/content/drive/MyDrive")

# Drive'da bulunan karmaşıklık matrisi dosyalarını listele
bulunan_norm = sorted(my_drive.rglob("confusion_matrix_normalized.png"))
bulunan_raw = sorted(my_drive.rglob("confusion_matrix.png"))

print("Bulunan normalize matrisler:")
for p in bulunan_norm:
  print(" -", p)

print("\nBulunan ham matrisler:")
for p in bulunan_raw:
  print(" -", p)

# En son güncellenen (veya test_metrikler altındaki) dosyaları çizdir
hedef_norm = next(
    (p for p in bulunan_norm if "test_metrikler" in str(p)),
    bulunan_norm[-1] if bulunan_norm else None,
)
hedef_raw = next(
    (p for p in bulunan_raw if "test_metrikler" in str(p)),
    bulunan_raw[-1] if bulunan_raw else None,
)

for baslik, p in [
    ("Şekil 7.3a — Normalize Karmaşıklık Matrisi", hedef_norm),
    ("Şekil 7.3b — Ham Karmaşıklık Matrisi", hedef_raw),
]:
  if p is not None and p.exists():
    plt.figure(figsize=(8, 6))
    plt.imshow(Image.open(p))
    plt.axis("off")
    plt.title(baslik, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


# --- Hucre 83 ---
%%bash
set -e

rm -rf /content/repo_456_kodlar
mkdir -p /content/repo_456_kodlar/src/notebooks /content/repo_456_kodlar/src/extracted_scripts

python3 - << 'EOF'
import json, zipfile
from pathlib import Path

dst = Path("/content/repo_456_kodlar")
nb_out_dir = dst / "src/notebooks"
py_out_dir = dst / "src/extracted_scripts"

zip_candidates = [
    Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_635_dosya.zip"),
    Path("/content/Otonom_Hava_Sistemi_635_dosya.zip"),
]
zip_path = next((p for p in zip_candidates if p.exists()), None)

target_names = {"untitled4.ipynb", "untitled5.ipynb", "untitled6.ipynb"}
found_nbs = {}

# 1) Önce ZIP içinde varsa oradan al
if zip_path:
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.namelist():
            p = Path(m)
            if p.name.lower() in target_names and not m.endswith("/"):
                out_p = nb_out_dir / p.name
                out_p.write_bytes(zf.read(m))
                found_nbs[p.name] = out_p

# 2) Eksik kalanları /content veya Drive içinde ara
for root in [Path("/content"), Path("/content/drive/MyDrive")]:
    if not root.exists():
        continue
    for p in root.rglob("*.ipynb"):
        if "repo_456_kodlar" in str(p):
            continue
        if p.name.lower() in target_names and p.name not in found_nbs:
            out_p = nb_out_dir / p.name
            out_p.write_bytes(p.read_bytes())
            found_nbs[p.name] = out_p

train_keys = (".train(", "epochs", "seed", "finetune", "yolo(")
test_keys = (".val(", ".predict(", "test_split", "roc_curve", "confusion_matrix", "conf=0.25", "conf = 0.25")

total_train_cells = 0
total_test_cells = 0

for nb_name, nb_path in sorted(found_nbs.items()):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stem = nb_path.stem
    train_parts = [f"# {nb_name} - EGITIM (TRAIN) KODLARI\n"]
    test_parts = [f"# {nb_name} - TEST VE DEGERLENDIRME KODLARI\n"]
    t_cnt = 0
    e_cnt = 0

    for idx, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        src_text = "".join(cell.get("source", []))
        low = src_text.lower()
        is_train = any(k in low for k in train_keys)
        is_test = any(k in low for k in test_keys)

        if is_train:
            t_cnt += 1
            train_parts.append(f"\n# --- Hucre {idx} ---\n{src_text}\n")
        if is_test:
            e_cnt += 1
            test_parts.append(f"\n# --- Hucre {idx} ---\n{src_text}\n")

    if t_cnt > 0:
        (py_out_dir / f"{stem}_train.py").write_text("\n".join(train_parts), encoding="utf-8")
    if e_cnt > 0:
        (py_out_dir / f"{stem}_test.py").write_text("\n".join(test_parts), encoding="utf-8")

    total_train_cells += t_cnt
    total_test_cells += e_cnt
    print(f"{nb_name}: {t_cnt} eğitim hücresi, {e_cnt} test/değerlendirme hücresi bulundu.")

print(f"\nToplam çıkarılan eğitim hücresi: {total_train_cells} | test hücresi: {total_test_cells}")
EOF

cd /content/repo_456_kodlar
git init -b main
git config user.email "caglasunduzacar@users.noreply.github.com"
git config user.name "caglasunduzacar"
git add .
git commit -m "Untitled4, Untitled5 ve Untitled6 icinden egitim ve test kodlari"
git status -s


# --- Hucre 86 ---
import base64
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# --- 1) Çıkış dizinleri ---
BASE_OUT = Path("/content/untitled_4_5_6_tam_paket")
DIRS = {
    "notebooks": BASE_OUT / "01_notebooklar",
    "train": BASE_OUT / "02_egitim_kodlari",
    "finetune": BASE_OUT / "03_ince_ayar_kodlari",
    "test": BASE_OUT / "04_test_kodlari",
    "all_code": BASE_OUT / "05_tum_notebook_kodlari",
    "metrics": BASE_OUT / "06_siniflandirma_olcutleri",
    "cm": BASE_OUT / "07_karmasiklik_matrisleri",
    "curves": BASE_OUT / "08_grafikler",
    "images": BASE_OUT / "09_gorseller",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# --- 2) Kaynak ZIP / Colab / Drive'dan Untitled4, 5, 6 ve mevcut çıktıları topla ---
zip_candidates = [
    Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_635_dosya.zip"),
    Path("/content/Otonom_Hava_Sistemi_635_dosya.zip"),
]
zip_path = next((p for p in zip_candidates if p.exists()), None)

target_nbs = {"untitled4.ipynb", "untitled5.ipynb", "untitled6.ipynb"}
found_nbs = {}

if zip_path:
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.namelist():
            if m.endswith("/"):
                continue
            low = m.lower()
            fname = Path(m).name.lower()
            if fname in target_nbs:
                out_nb = DIRS["notebooks"] / Path(m).name
                out_nb.write_bytes(zf.read(m))
                found_nbs[fname] = out_nb
            elif low.endswith((".png", ".jpg", ".jpeg")):
                if "confusion" in low or "matrix" in low:
                    (DIRS["cm"] / Path(m).name).write_bytes(zf.read(m))
                elif any(k in low for k in ("curve", "roc", "pr_", "f1_", "results", "grafik")):
                    (DIRS["curves"] / Path(m).name).write_bytes(zf.read(m))
                else:
                    (DIRS["images"] / Path(m).name).write_bytes(zf.read(m))
            elif low.endswith(".csv"):
                (DIRS["metrics"] / Path(m).name).write_bytes(zf.read(m))

# Eksik notebook varsa Colab veya Drive'da ara
for root in [Path("/content"), Path("/content/drive/MyDrive")]:
    if not root.exists():
        continue
    for p in root.rglob("*.ipynb"):
        if str(BASE_OUT) in str(p):
            continue
        low = p.name.lower()
        if low in target_nbs and low not in found_nbs:
            out_nb = DIRS["notebooks"] / p.name
            out_nb.write_bytes(p.read_bytes())
            found_nbs[low] = out_nb

# --- 3) Notebook hücrelerinden Eğitim, İnce Ayar, Test kodlarını ve gömülü görselleri ayıkla ---
train_kw = (".train(", "epochs=", "epochs =", "yolo(", "model = yolo")
ft_kw = ("finetune", "fine_tune", "fine-tune", "freeze", "lr0=", "lr0 =", "best.pt")
test_kw = (".val(", ".predict(", "test_split", "confusion_matrix", "roc_curve", "auc", "conf=0.25", "conf = 0.25")

for nb_key, nb_path in sorted(found_nbs.items()):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stem = nb_path.stem

    all_buf = [f"# {nb_path.name} - TUM KOD HUCRELERI\n"]
    tr_buf = [f"# {nb_path.name} - EGITIM KODLARI\n"]
    ft_buf = [f"# {nb_path.name} - INCE AYAR (FINE-TUNING) KODLARI\n"]
    te_buf = [f"# {nb_path.name} - TEST VE DEGERLENDIRME KODLARI\n"]

    tr_n = ft_n = te_n = code_n = 0

    for c_idx, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") == "code":
            code_n += 1
            src = "".join(cell.get("source", []))
            low = src.lower()
            block = f"\n# --- Hucre {c_idx} ---\n{src}\n"
            all_buf.append(block)

            if any(k in low for k in ft_kw):
                ft_buf.append(block)
                ft_n += 1
            elif any(k in low for k in train_kw):
                tr_buf.append(block)
                tr_n += 1

            if any(k in low for k in test_kw):
                te_buf.append(block)
                te_n += 1

        # Hücre çıktısındaki gömülü PNG görselleri çıkar
        for o_idx, out in enumerate(cell.get("outputs", []), start=1):
            img_b64 = out.get("data", {}).get("image/png")
            if img_b64:
                if isinstance(img_b64, list):
                    img_b64 = "".join(img_b64)
                out_png = DIRS["images"] / f"{stem}_cell{c_idx}_out{o_idx}.png"
                out_png.write_bytes(base64.b64decode(img_b64))

    (DIRS["all_code"] / f"{stem}_tum_kodlar.py").write_text("\n".join(all_buf), encoding="utf-8")
    if tr_n:
        (DIRS["train"] / f"{stem}_egitim.py").write_text("\n".join(tr_buf), encoding="utf-8")
    if ft_n:
        (DIRS["finetune"] / f"{stem}_ince_ayar.py").write_text("\n".join(ft_buf), encoding="utf-8")
    if te_n:
        (DIRS["test"] / f"{stem}_test.py").write_text("\n".join(te_buf), encoding="utf-8")

    print(f"{nb_path.name}: {code_n} kod hücresi | eğitim={tr_n}, ince_ayar={ft_n}, test={te_n}")

# --- 4) Ağırlık ve veri YAML varsa test ölçütleri + karmaşıklık matrisi + ROC/PR/F1 üret ---
my_drive = Path("/content/drive/MyDrive")
pt_cands = sorted(
    [p for p in [Path("/content"), my_drive] if p.exists() for p in p.rglob("*.pt") if str(BASE_OUT) not in str(p)],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
yaml_cands = sorted(
    [p for p in [Path("/content"), my_drive] if p.exists() for p in p.rglob("fixed_data.yaml")],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)

if pt_cands and yaml_cands:
    try:
        import torch
        from ultralytics import YOLO
        from sklearn.metrics import roc_curve, auc

        weights_p = next((p for p in pt_cands if "finetuned" in p.name.lower()), pt_cands[0])
        src_yaml = yaml_cands[0]
        split_root = src_yaml.parent
        test_imgs = split_root / "test_split" / "images"
        val_imgs = split_root / "valid" / "images"

        if test_imgs.exists():
            eval_yaml = Path("/content/eval_456_data.yaml")
            eval_yaml.write_text(
                "\n".join([
                    f"path: {split_root}",
                    f"val: {val_imgs if val_imgs.exists() else test_imgs}",
                    f"test: {test_imgs}",
                    "nc: 3",
                    "names:",
                    "  0: Tehdit",
                    "  1: Notr",
                    "  2: Dost",
                ]),
                encoding="utf-8",
            )
            model = YOLO(str(weights_p))
            val_res = model.val(
                data=str(eval_yaml),
                split="test",
                imgsz=640,
                device=0 if torch.cuda.is_available() else "cpu",
                plots=True,
                project=str(DIRS["metrics"]),
                name="yolo_test_eval",
                exist_ok=True,
                verbose=False,
            )

            cls_map = {0: "Tehdit", 1: "Notr", 2: "Dost"}
            rows = []
            for i in range(3):
                p_i = float(val_res.box.p[i]) if len(val_res.box.p) > i else np.nan
                r_i = float(val_res.box.r[i]) if len(val_res.box.r) > i else np.nan
                f1_i = (2 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0 else 0.0
                rows.append({
                    "Sinif": f"{i}: {cls_map[i]}",
                    "Precision": round(p_i, 4),
                    "Recall": round(r_i, 4),
                    "F1": round(f1_i, 4),
                    "mAP50": round(float(val_res.box.ap50[i]), 4) if len(val_res.box.ap50) > i else np.nan,
                    "mAP50-95": round(float(val_res.box.ap[i]), 4) if len(val_res.box.ap) > i else np.nan,
                })
            gp, gr = float(val_res.box.mp), float(val_res.box.mr)
            gf1 = (2 * gp * gr / (gp + gr)) if (gp + gr) > 0 else 0.0
            rows.append({
                "Sinif": "all (Genel)",
                "Precision": round(gp, 4),
                "Recall": round(gr, 4),
                "F1": round(gf1, 4),
                "mAP50": round(float(val_res.box.map50), 4),
                "mAP50-95": round(float(val_res.box.map), 4),
            })
            df_out = pd.DataFrame(rows)
            df_out.to_csv(DIRS["metrics"] / "siniflandirma_ve_tespit_olcutleri.csv", index=False)
            print("\n--- Sınıflandırma / Tespit Ölçütleri ---")
            print(df_out.to_string(index=False))

            eval_dir = DIRS["metrics"] / "yolo_test_eval"
            for cm_name in ["confusion_matrix.png", "confusion_matrix_normalized.png"]:
                if (eval_dir / cm_name).exists():
                    shutil.copy2(eval_dir / cm_name, DIRS["cm"] / cm_name)
            for c_name in ["PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png"]:
                if (eval_dir / c_name).exists():
                    shutil.copy2(eval_dir / c_name, DIRS["curves"] / c_name)
    except Exception as e:
        print("Değerlendirme çalıştırılırken not:", e)

# --- 5) Özet ve ZIP yedek ---
print("\n=== KLASÖR DOSYA SAYILARI ===")
for k, d in DIRS.items():
    cnt = sum(1 for f in d.rglob("*") if f.is_file())
    print(f" - {k:12s}: {cnt} dosya")

zip_final = shutil.make_archive("/content/Untitled_4_5_6_Komple_Paket", "zip", root_dir=str(BASE_OUT))
if my_drive.exists():
    shutil.copy2(zip_final, my_drive / "Untitled_4_5_6_Komple_Paket.zip")
    print("\nZIP kaydedildi:", my_drive / "Untitled_4_5_6_Komple_Paket.zip")


# --- Hucre 87 ---
import base64
import json
import shutil
import zipfile
from pathlib import Path

# 1) Sadece Untitled4, Untitled5 ve Untitled6 için temiz çıkış klasörü
OUT = Path("/content/sadece_not_defteri_4_5_6")
if OUT.exists():
    shutil.rmtree(OUT)

DIRS = {
    "notebooklar": OUT / "01_notebooklar",
    "egitim": OUT / "02_egitim_kodlari",
    "ince_ayar": OUT / "03_ince_ayar_kodlari",
    "test": OUT / "04_test_kodlari",
    "tum_kodlar": OUT / "05_tum_kodlar",
    "gorseller_grafikler": OUT / "06_gorseller_ve_grafikler",
    "olcut_ciktilari": OUT / "07_siniflandirma_olcutleri_metin",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# 2) Yalnızca Untitled4.ipynb, Untitled5.ipynb ve Untitled6.ipynb dosyalarını bul
hedefler = {"untitled4.ipynb", "untitled5.ipynb", "untitled6.ipynb"}
bulunanlar = {}

# Önce Drive veya /content içindeki .ipynb dosyalarına bak
for kok in [Path("/content"), Path("/content/drive/MyDrive")]:
    if not kok.exists():
        continue
    for p in kok.rglob("*.ipynb"):
        if str(OUT) in str(p):
            continue
        ad = p.name.lower()
        if ad in hedefler and ad not in bulunanlar:
            hedef_p = DIRS["notebooklar"] / p.name
            shutil.copy2(p, hedef_p)
            bulunanlar[ad] = hedef_p

# Bulunamayan varsa yedek ZIP içinden sadece bu 3 notebook'u al
for z_yol in [
    Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_635_dosya.zip"),
    Path("/content/Otonom_Hava_Sistemi_635_dosya.zip"),
]:
    if z_yol.exists() and len(bulunanlar) < 3:
        with zipfile.ZipFile(z_yol) as zf:
            for m in zf.namelist():
                ad = Path(m).name.lower()
                if ad in hedefler and ad not in bulunanlar and not m.endswith("/"):
                    hedef_p = DIRS["notebooklar"] / Path(m).name
                    hedef_p.write_bytes(zf.read(m))
                    bulunanlar[ad] = hedef_p

print("Bulunan not defterleri:", [p.name for p in sorted(bulunanlar.values())])

# 3) Sadece bu 3 notebook'un içindeki kodları ve hücre çıktılarını ayrıştır
egitim_kw = (".train(", "epochs=", "epochs =", "yolo(", "model = yolo")
ince_ayar_kw = ("finetune", "fine_tune", "fine-tune", "freeze", "lr0=", "lr0 =", "best.pt")
test_kw = (".val(", ".predict(", "test_split", "confusion_matrix", "roc_curve", "auc", "conf=0.25", "conf = 0.25", "precision", "recall", "map50")

for _, nb_path in sorted(bulunanlar.items()):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stem = nb_path.stem

    tum_kod = [f"# {nb_path.name} - TUM KOD HUCRELERI\n"]
    egitim_kod = [f"# {nb_path.name} - EGITIM KODLARI\n"]
    ince_ayar_kod = [f"# {nb_path.name} - INCE AYAR (FINE-TUNING) KODLARI\n"]
    test_kod = [f"# {nb_path.name} - TEST VE DEGERLENDIRME KODLARI\n"]
    metin_cikti = [f"=== {nb_path.name} HÜCRE ÇIKTILARI (ÖLÇÜTLER / TABLOLAR) ===\n"]

    e_say = ia_say = t_say = gorsel_say = 0

    for idx, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue

        src = "".join(cell.get("source", []))
        low = src.lower()
        blok = f"\n# --- Hucre {idx} ---\n{src}\n"
        tum_kod.append(blok)

        if any(k in low for k in ince_ayar_kw):
            ince_ayar_kod.append(blok)
            ia_say += 1
        elif any(k in low for k in egitim_kw):
            egitim_kod.append(blok)
            e_say += 1

        if any(k in low for k in test_kw):
            test_kod.append(blok)
            t_say += 1

        # Hücre çıktılarındaki görseller (grafik, karmaşıklık matrisi, tahmin görseli) ve metrik tabloları
        for o_idx, out in enumerate(cell.get("outputs", []), start=1):
            data = out.get("data", {})
            if "image/png" in data:
                b64 = data["image/png"]
                if isinstance(b64, list):
                    b64 = "".join(b64)
                img_p = DIRS["gorseller_grafikler"] / f"{stem}_hucre{idx}_cikti{o_idx}.png"
                img_p.write_bytes(base64.b64decode(b64))
                gorsel_say += 1
            elif "image/jpeg" in data:
                b64 = data["image/jpeg"]
                if isinstance(b64, list):
                    b64 = "".join(b64)
                img_p = DIRS["gorseller_grafikler"] / f"{stem}_hucre{idx}_cikti{o_idx}.jpg"
                img_p.write_bytes(base64.b64decode(b64))
                gorsel_say += 1

            if "text" in out:
                txt = "".join(out["text"])
                if any(k in txt.lower() for k in ("map50", "precision", "recall", "f1", "sinif", "tehdit", "dost", "notr", "auc", "confusion")):
                    metin_cikti.append(f"\n--- Hucre {idx} Ciktisi ---\n{txt}")
            elif "text/plain" in data:
                txt = "".join(data["text/plain"])
                if any(k in txt.lower() for k in ("map50", "precision", "recall", "f1", "sinif", "tehdit", "dost", "notr", "auc", "confusion")):
                    metin_cikti.append(f"\n--- Hucre {idx} Ciktisi ---\n{txt}")

    (DIRS["tum_kodlar"] / f"{stem}_tum_kodlar.py").write_text("\n".join(tum_kod), encoding="utf-8")
    if e_say:
        (DIRS["egitim"] / f"{stem}_egitim.py").write_text("\n".join(egitim_kod), encoding="utf-8")
    if ia_say:
        (DIRS["ince_ayar"] / f"{stem}_ince_ayar.py").write_text("\n".join(ince_ayar_kod), encoding="utf-8")
    if t_say:
        (DIRS["test"] / f"{stem}_test.py").write_text("\n".join(test_kod), encoding="utf-8")
    if len(metin_cikti) > 1:
        (DIRS["olcut_ciktilari"] / f"{stem}_olcutler.txt").write_text("\n".join(metin_cikti), encoding="utf-8")

    print(f"{nb_path.name} -> eğitim: {e_say} hücre | ince ayar: {ia_say} hücre | test: {t_say} hücre | gömülü görsel/grafik: {gorsel_say} adet")

print("\nKlasör hazır:", OUT)


# --- Hucre 94 ---
%%bash
set -e

rm -rf /content/github_456_paket
mkdir -p /content/github_456_paket

python3 - << 'EOF'
import base64, json, shutil, zipfile
from pathlib import Path

dst = Path("/content/github_456_paket")
dirs = {
    "nb": dst / "01_not_defterleri",
    "train": dst / "02_egitim_kodu",
    "ft": dst / "03_ince_ayar_kodu",
    "test": dst / "04_test_kodu",
    "all_py": dst / "05_tum_kodlar",
    "metrics": dst / "06_siniflandirma_olcutleri",
    "cm": dst / "07_karmasiklik_matrisi",
    "roc": dst / "08_roc_egrisi",
    "curves": dst / "09_grafikler",
    "imgs": dst / "10_gorseller",
}
for d in dirs.values():
    d.mkdir(parents=True, exist_ok=True)

targets = {"untitled4.ipynb", "untitled5.ipynb", "untitled6.ipynb"}
found_nbs = {}

search_roots = [p for p in [Path("/content"), Path("/content/drive/MyDrive")] if p.exists()]

# 1) Notebook'ları bul
for root in search_roots:
    for p in root.rglob("*.ipynb"):
        if str(dst) in str(p):
            continue
        low = p.name.lower()
        if low in targets and low not in found_nbs:
            out_p = dirs["nb"] / p.name
            shutil.copy2(p, out_p)
            found_nbs[low] = out_p

# Eksik notebook varsa yedek ZIP'ten tamamla
for zp in [
    Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_635_dosya.zip"),
    Path("/content/Otonom_Hava_Sistemi_635_dosya.zip"),
]:
    if zp.exists() and len(found_nbs) < 3:
        with zipfile.ZipFile(zp) as zf:
            for m in zf.namelist():
                if m.endswith("/"):
                    continue
                low = Path(m).name.lower()
                if low in targets and low not in found_nbs:
                    out_p = dirs["nb"] / Path(m).name
                    out_p.write_bytes(zf.read(m))
                    found_nbs[low] = out_p

# 2) Notebook içindeki kodları ve gömülü görselleri/metinleri ayır
train_kw = (".train(", "epochs=", "epochs =", "yolo(", "model = yolo")
ft_kw = ("finetune", "fine_tune", "fine-tune", "freeze", "lr0=", "lr0 =", "best.pt")
test_kw = (".val(", ".predict(", "test_split", "confusion_matrix", "roc_curve", "auc", "conf=0.25", "conf = 0.25", "precision", "recall", "map50")

for _, nb_p in sorted(found_nbs.items()):
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    stem = nb_p.stem
    all_lines = [f"# {nb_p.name} - TUM KODLAR\n"]
    tr_lines = [f"# {nb_p.name} - EGITIM KODU\n"]
    ft_lines = [f"# {nb_p.name} - INCE AYAR KODU\n"]
    te_lines = [f"# {nb_p.name} - TEST KODU\n"]
    txt_lines = [f"=== {nb_p.name} OLCUT / CIKTI METINLERI ===\n"]

    for idx, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            low = src.lower()
            blk = f"\n# --- Hucre {idx} ---\n{src}\n"
            all_lines.append(blk)
            if any(k in low for k in ft_kw):
                ft_lines.append(blk)
            elif any(k in low for k in train_kw):
                tr_lines.append(blk)
            if any(k in low for k in test_kw):
                te_lines.append(blk)

        for o_idx, out in enumerate(cell.get("outputs", []), start=1):
            data = out.get("data", {})
            for mime, ext in [("image/png", ".png"), ("image/jpeg", ".jpg")]:
                if mime in data:
                    b64 = data[mime]
                    if isinstance(b64, list):
                        b64 = "".join(b64)
                    (dirs["imgs"] / f"{stem}_h{idx}_o{o_idx}{ext}").write_bytes(base64.b64decode(b64))
            for key in ("text", "text/plain"):
                raw = out.get(key) if key == "text" else data.get(key)
                if raw:
                    t = "".join(raw)
                    if any(k in t.lower() for k in ("map50", "precision", "recall", "f1", "auc", "roc", "confusion", "tehdit", "dost", "notr")):
                        txt_lines.append(f"\n--- Hucre {idx} ---\n{t}")

    (dirs["all_py"] / f"{stem}_tum_kodlar.py").write_text("\n".join(all_lines), encoding="utf-8")
    if len(tr_lines) > 1:
        (dirs["train"] / f"{stem}_egitim.py").write_text("\n".join(tr_lines), encoding="utf-8")
    if len(ft_lines) > 1:
        (dirs["ft"] / f"{stem}_ince_ayar.py").write_text("\n".join(ft_lines), encoding="utf-8")
    if len(te_lines) > 1:
        (dirs["test"] / f"{stem}_test.py").write_text("\n".join(te_lines), encoding="utf-8")
    if len(txt_lines) > 1:
        (dirs["metrics"] / f"{stem}_olcutler.txt").write_text("\n".join(txt_lines), encoding="utf-8")

# 3) Drive ve /content içindeki ilgili grafik, karmaşıklık matrisi, ROC, görsel ve metrik dosyalarını topla
for root in search_roots:
    for p in root.rglob("*"):
        if not p.is_file() or str(dst) in str(p):
            continue
        if p.suffix.lower() in {".pt", ".pth", ".pyc"} or "__pycache__" in p.parts:
            continue
        low = p.name.lower()
        full_low = str(p).lower()
        relevant = any(k in full_low for k in ("yolo", "test_rapor", "3seed", "hud", "roc", "confusion", "untitled4", "untitled5", "untitled6"))
        if not relevant:
            continue

        if low.endswith(".csv"):
            shutil.copy2(p, dirs["metrics"] / p.name)
        elif low.endswith((".png", ".jpg", ".jpeg")):
            if "confusion" in low or "matrix" in low:
                shutil.copy2(p, dirs["cm"] / p.name)
            elif "roc" in low or "auc" in low:
                shutil.copy2(p, dirs["roc"] / p.name)
            elif any(k in low for k in ("curve", "pr_", "f1_", "results", "grafik")):
                shutil.copy2(p, dirs["curves"] / p.name)
            else:
                shutil.copy2(p, dirs["imgs"] / p.name)

(dst / ".gitignore").write_text("*.pt\n*.pth\n*.pyc\n__pycache__/\n.DS_Store\n", encoding="utf-8")

print("=== HAZIRLANAN KLASÖR ÖZETİ ===")
for k, d in dirs.items():
    cnt = sum(1 for f in d.rglob("*") if f.is_file())
    print(f" - {k:10s} ({d.name:28s}): {cnt} dosya")
EOF

cd /content/github_456_paket
git init -b main
git config user.email "caglasunduzacar@users.noreply.github.com"
git config user.name "caglasunduzacar"
git add .
git commit -m "Untitled4, 5 ve 6: egitim, ince ayar, test kodlari, olcutler, matris, ROC ve gorseller"

if [ -z "${GH_TOKEN:-}" ]; then
  echo "HATA: GH_TOKEN boş! Önce Adım 1'i çalıştır."
  exit 1
fi

git remote remove origin 2>/dev/null || true
git remote add origin "https://x-access-token:***REDACTED***@github.com/caglasunduzacar/Otonom_Hava_Sistemi.git"
git push -u origin main --force 2>&1 || true
