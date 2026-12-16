# Untitled4.ipynb - EGITIM KODU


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
