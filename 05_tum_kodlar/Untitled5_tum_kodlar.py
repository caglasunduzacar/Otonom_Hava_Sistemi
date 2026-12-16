# Untitled5.ipynb - TUM KODLAR


# --- Hucre 1 ---
YOLOv9s


# --- Hucre 2 ---
# 1. Ultralytics kütüphanesini kur ve kontrol et
!pip install -q ultralytics
import ultralytics
ultralytics.checks()

# 2. Google Drive'ı Colab'a bağla
from google.colab import drive
drive.mount('/content/drive')


# --- Hucre 3 ---
import glob, os

print("Drive bağlı mı?:", os.path.exists("/content/drive/MyDrive"))
print("/content altındakiler:", os.listdir("/content"))
print("Bulunan tüm .yaml dosyaları:", glob.glob("/content/**/*.yaml", recursive=True))


# --- Hucre 4 ---
from collections import Counter
from pathlib import Path
import yaml

FIXED_YAML = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
assert FIXED_YAML.exists(), f"Bulunamadı: {FIXED_YAML}"

cfg = yaml.safe_load(FIXED_YAML.read_text(encoding="utf-8"))
print("YAML names:", cfg.get("names"))

lbl_dir = Path(cfg["val"]).parent / "labels"
counts = Counter()
for p in lbl_dir.glob("*.txt"):
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            counts[int(float(parts[0]))] += 1

print("Doğrulama etiketlerindeki ID sayıları:", dict(sorted(counts.items())))


# --- Hucre 5 ---
!pip install -q ultralytics

from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil! Çalışma zamanı türünü T4 GPU yapıp tekrar dene."
print("Aktif GPU:", torch.cuda.get_device_name(0))

# Doğrudan sabit split dosyasını hedefle (kısayol veya ana hesap yolu dahil)
preferred_fixed = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
if preferred_fixed.exists():
    DATA_YAML = preferred_fixed
else:
    found_fixed = sorted(Path("/content/drive/MyDrive").rglob("fixed_data.yaml"))
    assert len(found_fixed) > 0, (
        "fixed_data.yaml bulunamadı! Kısayol eklediysen 'Shared with me' -> 'Add shortcut to Drive' "
        "işlemini kontrol et veya tam yolu DATA_YAML değişkenine yaz."
    )
    DATA_YAML = found_fixed[0]

cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("Kullanılan YAML :", DATA_YAML)
print("Sınıflar        :", cfg.get("nc"), cfg.get("names"))

MODEL_TAG = "yolov9s"
WEIGHTS = "yolov9s.pt"
SEED = 42

OUT_ROOT = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed")
run_name = f"{MODEL_TAG}_seed{SEED}"
run_dir = OUT_ROOT / "runs" / run_name
last_pt = run_dir / "weights" / "last.pt"

if last_pt.exists():
    print(f"Yarım kalan eğitim bulundu, devam ediliyor: {last_pt}")
    model = YOLO(str(last_pt))
    results = model.train(resume=True, device=0)
else:
    print(f"Yeni eğitim başlıyor: {run_name}")
    model = YOLO(WEIGHTS)
    results = model.train(
        data=str(DATA_YAML),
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
        device=0,
        workers=2,
        project=str(OUT_ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

save_dir = Path(results.save_dir)
seed_out_dir = OUT_ROOT / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

best_pt = save_dir / "weights" / "best.pt"
results_csv = save_dir / "results.csv"

if best_pt.exists():
    shutil.copy2(best_pt, seed_out_dir / "best.pt")
    print("KAYDEDİLDİ ->", seed_out_dir / "best.pt")
if results_csv.exists():
    shutil.copy2(results_csv, seed_out_dir / "results.csv")
    print("KAYDEDİLDİ ->", seed_out_dir / "results.csv")

map50, map50_95 = None, None
if results_csv.exists():
    df = pd.read_csv(results_csv)
    c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
    c95 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
    if c50 and len(df) > 0:
        map50 = float(df[c50].max())
    if c95 and len(df) > 0:
        map50_95 = float(df[c95].max())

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


# --- Hucre 6 ---
!pip install -q ultralytics

from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil! Çalışma zamanı türünü GPU yapıp tekrar dene."
print("Aktif GPU:", torch.cuda.get_device_name(0))

preferred_fixed = Path("/content/drive/MyDrive/UAV_YOLO_Project/Sabit_Split_UAV/fixed_data.yaml")
if preferred_fixed.exists():
    DATA_YAML = preferred_fixed
else:
    found_fixed = sorted(Path("/content/drive/MyDrive").rglob("fixed_data.yaml"))
    assert len(found_fixed) > 0, (
        "fixed_data.yaml bulunamadı! Kısayol veya klasör yolunu kontrol et."
    )
    DATA_YAML = found_fixed[0]

cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("Kullanılan YAML :", DATA_YAML)
print("Sınıflar        :", cfg.get("nc"), cfg.get("names"))

MODEL_TAG = "yolov9s"
WEIGHTS = "yolov9s.pt"
SEED = 123

OUT_ROOT = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed")
run_name = f"{MODEL_TAG}_seed{SEED}"
run_dir = OUT_ROOT / "runs" / run_name
last_pt = run_dir / "weights" / "last.pt"

if last_pt.exists():
    print(f"Yarım kalan koşum bulundu, devam ediliyor: {last_pt}")
    model = YOLO(str(last_pt))
    results = model.train(resume=True, device=0)
else:
    print(f"Yeni eğitim başlıyor: {run_name}")
    model = YOLO(WEIGHTS)
    results = model.train(
        data=str(DATA_YAML),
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
        device=0,
        workers=2,
        project=str(OUT_ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

save_dir = Path(results.save_dir)
seed_out_dir = OUT_ROOT / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

best_pt = save_dir / "weights" / "best.pt"
results_csv = save_dir / "results.csv"

if best_pt.exists():
    shutil.copy2(best_pt, seed_out_dir / "best.pt")
    print("KAYDEDİLDİ ->", seed_out_dir / "best.pt")
if results_csv.exists():
    shutil.copy2(results_csv, seed_out_dir / "results.csv")
    print("KAYDEDİLDİ ->", seed_out_dir / "results.csv")

map50, map50_95 = None, None
if results_csv.exists():
    df = pd.read_csv(results_csv)
    c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
    c95 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
    if c50 and len(df) > 0:
        map50 = float(df[c50].max())
    if c95 and len(df) > 0:
        map50_95 = float(df[c95].max())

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


# --- Hucre 7 ---
from pathlib import Path
import torch
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil!"

# Drive veya /content içinde last.pt ara
candidates = list(Path("/content/drive/MyDrive").rglob("last.pt")) + list(Path("/content").rglob("last.pt"))
for c in candidates:
    print("Bulunan last.pt:", c, "| Boyut (MB):", round(c.stat().st_size / (1024 * 1024), 2))

# Doğru last.pt yolunu seçip kaldığı yerden devam ettir:
# model = YOLO("BURAYA_LAST_PT_YOLUNU_YAZ")
# model.train(resume=True, device=0)


# --- Hucre 8 ---
from pathlib import Path
import shutil
import pandas as pd
import torch
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil!"

RESUME_PT = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/runs/yolov9s_seed123/weights/last.pt")
assert RESUME_PT.exists(), f"Dosya bulunamadı: {RESUME_PT}"

model = YOLO(str(RESUME_PT))
results = model.train(resume=True, device=0)

# Bitince best.pt ve results.csv'yi düzenli seed klasörüne kopyala
save_dir = Path(results.save_dir)
run_name = save_dir.name
seed_out_dir = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed") / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

if (save_dir / "weights" / "best.pt").exists():
    shutil.copy2(save_dir / "weights" / "best.pt", seed_out_dir / "best.pt")
if (save_dir / "results.csv").exists():
    shutil.copy2(save_dir / "results.csv", seed_out_dir / "results.csv")
print("Yedeklendi ->", seed_out_dir)


# --- Hucre 9 ---
!pip install -q ultralytics

from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil! Çalışma zamanı türünü T4 GPU yapıp tekrar dene."
print("Aktif GPU:", torch.cuda.get_device_name(0))

my_drive = Path("/content/drive/MyDrive")
preferred_fixed = my_drive / "UAV_YOLO_Project" / "Sabit_Split_UAV" / "fixed_data.yaml"
if preferred_fixed.exists():
    DATA_YAML = preferred_fixed
else:
    found_fixed = sorted(my_drive.rglob("fixed_data.yaml"))
    assert len(found_fixed) > 0, (
        "fixed_data.yaml bulunamadı! Kısayol veya klasör yolunu kontrol et."
    )
    DATA_YAML = found_fixed[0]

cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("Kullanılan YAML :", DATA_YAML)
print("Sınıflar        :", cfg.get("nc"), cfg.get("names"))

MODEL_TAG = "yolov9s"
WEIGHTS = "yolov9s.pt"
SEED = 777

OUT_ROOT = my_drive / "Yeni_Proje_UAV_YOLO_3Seed"
run_name = f"{MODEL_TAG}_seed{SEED}"
run_dir = OUT_ROOT / "runs" / run_name
last_pt = run_dir / "weights" / "last.pt"

if last_pt.exists():
    print(f"Yarım kalan eğitim bulundu, devam ediliyor: {last_pt}")
    model = YOLO(str(last_pt))
    results = model.train(resume=True, device=0)
else:
    print(f"Yeni eğitim başlıyor: {run_name}")
    model = YOLO(WEIGHTS)
    results = model.train(
        data=str(DATA_YAML),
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
        device=0,
        workers=2,
        project=str(OUT_ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

save_dir = Path(results.save_dir)
seed_out_dir = OUT_ROOT / run_name
seed_out_dir.mkdir(parents=True, exist_ok=True)

best_pt = save_dir / "weights" / "best.pt"
results_csv = save_dir / "results.csv"

if best_pt.exists():
    shutil.copy2(best_pt, seed_out_dir / "best.pt")
    print("KAYDEDİLDİ ->", seed_out_dir / "best.pt")
if results_csv.exists():
    shutil.copy2(results_csv, seed_out_dir / "results.csv")
    print("KAYDEDİLDİ ->", seed_out_dir / "results.csv")

map50, map50_95 = None, None
if results_csv.exists():
    df = pd.read_csv(results_csv)
    c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
    c95 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
    if c50 and len(df) > 0:
        map50 = float(df[c50].max())
    if c95 and len(df) > 0:
        map50_95 = float(df[c95].max())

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


# --- Hucre 10 ---
from pathlib import Path
import shutil
import pandas as pd
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

base_dir = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed")
backup_root = base_dir / "YOLOV9S_TAM_YEDEK"
backup_root.mkdir(parents=True, exist_ok=True)

seeds = [42, 123, 777]
rows = []

for s in seeds:
    run_tag = f"yolov9s_seed{s}"
    target_dir = backup_root / run_tag
    target_dir.mkdir(parents=True, exist_ok=True)

    # Olası tüm klasörlerde bu seed'e ait dosyaları ara
    matched_bests = [
        p for p in base_dir.rglob("best.pt")
        if run_tag in str(p)
    ]
    matched_csvs = [
        p for p in base_dir.rglob("results.csv")
        if run_tag in str(p)
    ]
    matched_lasts = [
        p for p in base_dir.rglob("last.pt")
        if run_tag in str(p)
    ]

    # En güncel (son değiştirilen) dosyaları seçip yedekle
    best_src = max(matched_bests, key=lambda p: p.stat().st_mtime) if matched_bests else None
    csv_src  = max(matched_csvs,  key=lambda p: p.stat().st_mtime) if matched_csvs  else None
    last_src = max(matched_lasts, key=lambda p: p.stat().st_mtime) if matched_lasts else None

    best_dst = target_dir / "best.pt"
    csv_dst  = target_dir / "results.csv"
    last_dst = target_dir / "last.pt"

    if best_src and best_src.exists():
        shutil.copy2(best_src, best_dst)
    if csv_src and csv_src.exists():
        shutil.copy2(csv_src, csv_dst)
    if last_src and last_src.exists():
        shutil.copy2(last_src, last_dst)

    best_map50 = None
    best_map50_95 = None
    epochs_done = 0

    if csv_dst.exists():
        df = pd.read_csv(csv_dst)
        epochs_done = len(df)
        c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
        c95 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
        if c50 and len(df) > 0:
            best_map50 = round(float(df[c50].max()), 4)
        if c95 and len(df) > 0:
            best_map50_95 = round(float(df[c95].max()), 4)

    rows.append({
        "seed": s,
        "epochs_in_csv": epochs_done,
        "best_pt_var": best_dst.exists(),
        "results_csv_var": csv_dst.exists(),
        "last_pt_var": last_dst.exists(),
        "best_mAP50": best_map50,
        "best_mAP50_95": best_map50_95,
        "kaynak_best": str(best_src) if best_src else "YOK",
    })

ozet_df = pd.DataFrame(rows)
ozet_path = backup_root / "yolov9s_yedek_durum_ozeti.csv"
ozet_df.to_csv(ozet_path, index=False)

print("=== YOLOv9s YEDEKLEME DURUMU ===")
print(ozet_df[["seed", "epochs_in_csv", "best_pt_var", "results_csv_var", "last_pt_var", "best_mAP50", "best_mAP50_95"]].to_string(index=False))
print("\nÖzet dosyası kaydedildi:", ozet_path)


# --- Hucre 11 ---
import os, yaml

DATA_YAML = "/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1/data.yaml"
assert os.path.exists(DATA_YAML), "data.yaml bulunamadı!"

with open(DATA_YAML, "r") as f:
    cfg = yaml.safe_load(f)

print("Mevcut data.yaml:", cfg)
