# Untitled6.ipynb - TUM KODLAR


# --- Hucre 1 ---
yolo11s


# --- Hucre 2 ---
import base64
import json
import shutil
from pathlib import Path

OUT = Path("/content/sadece_not_defteri_4_5_6")
OUT.mkdir(parents=True, exist_ok=True)
nb_dir = OUT / "01_notebooklar"
nb_dir.mkdir(parents=True, exist_ok=True)

# En güncel Untitled6.ipynb dosyasını bul (Drive ve /content içinde en son değişeni seç)
adaylar = [
    p for kok in [Path("/content"), Path("/content/drive/MyDrive")] if kok.exists()
    for p in kok.rglob("*.ipynb")
    if p.name.lower() == "untitled6.ipynb" and str(OUT) not in str(p)
]
assert adaylar, "Güncel Untitled6.ipynb bulunamadı! Önce Drive/Colab'a yüklendiğinden emin ol."

guncel_nb6 = max(adaylar, key=lambda p: p.stat().st_mtime)
hedef_nb6 = nb_dir / "Untitled6.ipynb"
shutil.copy2(guncel_nb6, hedef_nb6)
print("Kullanılan güncel dosya:", guncel_nb6, "| Son güncelleme:", guncel_nb6.stat().st_mtime)

nb = json.loads(hedef_nb6.read_text(encoding="utf-8"))

egitim_kw = (".train(", "epochs=", "epochs =", "yolo(", "model = yolo")
ince_ayar_kw = ("finetune", "fine_tune", "fine-tune", "freeze", "lr0=", "lr0 =", "best.pt")
test_kw = (".val(", ".predict(", "test_split", "confusion_matrix", "roc_curve", "auc", "conf=0.25", "conf = 0.25", "precision", "recall", "map50")

tum_kod = ["# Untitled6.ipynb - TUM KOD HUCRELERI\n"]
egitim_kod = ["# Untitled6.ipynb - EGITIM KODLARI\n"]
ince_ayar_kod = ["# Untitled6.ipynb - INCE AYAR (FINE-TUNING) KODLARI\n"]
test_kod = ["# Untitled6.ipynb - TEST VE DEGERLENDIRME KODLARI\n"]
metin_cikti = ["=== Untitled6.ipynb HÜCRE ÇIKTILARI (ÖLÇÜTLER / TABLOLAR) ===\n"]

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

    for o_idx, out in enumerate(cell.get("outputs", []), start=1):
        data = out.get("data", {})
        if "image/png" in data:
            b64 = data["image/png"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            img_p = OUT / "06_gorseller_ve_grafikler" / f"Untitled6_hucre{idx}_cikti{o_idx}.png"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            img_p.write_bytes(base64.b64decode(b64))
            gorsel_say += 1
        elif "image/jpeg" in data:
            b64 = data["image/jpeg"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            img_p = OUT / "06_gorseller_ve_grafikler" / f"Untitled6_hucre{idx}_cikti{o_idx}.jpg"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            img_p.write_bytes(base64.b64decode(b64))
            gorsel_say += 1

        for key in ("text", "text/plain"):
            raw = out.get(key) if key == "text" else data.get(key)
            if raw:
                txt = "".join(raw)
                if any(k in txt.lower() for k in ("map50", "precision", "recall", "f1", "sinif", "tehdit", "dost", "notr", "auc", "confusion")):
                    metin_cikti.append(f"\n--- Hucre {idx} Ciktisi ---\n{txt}")

(OUT / "05_tum_kodlar/Untitled6_tum_kodlar.py").write_text("\n".join(tum_kod), encoding="utf-8")
if e_say:
    (OUT / "02_egitim_kodlari/Untitled6_egitim.py").write_text("\n".join(egitim_kod), encoding="utf-8")
if ia_say:
    (OUT / "03_ince_ayar_kodlari/Untitled6_ince_ayar.py").write_text("\n".join(ince_ayar_kod), encoding="utf-8")
if t_say:
    (OUT / "04_test_kodlari/Untitled6_test.py").write_text("\n".join(test_kod), encoding="utf-8")
if len(metin_cikti) > 1:
    (OUT / "07_siniflandirma_olcutleri_metin/Untitled6_olcutler.txt").write_text("\n".join(metin_cikti), encoding="utf-8")

print(f"Güncel Untitled6.ipynb -> eğitim: {e_say} | ince ayar: {ia_say} | test: {t_say} | görsel: {gorsel_say}")


# --- Hucre 3 ---
import zipfile
from pathlib import Path

# 1) Diskte herhangi bir .ipynb var mı bak
disk_nbs = [p for kok in [Path("/content"), Path("/content/drive/MyDrive")] if kok.exists() for p in kok.rglob("*.ipynb")]
print("Diskteki .ipynb sayısı:", len(disk_nbs))
for p in disk_nbs[:15]:
    print(" -", p)

# 2) Yedek ZIP içinde Untitled6.ipynb varsa çıkar
out_nb6 = Path("/content/sadece_not_defteri_4_5_6/01_notebooklar/Untitled6.ipynb")
out_nb6.parent.mkdir(parents=True, exist_ok=True)

for z_yol in [
    Path("/content/drive/MyDrive/Otonom_Hava_Sistemi_635_dosya.zip"),
    Path("/content/Otonom_Hava_Sistemi_635_dosya.zip"),
]:
    if z_yol.exists():
        with zipfile.ZipFile(z_yol) as zf:
            for m in zf.namelist():
                if Path(m).name.lower() == "untitled6.ipynb" and not m.endswith("/"):
                    out_nb6.write_bytes(zf.read(m))
                    print("ZIP'ten çıkarıldı:", out_nb6)


# --- Hucre 4 ---
from pathlib import Path
import datetime

drive_root = Path("/content/drive/MyDrive")
if drive_root.exists():
    nbs = sorted(drive_root.rglob("*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True)
    print(f"Drive'da {len(nbs)} adet .ipynb bulundu:\n")
    for p in nbs[:25]:
        dt = datetime.datetime.fromtimestamp(p.stat().st_mtime)
        print(f" - {dt:%Y-%m-%d %H:%M} | {p}")
else:
    print("Drive bağlı değil; önce drive.mount('/content/drive') çalıştır.")


# --- Hucre 5 ---
import base64
import datetime
import json
import shutil
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive", force_remount=True)
my_drive = Path("/content/drive/MyDrive")

# 1) Drive'daki tüm .ipynb dosyalarını listele (en son değişenler en üstte)
nbs = sorted(my_drive.rglob("*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True)
print(f"Drive'da {len(nbs)} adet .ipynb bulundu:\n")
for p in nbs[:25]:
    dt = datetime.datetime.fromtimestamp(p.stat().st_mtime)
    print(f" - {dt:%Y-%m-%d %H:%M} | {p}")

# 2) İsimde "untitled6" geçen en güncel dosyayı bul ve ayrıştır
aday6 = [p for p in nbs if "untitled6" in p.name.lower()]
if not aday6:
    raise FileNotFoundError("Drive'da adında 'untitled6' geçen bir .ipynb bulunamadı.")

guncel_nb6 = aday6[0]
OUT = Path("/content/sadece_not_defteri_4_5_6")
(OUT / "01_notebooklar").mkdir(parents=True, exist_ok=True)
hedef_nb6 = OUT / "01_notebooklar/Untitled6.ipynb"
shutil.copy2(guncel_nb6, hedef_nb6)
print("\nKullanılan güncel dosya:", guncel_nb6)

nb = json.loads(hedef_nb6.read_text(encoding="utf-8"))
egitim_kw = (".train(", "epochs=", "epochs =", "yolo(", "model = yolo")
ince_ayar_kw = ("finetune", "fine_tune", "fine-tune", "freeze", "lr0=", "lr0 =", "best.pt")
test_kw = (".val(", ".predict(", "test_split", "confusion_matrix", "roc_curve", "auc", "conf=0.25", "conf = 0.25", "precision", "recall", "map50")

tum_kod = ["# Untitled6.ipynb - TUM KOD HUCRELERI\n"]
egitim_kod = ["# Untitled6.ipynb - EGITIM KODLARI\n"]
ince_ayar_kod = ["# Untitled6.ipynb - INCE AYAR (FINE-TUNING) KODLARI\n"]
test_kod = ["# Untitled6.ipynb - TEST VE DEGERLENDIRME KODLARI\n"]
metin_cikti = ["=== Untitled6.ipynb HÜCRE ÇIKTILARI (ÖLÇÜTLER / TABLOLAR) ===\n"]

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

    for o_idx, out in enumerate(cell.get("outputs", []), start=1):
        data = out.get("data", {})
        if "image/png" in data:
            b64 = data["image/png"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            img_p = OUT / "06_gorseller_ve_grafikler" / f"Untitled6_hucre{idx}_cikti{o_idx}.png"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            img_p.write_bytes(base64.b64decode(b64))
            gorsel_say += 1
        elif "image/jpeg" in data:
            b64 = data["image/jpeg"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            img_p = OUT / "06_gorseller_ve_grafikler" / f"Untitled6_hucre{idx}_cikti{o_idx}.jpg"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            img_p.write_bytes(base64.b64decode(b64))
            gorsel_say += 1

        for key in ("text", "text/plain"):
            raw = out.get(key) if key == "text" else data.get(key)
            if raw:
                txt = "".join(raw)
                if any(k in txt.lower() for k in ("map50", "precision", "recall", "f1", "sinif", "tehdit", "dost", "notr", "auc", "confusion")):
                    metin_cikti.append(f"\n--- Hucre {idx} Ciktisi ---\n{txt}")

(OUT / "05_tum_kodlar/Untitled6_tum_kodlar.py").parent.mkdir(parents=True, exist_ok=True)
(OUT / "05_tum_kodlar/Untitled6_tum_kodlar.py").write_text("\n".join(tum_kod), encoding="utf-8")
if e_say:
    (OUT / "02_egitim_kodlari/Untitled6_egitim.py").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "02_egitim_kodlari/Untitled6_egitim.py").write_text("\n".join(egitim_kod), encoding="utf-8")
if ia_say:
    (OUT / "03_ince_ayar_kodlari/Untitled6_ince_ayar.py").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "03_ince_ayar_kodlari/Untitled6_ince_ayar.py").write_text("\n".join(ince_ayar_kod), encoding="utf-8")
if t_say:
    (OUT / "04_test_kodlari/Untitled6_test.py").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "04_test_kodlari/Untitled6_test.py").write_text("\n".join(test_kod), encoding="utf-8")
if len(metin_cikti) > 1:
    (OUT / "07_siniflandirma_olcutleri_metin/Untitled6_olcutler.txt").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "07_siniflandirma_olcutleri_metin/Untitled6_olcutler.txt").write_text("\n".join(metin_cikti), encoding="utf-8")

print(f"\nGüncel Untitled6 ayrıştırıldı -> eğitim: {e_say} | ince ayar: {ia_say} | test: {t_say} | görsel: {gorsel_say}")


# --- Hucre 6 ---
!pip install -q ultralytics

from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil! Çalışma zamanı türünü GPU yapıp tekrar dene."
print("Aktif GPU:", torch.cuda.get_device_name(0))

my_drive = Path("/content/drive/MyDrive")
found_fixed = sorted(my_drive.rglob("fixed_data.yaml"))
assert len(found_fixed) > 0, (
    "fixed_data.yaml bulunamadı! Paylaşılan klasörde 'Add shortcut to Drive' ile MyDrive'a eklediğinden emin ol."
)
DATA_YAML = found_fixed[0]

cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("Kullanılan YAML :", DATA_YAML)
print("Sınıflar        :", cfg.get("nc"), cfg.get("names"))

MODEL_TAG = "yolo11s"
WEIGHTS = "yolo11s.pt"
SEED = 42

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


# --- Hucre 7 ---
!pip install -q ultralytics

from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil! Çalışma zamanı türünü GPU yapıp tekrar dene."
print("Aktif GPU:", torch.cuda.get_device_name(0))

my_drive = Path("/content/drive/MyDrive")
found_fixed = sorted(my_drive.rglob("fixed_data.yaml"))
assert len(found_fixed) > 0, (
    "fixed_data.yaml bulunamadı! Paylaşılan klasörde 'Add shortcut to Drive' ile MyDrive'a eklediğinden emin ol."
)
DATA_YAML = found_fixed[0]

cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("Kullanılan YAML :", DATA_YAML)
print("Sınıflar        :", cfg.get("nc"), cfg.get("names"))

MODEL_TAG = "yolo11s"
WEIGHTS = "yolo11s.pt"
SEED = 123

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


# --- Hucre 8 ---
!pip install -q ultralytics

from pathlib import Path
import shutil
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from google.colab import drive

drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "GPU aktif değil! Çalışma zamanı türünü GPU yapıp tekrar dene."
print("Aktif GPU:", torch.cuda.get_device_name(0))

my_drive = Path("/content/drive/MyDrive")
found_fixed = sorted(my_drive.rglob("fixed_data.yaml"))
assert len(found_fixed) > 0, (
    "fixed_data.yaml bulunamadı! Paylaşılan klasörde 'Add shortcut to Drive' ile MyDrive'a eklediğinden emin ol."
)
DATA_YAML = found_fixed[0]

cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
print("Kullanılan YAML :", DATA_YAML)
print("Sınıflar        :", cfg.get("nc"), cfg.get("names"))

MODEL_TAG = "yolo11s"
WEIGHTS = "yolo11s.pt"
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


# --- Hucre 9 ---
from datetime import datetime
from pathlib import Path
import shutil
import pandas as pd
from google.colab import drive

# 1. Drive'ı bağla
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive", force_remount=True)

my_drive = Path("/content/drive/MyDrive")
out_root = my_drive / "Yeni_Proje_UAV_YOLO_3Seed"
backup_root = out_root / "YOLO11S_TAM_YEDEK"
backup_root.mkdir(parents=True, exist_ok=True)

seeds = [42, 123, 777]
ozet_kayitlar = []

# 2. Her seed için en güncel best.pt, results.csv, last.pt ve tüm run klasörünü yedekle
for s in seeds:
    tag = f"yolo11s_seed{s}"
    seed_backup_dir = backup_root / tag
    seed_backup_dir.mkdir(parents=True, exist_ok=True)

    # /content ve Drive'daki olası tüm YOLO11s seed dosyalarını tara
    search_roots = [Path("/content/runs"), out_root]
    bests, csvs, lasts, run_dirs = [], [], [], []

    for r_root in search_roots:
        if not r_root.exists():
            continue
        for p in r_root.rglob("*"):
            if not p.is_file():
                continue
            p_str = str(p)
            if tag in p_str or f"yolo11s" in p.parent.parent.name.lower() and f"seed{s}" in p_str:
                if p.name == "best.pt":
                    bests.append(p)
                elif p.name == "results.csv":
                    csvs.append(p)
                elif p.name == "last.pt":
                    lasts.append(p)
            if p.is_dir() and p.name == tag:
                run_dirs.append(p)

    # Klasör bazlı eşleşmeleri de ekle
    for r_root in search_roots:
        if not r_root.exists():
            continue
        for d in r_root.rglob("*"):
            if d.is_dir() and d.name == tag:
                run_dirs.append(d)
                if (d / "weights" / "best.pt").exists():
                    bests.append(d / "weights" / "best.pt")
                if (d / "weights" / "last.pt").exists():
                    lasts.append(d / "weights" / "last.pt")
                if (d / "results.csv").exists():
                    csvs.append(d / "results.csv")
                if (d / "best.pt").exists():
                    bests.append(d / "best.pt")
                if (d / "results.csv").exists():
                    csvs.append(d / "results.csv")

    # Tekilleştir ve en son değiştirileni seç
    bests = list({p.resolve(): p for p in bests if p.exists()}.values())
    csvs  = list({p.resolve(): p for p in csvs  if p.exists()}.values())
    lasts = list({p.resolve(): p for p in lasts if p.exists()}.values())

    best_src = max(bests, key=lambda p: p.stat().st_mtime) if bests else None
    csv_src  = max(csvs,  key=lambda p: p.stat().st_mtime) if csvs  else None
    last_src = max(lasts, key=lambda p: p.stat().st_mtime) if lasts else None

    if best_src:
        shutil.copy2(best_src, seed_backup_dir / "best.pt")
    if csv_src:
        shutil.copy2(csv_src, seed_backup_dir / "results.csv")
    if last_src:
        shutil.copy2(last_src, seed_backup_dir / "last.pt")

    # Varsa ilgili tüm run klasörünü de yedekle
    for idx, r_dir in enumerate({d.resolve(): d for d in run_dirs if d.exists()}.values()):
        shutil.copytree(r_dir, seed_backup_dir / f"run_snapshot_{idx}", dirs_exist_ok=True)

    best_map50, best_map50_95, epoch_sayisi = None, None, 0
    if (seed_backup_dir / "results.csv").exists():
        df = pd.read_csv(seed_backup_dir / "results.csv")
        epoch_sayisi = len(df)
        c50 = next((c for c in df.columns if "mAP50(B)" in c), None)
        c95 = next((c for c in df.columns if "mAP50-95(B)" in c), None)
        if c50 and len(df) > 0:
            best_map50 = round(float(df[c50].max()), 5)
        if c95 and len(df) > 0:
            best_map50_95 = round(float(df[c95].max()), 5)

    ozet_kayitlar.append({
        "model": "yolo11s",
        "seed": s,
        "epochs": epoch_sayisi,
        "best_pt": (seed_backup_dir / "best.pt").exists(),
        "results_csv": (seed_backup_dir / "results.csv").exists(),
        "last_pt": (seed_backup_dir / "last.pt").exists(),
        "best_mAP50": best_map50,
        "best_mAP50_95": best_map50_95,
        "yedek_klasor": str(seed_backup_dir),
    })

ozet_df = pd.DataFrame(ozet_kayitlar)
zaman_damgasi = datetime.now().strftime("%Y%m%d_%H%M%S")
ozet_csv_path = backup_root / f"yolo11s_3seed_tam_yedek_ozet_{zaman_damgasi}.csv"
ozet_df.to_csv(ozet_csv_path, index=False)

print("=== YOLO11s DRIVE YEDEK KONTROLÜ ===")
print(ozet_df[["seed", "epochs", "best_pt", "results_csv", "last_pt", "best_mAP50", "best_mAP50_95"]].to_string(index=False))
print("\nAna yedek klasörü:", backup_root)
print("Özet CSV kaydedildi:", ozet_csv_path)


# --- Hucre 10 ---
import shutil
from pathlib import Path
import pandas as pd

yedek_dir = Path("/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/YOLO11S_TAM_YEDEK")
out = Path("/content/sadece_not_defteri_4_5_6")

print("Klasör var mı:", yedek_dir.exists())
if yedek_dir.exists():
    tum_dosyalar = sorted(p for p in yedek_dir.rglob("*") if p.is_file())
    print("Toplam dosya sayısı:", len(tum_dosyalar))
    for p in tum_dosyalar[:30]:
        print(" -", p.relative_to(yedek_dir))
    if len(tum_dosyalar) > 30:
        print(f"... ve {len(tum_dosyalar) - 30} dosya daha.")

    # İstersen özet CSV, metrik CSV/PNG ve görselleri ayrı klasörlere kopyala
    for p in tum_dosyalar:
        low = p.name.lower()
        if low.endswith(".csv"):
            hedef = out / "07_siniflandirma_olcutleri_metin" / "yolo11s_yedek" / p.name
            hedef.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, hedef)
        elif low.endswith((".png", ".jpg", ".jpeg")):
            hedef = out / "06_gorseller_ve_grafikler" / "yolo11s_yedek" / p.name
            hedef.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, hedef)
