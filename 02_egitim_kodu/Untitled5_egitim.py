# Untitled5.ipynb - EGITIM KODU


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
