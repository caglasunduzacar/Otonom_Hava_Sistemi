# RTDETR VE KARŞIALŞTIRMALI YOLO EĞİTİMİ AYNI ŞARTLRDA EĞİTİLMİŞTİR.


import os                                          # Klasör ve dosya varlığını kontrol etmek için modül
import yaml                                        # YAML veri seti yapılandırma dosyasını okumak/yazmak için modül
from ultralytics import RTDETR                     # RT-DETR nesne tespiti model sınıfını içe aktarma

ORIG_YAML = "/content/drive/MyDrive/UAV_YOLO_GitHub_Clean/dataset_labels/Uav-Military-Object-Detectio-1_data.yaml"  # Orijinal sınıf ve veri seti YAML dosyası yolu
DATASET_ROOT = "/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1"                        # Ana veri seti klasör yolu
FIXED_YAML = "/content/rtdetr_preprocessed.yaml"                                                               # Güncellenmiş yollarla oluşturulacak geçici YAML dosyası

PROJECT_SAVE_DIR = "/content/drive/MyDrive/bitirme_projesi/runs_rtdetr"  # Eğitim çıktılarının ve ağırlıkların kaydedileceği ana klasör
RUN_NAME = "rtdetr_l_uav_ortak_sartlar"                                  # Bu eğitim çalıştırmasına verilecek alt klasör adı

with open(ORIG_YAML, "r", encoding="utf-8") as f:  # Orijinal YAML dosyasını UTF-8 ile okuma modunda açma
    cfg = yaml.safe_load(f)                        # YAML içeriğini Python sözlüğüne (dict) çevirme

cfg["path"] = DATASET_ROOT                         # Veri seti ana kök yolunu tanımlama
cfg["train"] = "train/images"                      # Eğitim görüntüleri alt klasörünü belirtme
cfg["val"] = "valid/images"                        # Doğrulama görüntüleri alt klasörünü belirtme

if os.path.exists(os.path.join(DATASET_ROOT, "test_synthetic/images")):  # Sentetik test görüntü klasörü varsa kontrol etme
    cfg["test"] = "test_synthetic/images"                                 # YAML içine test görsel yolunu ekleme

with open(FIXED_YAML, "w", encoding="utf-8") as f:                        # Düzenlenmiş YAML dosyasını yazma modunda açma
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)           # Güncel ayarları Türkçe karakter bozulmadan kaydetme

print("Train var mı?:", os.path.exists(os.path.join(DATASET_ROOT, cfg["train"])))  # Eğitim görsel klasörünün varlığını yazdırma
print("Val var mı?:", os.path.exists(os.path.join(DATASET_ROOT, cfg["val"])))      # Doğrulama görsel klasörünün varlığını yazdırma

model = RTDETR("rtdetr-l.pt")                      # Hazır RT-DETR-L ağırlıklarıyla modeli başlatma

train_results = model.train(
    data=FIXED_YAML,
    epochs=60,
    patience=15,       # İyileşme durduğunda erken durur ve en iyi ağırlığı (best.pt) korur
    imgsz=640,         # Veri yüklemeyi hızlandırmak için paralel işçi sayısı
    batch=16,          # Bellek taşmasını önleyen ortak yığın boyutu
    workers=2,         # Veri yüklemeyi hızlandırmak için paralel işçi sayısı
    cache=False,       # RAM şişmesini önler 
    amp=True,          # FP16 karma hassasiyet
    seed=42,           # Adil karşılaştırma için sabit tohum
    cos_lr=True,       # Yumuşak öğrenme oranı düşüşü
    close_mosaic=10,   # Son 10 epoch'ta mozaik kapatılarak kutu sınırları netleştirilir
     # Sis ve Yağmur Dayanıklılığı İçin Dengeli Augmentasyonlar
    hsv_h=0.015,       # Renk tonunda hafif kaydırma
    hsv_s=0.70,        # Sis / atmosferik doygunluk & kontrast değişimi
    hsv_v=0.45,        # Yağmur / bulutlu-düşük ışık parlaklık değişimi
    scale=0.55,        # Farklı irtifa ve mesafe ölçekleri
    degrees=5.0,       # +/- 5 derece hafif döndürme
    translate=0.10,    # Görüntüyü yatay/dikey %10 kaydırma
    perspective=0.0,   # Perspektif bozulma kapalı
    fliplr=0.5,        # %50 olasılıkla yatay çevirme
    mosaic=1.0,        # 4 görüntüyü birleştirerek bağlam çeşitliliği sağlama
    copy_paste=0.15,   # Az örnekli Dost sınıfının yakalanmasını destekler
    project=PROJECT_SAVE_DIR,
    name=RUN_NAME,
    exist_ok=True
)
