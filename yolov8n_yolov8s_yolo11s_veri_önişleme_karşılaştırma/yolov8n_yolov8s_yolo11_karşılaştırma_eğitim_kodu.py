# aynı şartlar altında yolov8n,yolov8s,yolov11s eğitim kodu.


!pip install -q ultralytics

import os                                          # Dosya/klasör kontrolü ve yol işlemleri için modül
import gc                                          # Kullanılmayan bellek nesnelerini temizlemek için çöp toplayıcı
import shutil                                      # Dosya/dizin kopyalama ve taşıma işlemleri için modül
import torch                                       # PyTorch derin öğrenme ve GPU kontrol kütüphanesi
from google.colab import drive                     # Colab oturumuna Google Drive bağlama aracı
from ultralytics import YOLO                       # Ultralytics YOLO model sınıfını içe aktarma

# 0. Bellek Temizliği
gc.collect()                                       # Python tarafındaki gereksiz nesneleri bellekten temizler
if torch.cuda.is_available():                      # Kullanılabilir bir NVIDIA GPU (CUDA) varsa kontrol eder
    torch.cuda.empty_cache()                       # GPU önbelleğindeki boşaltılabilir belleği serbest bırakır

# 1. Google Drive Bağlantısı
if not os.path.exists('/content/drive/MyDrive'):   # Drive daha önce bağlanmamışsa kontrol eder
    drive.mount('/content/drive')                  # Google Drive'ı /content/drive altına bağlar

DATA_YAML = '/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1/data.yaml'  # Ön işlenmiş veri seti YAML dosyası yolu
DRIVE_TRAIN_OUT = '/content/drive/MyDrive/UAV_YOLO_Project/Ortak_Egitimler_OnIslem_SisYagmur'  # Eğitim çıktılarının yedekleneceği Drive klasörü
os.makedirs(DRIVE_TRAIN_OUT, exist_ok=True)        # Hedef klasör yoksa oluşturur, varsa hata vermez

if not os.path.exists(DATA_YAML):                  # data.yaml dosyası bulunamazsa kontrol eder
    raise FileNotFoundError(f"❌ data.yaml bulunamadı: {DATA_YAML}")  # Dosya eksikse net hata mesajıyla durdurur

print(f"✅ Ön işlenmiş veri seti kullanılıyor: {DATA_YAML}")  # Kullanılan YAML yolunu ekrana yazdırır
print("ℹ️ Bu adımda yalnızca eğitim ve Drive yedeklemesi yapılacak; test ve grafikler sonraki adıma bırakıldı.")  # Adımın kapsamını bildirir

# 2. Üç Model İçin Birebir Aynı Eğitim Koşulları (Normal + Sis/Yağmur Uyumlu, Erken Durdurmalı)
COMMON_TRAIN_ARGS = dict(
    data=DATA_YAML,
    epochs=60,
    patience=15,        # İyileşme durduğunda erken durur ve en iyi ağırlığı (best.pt) korur
    imgsz=640,          # Veri yüklemeyi hızlandırmak için paralel işçi sayısı
    batch=16,           # Üç modelde de bellek taşmasını önleyen ortak yığın boyutu
    workers=2,          # Veri yüklemeyi hızlandırmak için paralel işçi sayısı
    cache=False,        # RAM şişmesini önler
    amp=True,           # FP16 karma hassasiyet
    seed=42,            # Adil karşılaştırma için sabit tohum
    cos_lr=True,        # Yumuşak öğrenme oranı düşüşü
    close_mosaic=10,    # Son 10 epoch'ta mozaik kapatılarak kutu sınırları netleştirilir
    # Sis ve Yağmur Dayanıklılığı İçin Dengeli Augmentasyonlar
    hsv_h=0.015,        # Renk tonunda hafif kaydırma
    hsv_s=0.70,         # Sis / atmosferik doygunluk & kontrast değişimi
    hsv_v=0.45,         # Yağmur / bulutlu-düşük ışık parlaklık değişimi
    scale=0.55,         # Farklı irtifa ve mesafe ölçekleri
    degrees=5.0,        # +/- 5 derece hafif döndürme
    translate=0.10,     # Görüntüyü yatay/dikey %10 kaydırma
    perspective=0.0,    # Perspektif bozulma kapalı
    fliplr=0.5,         # %50 olasılıkla yatay çevirme
    mosaic=1.0,         # 4 görüntüyü birleştirerek bağlam çeşitliliği sağlama
    copy_paste=0.15     # Az örnekli Dost sınıfının yakalanmasını destekler
)

MODELS = {                                                                   # Eğitilecek modellerin görünen adı ve ağırlık dosyası eşleşmesi
    'YOLOv8n': 'yolov8n.pt',                                                 # Hafif/hızlı YOLOv8 nano ön eğitimli ağırlık dosyası
    'YOLOv8s': 'yolov8s.pt',                                                 # Orta boy YOLOv8 small ön eğitimli ağırlık dosyası
    'YOLO11s': 'yolo11s.pt'                                                  # YOLO11 small ön eğitimli ağırlık dosyası
}

# 3. Sadece Eğitim + Her Model Sonrası Anında Drive Yedekleme
for label, weight_name in MODELS.items():                                   # Sözlükteki her model etiketi ve ağırlık adı için döngü başlatır
    run_name = f"ortak_{label.lower()}_onislem_sis_yagmur"                   # Modele özel eğitim çalıştırma klasörü adını oluşturur
    print(f"\n{'='*65}")                                                    # Okunabilirlik için üst ayırıcı çizgi yazdırır
    print(f"🚀 {label} Eğitimi Başlıyor ({weight_name})...")                 # Hangi modelin hangi ağırlıkla eğitime başladığını bildirir
    print(f"{'='*65}")                                                      # Ayırıcı çizgiyi kapatır

    model = YOLO(weight_name)                                                # Seçilen ön eğitimli ağırlıkla YOLO modelini yükler
    model.train(name=run_name, **COMMON_TRAIN_ARGS)                          # Ortak parametrelerle model eğitimini çalıştırır

    src_dir = f"/content/runs/detect/{run_name}"                             # Ultralytics'in yerel olarak ürettiği çıktı klasörü yolu
    dst_dir = os.path.join(DRIVE_TRAIN_OUT, run_name)                        # Eğitim klasörünün yedekleneceği Drive hedef yolu
    if os.path.exists(src_dir):                                              # Yerel çıktı klasörü mevcutsa kontrol eder
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)                # Tüm eğitim çıktılarını ve ağırlıkları Drive'a kopyalar
        print(f"✅ {label} eğitim klasörü Drive'a yedeKlendi: {dst_dir}")      # Yedeklemenin tamamlandığını ekrana yazdırır

    gc.collect()                                                             # Kullanılmayan Python nesnelerini bellekten temizler
    if torch.cuda.is_available():                                            # CUDA destekli GPU varsa kontrol eder
        torch.cuda.empty_cache()                                             # GPU önbelleğindeki boşaltılabilir alanı serbest bırakır

print("\n🎉 Üç modelin eğitimi ve Drive yedeklemesi tamamlandı. Test ve grafik adımına geçebiliriz.")  # Tüm döngünün bittiğini bildirir
