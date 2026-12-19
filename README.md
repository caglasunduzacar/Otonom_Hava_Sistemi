# Otonom Sistemlerde Nesne Tabanlı Tehdit Algılama ve Durumsal Farkındalık

Üç sınıflı (`0: Tehdit`, `1: Notr`, `2: Dost`) İHA nesne algılama ve 3 seviyeli durumsal farkındalık (HUD: `Yuksek`, `Orta`, `Dusuk`) deney arşivi.

## Deney Protokolü
- **Veri Ayrımı:** Sabit split (`1.705 train / 956 valid / 238 test`, `imgsz = 640`)
- **Standart Değerlendirme:** `conf = 0.25`, `IoU = 0.50`
- **Çoklu Tohum Karşılaştırması:** `YOLOv8s`, `YOLOv9s` ve `YOLO11s` (`seed = 42, 123, 777`)
- **Not:** Görüntü düzeyi ROC/AUC (`conf >= 0.01`) ek analizdir; ana kanıt izole `test_split` metrikleri ve karışıklık matrisleridir. `.pt` ağırlıkları ve `.mp4` videoları repoya dahil edilmemiştir.

## Klasör Yapısı
- `scripts/` — Eğitim, hiperparametre kanıtı, mimari seçim/FT karşılaştırması, test/ROC/matris ve HUD betikleri
- `results/01_yolov8s_multiseed/` — YOLOv8s (seed 42, 123, 777) eğitim ve doğrulama çıktıları
- `results/02_yolov9s_multiseed/` — YOLOv9s (seed 42, 123, 777) eğitim ve doğrulama çıktıları
- `results/03_yolo11s_multiseed/` — YOLO11s (seed 42, 123, 777) eğitim ve doğrulama çıktıları
- `results/04_hiperparametre_kaniti/` — Tüm modellerin aynı hiperparametrelerle eğitildiğinin kanıt tablosu
- `results/05_yolov8s_secim_ve_ft_karsilastirma/` — YOLOv8s seçim gerekçesi ve fine-tuning sonrası mAP düşüş kanıtı
- `results/06_yolov8s_en_iyi_roc_matris/` — En iyi YOLOv8s izole test sonuçları, karışıklık matrisleri, ROC eğrisi ve örnek tespitler
- `results/07_durumsal_farkindalik_hud/` — Son 3 seviyeli HUD risk çıktıları, özet JSON ve örnek HUD görselleri
