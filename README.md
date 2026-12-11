# Otonom Hava Sistemi — İHA Görüntülerinde Nesne Tespiti ve Durumsal Farkındalık

Bu depo; proje kapsamındaki **7 temel modelin** mevcut eğitim kayıtlarını (`results.csv`, `results.png`, `args.yaml`), güncel test grafiklerini ve karışıklık matrislerini, aynı görsel üzerindeki karşılaştırmalı tespit/risk çıktılarını ve kural tabanlı durumsal farkındalık modülünü içerir.

## Klasör Yapısı
- `egitim_ve_test/<model_adi>/egitim/`: Her modelin eğitim parametreleri (`args.yaml`), epoch metrikleri (`results.csv`) ve eğitim eğrileri (`results.png`)
- `egitim_ve_test/<model_adi>/test_grafikleri/`: Güncel test kümesi (402 görüntü) karışıklık matrisleri, PR ve F1 eğrileri
- `ornek_gorsel_ciktilari/`: Aynı test görselleri üzerinde modellerin tespit ve durumsal farkındalık çıktıları
- `olcutler_ve_tablolar/`: Valid/test karşılaştırma, eşik doğrulama, TTA ve ablasyon tabloları
- `kodlar/durumsal_farkindalik_motoru.py`: Kural tabanlı tehdit/risk değerlendirme modülü
- `modeller/MODEL_REFERANSLARI.md`: 7 modelin Google Drive `best.pt` konumları

## Seçili 7 Modelin Test Sonuçları (`imgsz=640`, `402` Test Görüntüsü)
| Model | Mimari | Test mAP@0.50 | Test mAP@0.50:0.95 | Tepe F1 | Hız (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `yolov8n_sis_yagmur` | YOLOv8n | 0.8682 | 0.5621 | 0.8336 | 3.92 |
| `yolo11s_ft_sis_yagmur` | YOLO11s | 0.8661 | 0.5532 | 0.8457 | 8.90 |
| `yolov8s_ortak_sis_yagmur` | YOLOv8s | 0.8631 | 0.5483 | 0.8445 | 8.90 |
| `yolov8n_clahe_unsharp` | YOLOv8n | 0.8592 | 0.5533 | 0.8307 | 4.24 |
| `yolo11s_ortak_sis_yagmur` | YOLO11s | 0.8586 | 0.5477 | 0.8285 | 8.76 |
| `yolov8n_ortak_sis_yagmur` | YOLOv8n | 0.8515 | 0.5642 | 0.8418 | 3.99 |
| `rtdetr_l_dengeli_35ep` | RT-DETR-L | 0.8169 | 0.5696 | 0.8113 | 34.28 |

## Genel Karşılaştırma Grafiği
![Tüm Modeller Karşılaştırma](grafikler/genel/Tum_Modeller_Karsilastirma_Grafigi.png)
