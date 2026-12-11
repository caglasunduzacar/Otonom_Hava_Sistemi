# Otonom Hava Sistemi — İHA Görüntülerinde Nesne Tespiti ve Durumsal Farkındalık

Bu depo; proje kapsamındaki **7 temel modelin** eğitim/test aşamaları, sınıflandırma ölçütleri, grafikleri ve kural tabanlı durumsal farkındalık modülünü içerir.

## Veri Bölünmesi
- **Sınıflar:** `Tehdit` (`drone`, `tank`), `Dost` (`soldier`), `Nötr` (`people`)
- **Train:** 1.705 görüntü (3.814 nesne)
- **Valid:** 1.194 görüntü (1.857 nesne)
- **Test:** 402 görüntü (633 nesne; 58 Dost)
- **Test Synthetic:** 794 etiketsiz görüntü (yalnızca nitel görsel gözlem)

## Aşamalar ve Sınıflandırma Ölçütleri
1. **Temel ve Zorlu Hava Eğitimleri:** Hafif sis/yağmur ve CLAHE + Unsharp ön işleme modelleri.
2. **İnce Ayar ve Ortak Eğitim:** YOLOv8n, YOLOv8s ve YOLO11s modellerinde ortak veri + sis/yağmur eğitimleri.
3. **Transformer Karşılaştırması:** RT-DETR-L (`rtdetr_l_dengeli_35ep`) ile CNN modellerinin karşılaştırılması.
4. **Ölçüt ve Eşik Değerlendirmesi:** `conf=0.001` (mAP@0.50, mAP@0.50:0.95), tepe F1 ve `conf=0.25` karışıklık matrisi ölçümleri.
5. **Durumsal Farkındalık:** `kodlar/durumsal_farkindalik_motoru.py` ile `DUSUK`, `ORTA`, `YUKSEK`, `KRITIK` risk seviyeleri.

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
