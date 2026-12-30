# Otonom Hava Sistemi — Sabit_Split_UAV Çok Tohumlu Değerlendirme

Bu depo, **Otonom Sistemlerde Nesne Tabanlı Tehdit Algılama ve Durumsal Farkındalık** bitirme projesi kapsamında, yalnızca **`Sabit_Split_UAV`** veri bölünmesi üzerinde çalıştırılan **YOLOv8s**, **YOLOv9s** ve **YOLO11s** modellerinin çok tohumlu (`seed 42`, `123`, `777`) eğitim/test kodlarını, karışıklık matrislerini ve ROC eğrilerini içerir.

## Kapsam ve Sınırlar
* **Modeller:** `YOLOv8s`, `YOLOv9s`, `YOLO11s`
* **Tohumlar (Seeds):** `42`, `123`, `777`
* **Sınıf Şeması:** `0: Tehdit`, `1: Nötr`, `2: Dost`
* **Veri Bölünmesi:** `Sabit_Split_UAV` (`fixed_data.yaml`; 1.705 eğitim, 956 doğrulama, 238 izole test görüntüsü)
* Ablasyon:`YOLOv8s seed123` için, 1. hsv=0 , 2.mozaic=0
* **Dışarıda Bırakılanlar:** Eski hava durumu/augmentasyon deneyleri (sis, yağmur vb.), `YOLOv8n`, `RT-DETR`, `ince_ayar` kopyaları ve büyük ağırlık dosyaları (`.pt`, `.onnx`, arşivler)

## Depo Yapısı
```text
Otonom_Hava_Sistemi/
├── README.md
├── .gitignore
├── kodlar/
│   ├── egitim/
│   └── test_ve_roc/
└── sonuclar/
    ├── yolov8s/
    │   ├── seed42/
    │   ├── seed123/
    │   └── seed777/
    ├── yolov9s/
    │   ├── seed42/
    │   ├── seed123/
    │   └── seed777/
    └── yolo11s/
        ├── seed42/
        ├── seed123/
        └── seed777/
