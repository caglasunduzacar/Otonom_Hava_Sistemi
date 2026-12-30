# Veri Artırımı Ablasyon Çalışması (YOLOv8s, Seed=123, Ultralytics v8.4.239)

Bu klasör, `Sabit_Split_UAV` veri seti (`valid`: 956 görüntü, 1.480 nesne) üzerinde `YOLOv8s` (`seed=123`, `Ultralytics 8.4.239`) modeliyle gerçekleştirilen veri artırımı ablasyon deneylerinin ağırlıklarını (`weights/best.pt`), eğitim günlüklerini (`results.csv`) ve doğrulama grafiklerini içerir.

## Doğrulama (`valid`) Kümesi Özeti

| Deney | Açıklama | En İyi Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `yolov8s_seed123_no_hsv` | HSV Kapalı (`hsv_h=0, hsv_s=0, hsv_v=0`) | 89 | 0.854 | 0.812 | 0.856 | 0.580 |
| `yolov8s_seed123_no_mosaic` | Mosaic Kapalı (`mosaic=0.0, close_mosaic=0`) | 61 | 0.871 | 0.791 | 0.845 | 0.551 |
