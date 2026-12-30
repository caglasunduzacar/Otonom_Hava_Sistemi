# Kodlar Klasoru

Drive'da mevcut olan egitim, ince ayar (fine-tuning) ve degerlendirme kosularinin yeniden egitim yapilmadan calistirilmasi ve arsivlenmesi icin hazirlanmis betikler:

- `egitim_yolov8s_3seed.py`: YOLOv8s 42, 123, 777 seed egitim/arsiv betigi.
- `egitim_yolov9s_3seed.py`: YOLOv9s 42, 123, 777 seed egitim/arsiv betigi.
- `egitim_yolo11s_3seed.py`: YOLO11s 42, 123, 777 seed egitim/arsiv betigi.
- `ft_yolov8s_seed123.py`: `yolov8s_seed123` ince ayar (fine-tuning) kosu betigi.
- `test_ve_matris.py`: Mevcut Drive agirliklariyla (`conf=0.25`, `iou=0.50`) test degerlendirmesi ve 3x3 karmasiklik matrisi.
