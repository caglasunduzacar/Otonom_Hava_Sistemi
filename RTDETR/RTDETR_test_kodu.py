# RTDETR TEST VE GRAFİK KODU.


import os                                          # Dosya ve klasör yolları için modül
import gc                                          # Bellek temizliği için çöp toplayıcı modülü
import glob                                        # Görsel dosyalarını listelemek için modül
import yaml                                        # YAML yapılandırma dosyasını okumak için modül
import torch                                       # PyTorch ve GPU bellek yönetimi
import numpy as np                                   # Sayısal dizi ve IoU matris hesaplamaları
import matplotlib.pyplot as plt                    # ROC eğrisi ve karmaşıklık matrisi çizimi
from google.colab import drive                     # Google Drive bağlantı modülü
from ultralytics import RTDETR                     # RT-DETR model sınıfı
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix  # Değerlendirme metrikleri

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # CUDA bellek parçalanmasını azaltır

if not os.path.exists("/content/drive/MyDrive"):   # Drive bağlı değilse bağlar
    drive.mount("/content/drive")                  # Google Drive'ı /content/drive altına bağlar

gc.collect()                                       # RAM temizliği
if torch.cuda.is_available():                      # GPU önbellek temizliği
    torch.cuda.empty_cache()                       # GPU'daki boşaltılabilir önbelleği serbest bırakır

DATASET_ROOT = "/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1"  # Veri seti kök klasörü
ORIG_YAML = "/content/drive/MyDrive/UAV_YOLO_GitHub_Clean/dataset_labels/Uav-Military-Object-Detectio-1_data.yaml"  # Sınıf bilgisi YAML dosyası
FIXED_YAML = "/content/rtdetr_val_eval.yaml"       # Doğrulama yolları güncel geçici YAML dosyası
RUN_DIR = "/content/drive/MyDrive/bitirme_projesi/runs_rtdetr/rtdetr_l_uav_ortak_sartlar"  # Eğitim çıktı klasörü
BEST_PT = os.path.join(RUN_DIR, "weights", "best.pt")  # En iyi ağırlık dosyası
EVAL_DIR = os.path.join(RUN_DIR, "test_eval_outputs")  # Grafik ve rapor kayıt klasörü
os.makedirs(EVAL_DIR, exist_ok=True)               # Çıktı klasörünü oluşturur

eval_split = "val"                                 # Değerlendirilen bölüm adı
img_dir = os.path.join(DATASET_ROOT, "valid/images")  # Doğrulama görüntüleri klasörü
lbl_dir = os.path.join(DATASET_ROOT, "valid/labels")  # Doğrulama etiketleri klasörü

with open(ORIG_YAML, "r", encoding="utf-8") as f:  # YAML'dan sınıf isimlerini okur
    cfg = yaml.safe_load(f)                        # YAML içeriğini Python sözlüğüne çevirir
names_raw = cfg.get("names", {0: "Tehdit", 1: "Dost", 2: "Notr"})  # YAML'daki sınıf adlarını alır
class_names = [names_raw[i] for i in sorted(names_raw.keys())] if isinstance(names_raw, dict) else list(names_raw)  # Sınıf listesini sıralar
num_classes = len(class_names)                     # Sınıf sayısı

cfg["path"] = DATASET_ROOT                         # Veri seti kök dizinini günceller
cfg["train"] = "train/images"                      # Eğitim klasörü yolu
cfg["val"] = "valid/images"                        # Doğrulama klasörü yolu
cfg.pop("test", None)                              # Eksik/etiketsiz test klasörü hatasını önlemek için çıkarır
with open(FIXED_YAML, "w", encoding="utf-8") as f:  # Geçici YAML dosyasını yazar
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)  # Ayarları UTF-8 olarak kaydeder

img_paths = sorted([                               # Değerlendirilecek görsel yolları
    p for p in glob.glob(os.path.join(img_dir, "*.*"))  # Klasördeki tüm dosyaları tarar
    if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))  # Desteklenen görsel uzantılarını filtreler
])

def box_iou_matrix(boxes1, boxes2):                # Gerçek ve tahmin kutuları arası IoU matrisi
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])  # İlk kutuların alanları
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])  # İkinci kutuların alanları
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])  # Kesişim sol-üst köşeleri
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])  # Kesişim sağ-alt köşeleri
    wh = np.clip(rb - lt, 0, None)                 # Kesişim genişlik ve yükseklikleri
    inter = wh[:, :, 0] * wh[:, :, 1]              # Kesişim alanları
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-9)  # IoU matrisini döndürür

model = RTDETR(BEST_PT)                            # Eğitilmiş modeli yükler

with torch.inference_mode():                   # Gradyan hesaplamadan resmi mAP değerlerini hesaplar
    val_results = model.val(                       # Doğrulama seti üzerinden mAP50 ve mAP50-95 ölçer
        data=FIXED_YAML,                           # Güncellenmiş veri seti YAML dosyası
        split="val",                               # Doğrulama bölümü
        imgsz=640,                                 # Girdi çözünürlüğü (640x640)
        batch=8,                                   # VRAM taşmasını önleyen doğrulama yığın boyutu
        workers=2,                                 # Veri yükleme işçi sayısı
        plots=False,                               # Ekstra varsayılan çizimlerle bellek harcamaz
        verbose=False                              # Varsayılan uzun konsol dökümünü kapatır
    )

print("\n=== MAP ÖLÇÜTLERİ (GENEL VE SINIF BAZLI) ===")  # mAP sonuç başlığı
print(f"Genel mAP50    : {val_results.box.map50:.4f}")  # Tüm sınıflar için genel mAP@0.50 değeri
print(f"Genel mAP50-95 : {val_results.box.map:.4f}")    # Tüm sınıflar için genel mAP@0.50:0.95 değeri
for idx_c, cname in enumerate(class_names):         # Her sınıf için ayrı mAP50 ve mAP50-95 yazdırır
    c_map50 = val_results.box.ap50[idx_c] if idx_c < len(val_results.box.ap50) else float("nan")  # Sınıf mAP50
    c_map = val_results.box.ap[idx_c] if idx_c < len(val_results.box.ap) else float("nan")          # Sınıf mAP50-95
    print(f"  {cname:<10} -> mAP50: {c_map50:.4f} | mAP50-95: {c_map:.4f}")  # Sınıf metrik satırı

del val_results                                    # mAP nesnesini silerek VRAM'i boşaltır
gc.collect()                                       # RAM temizliği
if torch.cuda.is_available():                      # GPU önbellek temizliği
    torch.cuda.empty_cache()                       # GPU'daki boşaltılabilir önbelleği serbest bırakır

y_true_cls, y_pred_cls, y_score_mat = [], [], []  # Sonuç listeleri
CHUNK_SIZE = 25                                    # Daha küçük parça boyutuyla VRAM yükünü azaltır

for start in range(0, len(img_paths), CHUNK_SIZE): # Görselleri 25'lik küçük bloklar halinde işler
    chunk_paths = img_paths[start:start + CHUNK_SIZE]  # Mevcut parçadaki görüntü yolları

    with torch.inference_mode():                   # Gradyan hesaplamasını kapatır
        preds_iter = model.predict(                # Akış (stream=True) modunda tek tek sonuç üretir
            source=chunk_paths,                    # Tahmin yapılacak parça görüntüler
            imgsz=640,                             # Girdi çözünürlüğü (640x640)
            batch=1,                               # Tek görüntü yığın boyutu
            conf=0.05,                             # Güven skoru eşiği
            iou=0.50,                              # Kutu çakışma eşiği
            max_det=50,                            # Görsel başına maksimum kutu sayısını sınırlar
            verbose=False,                         # Detaylı konsol çıktısını kapatır
            stream=True                            # Sonuçları akış halinde üretir
        )

        for img_path, res in zip(chunk_paths, preds_iter):  # Parçadaki her görüntüyü sırayla işler
            h, w = res.orig_shape                  # Görüntünün orijinal yükseklik ve genişliği
            base = os.path.splitext(os.path.basename(img_path))[0]  # Uzantısız dosya adı
            lbl_path = os.path.join(lbl_dir, base + ".txt")  # Karşılık gelen etiket dosyası yolu

            gt_boxes, gt_classes = [], []          # Gerçek kutu ve sınıf listeleri
            if os.path.exists(lbl_path):           # Etiket dosyası varsa okur
                with open(lbl_path, "r") as lf:     # Etiket dosyasını açar
                    for line in lf:                # Her etiket satırını okur
                        parts = line.strip().split()  # Değerleri ayırır
                        if len(parts) >= 5:        # Geçerli kutu satırıysa işler
                            c = int(float(parts[0]))  # Sınıf indeksi
                            xc, yc, bw, bh = map(float, parts[1:5])  # Normalize kutu koordinatları
                            gt_boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])  # Piksel xyxy kutusuna çevirir
                            gt_classes.append(c)   # Gerçek sınıfı ekler

            if len(gt_boxes) > 0:                  # Gerçek nesne varsa eşleştirme yapar
                gt_boxes = np.array(gt_boxes, dtype=np.float32)  # Gerçek kutu dizisi
                gt_classes = np.array(gt_classes, dtype=int)   # Gerçek sınıf dizisi

                if res.boxes is not None and len(res.boxes) > 0:  # Tahmin kutusu varsa
                    p_boxes = res.boxes.xyxy.cpu().numpy()  # Tahmin kutuları (xyxy)
                    p_confs = res.boxes.conf.cpu().numpy()  # Tahmin güven skorları
                    p_clss = res.boxes.cls.cpu().numpy().astype(int)  # Tahmin sınıfları
                    ious = box_iou_matrix(gt_boxes, p_boxes)  # IoU matrisi

                    for gi in range(len(gt_boxes)):  # Her gerçek nesne için eşleşme arar
                        scores = np.zeros(num_classes, dtype=np.float32)  # Sınıf skor vektörü
                        matched = np.where(ious[gi] >= 0.50)[0]  # IoU >= 0.50 eşleşmeleri
                        if len(matched) > 0:       # Eşleşen tahmin varsa
                            best_idx = matched[np.argmax(p_confs[matched])]  # En yüksek güvenli eşleşme
                            pred_c = p_clss[best_idx]  # Tahmin edilen sınıf
                            pred_conf = p_confs[best_idx]  # Tahmin güven skoru
                            rem = (1.0 - pred_conf) / max(num_classes - 1, 1)  # Kalan skoru paylaştırır
                            scores[:] = rem        # Diğer sınıflara atar
                            scores[pred_c] = pred_conf  # Tahmin edilen sınıfa güveni yazar
                            y_pred_cls.append(pred_c)  # Tahmin sınıfını kaydeder
                        else:                      # Eşleşme yoksa -1 atar
                            y_pred_cls.append(-1)
                        y_true_cls.append(gt_classes[gi])  # Gerçek sınıfı kaydeder
                        y_score_mat.append(scores)  # Skor satırını ekler
                else:                              # Tahmin kutusu yoksa tüm nesneleri -1 sayar
                    for gi in range(len(gt_boxes)):
                        y_true_cls.append(gt_classes[gi])
                        y_pred_cls.append(-1)
                        y_score_mat.append(np.zeros(num_classes, dtype=np.float32))

            del res                                # Her görselden sonra sonuç nesnesini temizler

    gc.collect()                                   # RAM temizliği
    if torch.cuda.is_available():                  # GPU önbellek temizliği
        torch.cuda.empty_cache()                   # GPU önbelleğini boşaltır

y_true_cls = np.array(y_true_cls)                  # Gerçek sınıf dizisi
y_pred_cls = np.array(y_pred_cls)                  # Tahmin sınıf dizisi
y_score_mat = np.array(y_score_mat)                # Skor matrisi

if len(y_true_cls) > 0:                             # ROC eğrisi çizimi ve kaydı
    plt.figure(figsize=(8, 6))                     # ROC figürü oluşturur
    for i, cname in enumerate(class_names):         # Her sınıf için ROC eğrisi hesaplar
        y_bin = (y_true_cls == i).astype(int)       # İkili sınıf etiketi
        if np.sum(y_bin) > 0 and np.sum(y_bin) < len(y_bin):  # Geçerli sınıf dağılımı varsa
            fpr, tpr, _ = roc_curve(y_bin, y_score_mat[:, i])  # FPR ve TPR değerleri
            roc_auc = auc(fpr, tpr)                # AUC alanı
            plt.plot(fpr, tpr, lw=2, label=f"{cname} (AUC = {roc_auc:.4f})")  # Sınıf eğrisini çizer

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Rastgele Sınıflandırıcı (AUC = 0.50)")  # Referans çizgisi
    plt.xlim([0.0, 1.0])                           # X ekseni sınırı
    plt.ylim([0.0, 1.05])                          # Y ekseni sınırı
    plt.xlabel("False Positive Rate (Yanlış Pozitif Oranı)")  # X ekseni başlığı
    plt.ylabel("True Positive Rate (Doğru Pozitif Oranı)")    # Y ekseni başlığı
    plt.title(f"RT-DETR-L Çok Sınıflı ROC Eğrisi ({eval_split})")  # Grafik başlığı
    plt.legend(loc="lower right")                  # Lejant konumu
    plt.grid(True, alpha=0.3)                      # Izgara çizgileri
    plt.savefig(os.path.join(EVAL_DIR, "roc_curve_rtdetr_l.png"), dpi=300, bbox_inches="tight")  # ROC grafiğini kaydeder
    plt.show()                                     # ROC grafiğini gösterir

valid_mask = y_pred_cls != -1                      # Sınıflandırma raporu ve karmaşıklık matrisleri
if np.sum(valid_mask) > 0:                         # Eşleşen örnek varsa
    print("\n=== EŞLEŞEN NESNELER İÇİN SINIFLANDIRMA RAPORU ===")  # Rapor başlığı
    print(classification_report(y_true_cls[valid_mask], y_pred_cls[valid_mask], target_names=class_names, digits=4, zero_division=0))  # Sınıflandırma metriklerini yazdırır

    cm = confusion_matrix(y_true_cls[valid_mask], y_pred_cls[valid_mask], labels=list(range(num_classes)))  # Sayısal karmaşıklık matrisi
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)  # Normalize karmaşıklık matrisi

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))  # Yan yana iki grafik alanı
    for ax, mat, title, fmt in [                   # Sayısal ve normalize matrisleri çizer
        (axes[0], cm, "Karmaşıklık Matrisi (Sayısal)", "d"),
        (axes[1], cm_norm, "Karmaşıklık Matrisi (Normalize)", ".2f"),
    ]:
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")  # Matrisi çizer
        ax.set_title(title)                        # Alt grafik başlığı
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)  # Renk skalası
        tick_marks = np.arange(num_classes)        # Eksen işaretleri
        ax.set_xticks(tick_marks)                  # Yatay eksen işaretleri
        ax.set_yticks(tick_marks)                  # Dikey eksen işaretleri
        ax.set_xticklabels(class_names)            # Yatay sınıf etiketleri
        ax.set_yticklabels(class_names)            # Dikey sınıf etiketleri
        ax.set_xlabel("Tahmin Edilen Sınıf")        # X ekseni adı
        ax.set_ylabel("Gerçek Sınıf")              # Y ekseni adı
        for r_i in range(num_classes):             # Satır döngüsü
            for c_i in range(num_classes):         # Sütun döngüsü
                ax.text(c_i, r_i, format(mat[r_i, c_i], fmt), ha="center", va="center",  # Hücre değerini yazar
                        color="white" if mat[r_i, c_i] > mat.max() / 2 else "black")  # Yazı kontrastı

    plt.tight_layout()                             # Kenar boşluklarını ayarlar
    plt.savefig(os.path.join(EVAL_DIR, "confusion_matrix_custom.png"), dpi=300, bbox_inches="tight")  # Matris görselini kaydeder
    plt.show()                                     # Matris görselini gösterir

print(f"\nGrafikler kaydedildi: {EVAL_DIR}")        # Çıktı klasörünü yazdırır
