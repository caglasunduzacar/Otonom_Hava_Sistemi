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
    drive.mount("/content/drive")

gc.collect()                                       # RAM temizliği
if torch.cuda.is_available():                      # GPU önbellek temizliği
    torch.cuda.empty_cache()

DATASET_ROOT = "/content/drive/MyDrive/UAV_YOLO_Project/Uav-Military-Object-Detectio-1"  # Veri seti kök klasörü
ORIG_YAML = "/content/drive/MyDrive/UAV_YOLO_GitHub_Clean/dataset_labels/Uav-Military-Object-Detectio-1_data.yaml"  # Sınıf bilgisi YAML dosyası
RUN_DIR = "/content/drive/MyDrive/bitirme_projesi/runs_rtdetr/rtdetr_l_uav_ortak_sartlar"  # Eğitim çıktı klasörü
BEST_PT = os.path.join(RUN_DIR, "weights", "best.pt")  # En iyi ağırlık dosyası
EVAL_DIR = os.path.join(RUN_DIR, "test_eval_outputs")  # Grafik ve rapor kayıt klasörü
os.makedirs(EVAL_DIR, exist_ok=True)               # Çıktı klasörünü oluşturur

eval_split = "val"                                 # Değerlendirilen bölüm adı
img_dir = os.path.join(DATASET_ROOT, "valid/images")  # Doğrulama görüntüleri klasörü
lbl_dir = os.path.join(DATASET_ROOT, "valid/labels")  # Doğrulama etiketleri klasörü

with open(ORIG_YAML, "r", encoding="utf-8") as f:  # YAML'dan sınıf isimlerini okur
    cfg = yaml.safe_load(f)
names_raw = cfg.get("names", {0: "Tehdit", 1: "Dost", 2: "Notr"})
class_names = [names_raw[i] for i in sorted(names_raw.keys())] if isinstance(names_raw, dict) else list(names_raw)
num_classes = len(class_names)                     # Sınıf sayısı

img_paths = sorted([                               # Değerlendirilecek görsel yolları
    p for p in glob.glob(os.path.join(img_dir, "*.*"))
    if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
])

def box_iou_matrix(boxes1, boxes2):                # Gerçek ve tahmin kutuları arası IoU matrisi
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-9)

model = RTDETR(BEST_PT)                            # Eğitilmiş modeli yükler

y_true_cls, y_pred_cls, y_score_mat = [], [], []  # Sonuç listeleri
CHUNK_SIZE = 25                                    # Daha küçük parça boyutuyla VRAM yükünü azaltır

for start in range(0, len(img_paths), CHUNK_SIZE): # Görselleri 25'lik küçük bloklar halinde işler
    chunk_paths = img_paths[start:start + CHUNK_SIZE]

    with torch.inference_mode():                   # Gradyan hesaplamasını kapatır
        preds_iter = model.predict(                # Akış (stream=True) modunda tek tek sonuç üretir
            source=chunk_paths,
            imgsz=640,
            batch=1,
            conf=0.05,
            iou=0.50,
            max_det=50,                            # Görsel başına maksimum kutu sayısını sınırlar
            verbose=False,
            stream=True
        )

        for img_path, res in zip(chunk_paths, preds_iter):  # Parçadaki her görüntüyü sırayla işler
            h, w = res.orig_shape
            base = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, base + ".txt")

            gt_boxes, gt_classes = [], []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            c = int(float(parts[0]))
                            xc, yc, bw, bh = map(float, parts[1:5])
                            gt_boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                            gt_classes.append(c)

            if len(gt_boxes) > 0:
                gt_boxes = np.array(gt_boxes, dtype=np.float32)
                gt_classes = np.array(gt_classes, dtype=int)

                if res.boxes is not None and len(res.boxes) > 0:
                    p_boxes = res.boxes.xyxy.cpu().numpy()
                    p_confs = res.boxes.conf.cpu().numpy()
                    p_clss = res.boxes.cls.cpu().numpy().astype(int)
                    ious = box_iou_matrix(gt_boxes, p_boxes)

                    for gi in range(len(gt_boxes)):
                        scores = np.zeros(num_classes, dtype=np.float32)
                        matched = np.where(ious[gi] >= 0.50)[0]
                        if len(matched) > 0:
                            best_idx = matched[np.argmax(p_confs[matched])]
                            pred_c = p_clss[best_idx]
                            pred_conf = p_confs[best_idx]
                            rem = (1.0 - pred_conf) / max(num_classes - 1, 1)
                            scores[:] = rem
                            scores[pred_c] = pred_conf
                            y_pred_cls.append(pred_c)
                        else:
                            y_pred_cls.append(-1)
                        y_true_cls.append(gt_classes[gi])
                        y_score_mat.append(scores)
                else:
                    for gi in range(len(gt_boxes)):
                        y_true_cls.append(gt_classes[gi])
                        y_pred_cls.append(-1)
                        y_score_mat.append(np.zeros(num_classes, dtype=np.float32))

            del res                                # Her görselden sonra sonuç nesnesini temizler

    gc.collect()                                   # RAM temizliği
    if torch.cuda.is_available():                  # GPU önbellek temizliği
        torch.cuda.empty_cache()

y_true_cls = np.array(y_true_cls)
y_pred_cls = np.array(y_pred_cls)
y_score_mat = np.array(y_score_mat)

if len(y_true_cls) > 0:                             # ROC eğrisi çizimi ve kaydı
    plt.figure(figsize=(8, 6))
    for i, cname in enumerate(class_names):
        y_bin = (y_true_cls == i).astype(int)
        if np.sum(y_bin) > 0 and np.sum(y_bin) < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, y_score_mat[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f"{cname} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Rastgele Sınıflandırıcı (AUC = 0.50)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (Yanlış Pozitif Oranı)")
    plt.ylabel("True Positive Rate (Doğru Pozitif Oranı)")
    plt.title(f"RT-DETR-L Çok Sınıflı ROC Eğrisi ({eval_split})")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(EVAL_DIR, "roc_curve_rtdetr_l.png"), dpi=300, bbox_inches="tight")
    plt.show()

valid_mask = y_pred_cls != -1                      # Sınıflandırma raporu ve karmaşıklık matrisleri
if np.sum(valid_mask) > 0:
    print("\n=== EŞLEŞEN NESNELER İÇİN SINIFLANDIRMA RAPORU ===")
    print(classification_report(y_true_cls[valid_mask], y_pred_cls[valid_mask], target_names=class_names, digits=4, zero_division=0))

    cm = confusion_matrix(y_true_cls[valid_mask], y_pred_cls[valid_mask], labels=list(range(num_classes)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mat, title, fmt in [
        (axes[0], cm, "Karmaşıklık Matrisi (Sayısal)", "d"),
        (axes[1], cm_norm, "Karmaşıklık Matrisi (Normalize)", ".2f"),
    ]:
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        tick_marks = np.arange(num_classes)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")
        for r_i in range(num_classes):
            for c_i in range(num_classes):
                ax.text(c_i, r_i, format(mat[r_i, c_i], fmt), ha="center", va="center",
                        color="white" if mat[r_i, c_i] > mat.max() / 2 else "black")

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "confusion_matrix_custom.png"), dpi=300, bbox_inches="tight")
    plt.show()

print(f"\nGrafikler kaydedildi: {EVAL_DIR}")
