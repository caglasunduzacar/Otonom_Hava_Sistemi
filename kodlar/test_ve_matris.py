import csv
from pathlib import Path
from ultralytics import YOLO

WEIGHTS = {
    "yolov8s_seed42": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov8s_seed42/best.pt",
    "yolov8s_seed123": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov8s_seed123/best.pt",
    "yolov8s_seed777": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov8s_seed777/best.pt",
    "yolov9s_seed42": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov9s_seed42/best.pt",
    "yolov9s_seed123": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov9s_seed123/best.pt",
    "yolov9s_seed777": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolov9s_seed777/best.pt",
    "yolo11s_seed42": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolo11s_seed42/best.pt",
    "yolo11s_seed123": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolo11s_seed123/best.pt",
    "yolo11s_seed777": "/content/drive/MyDrive/Yeni_Proje_UAV_YOLO_3Seed/yolo11s_seed777/best.pt",
}
SPLITS = {
    "valid": "/content/Sabit_Split_UAV/valid/images",
    "test": "/content/Sabit_Split_UAV/test_split/images",
}
CLASS_NAMES = ["Tehdit", "Notr", "Dost"]
CONF, IOU, NC = 0.25, 0.50, 3
OUT_CSV = Path("/content/drive/MyDrive/matris_sonuclari.csv")
CM_CSV = Path("/content/drive/MyDrive/karisiklik_matrisi_3x3.csv")

def iou_box(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def match_and_matrix(gt, pred):
    pairs = sorted(((iou_box(g[1], p[1]), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    ug, up = set(), set()
    tp = [0] * NC
    cm = [[0] * NC for _ in range(NC)]
    for v, i, j in pairs:
        if v < IOU or i in ug or j in up:
            continue
        ug.add(i); up.add(j)
        gc, pc = gt[i][0], pred[j][0]
        if 0 <= gc < NC and 0 <= pc < NC:
            cm[gc][pc] += 1
            if gc == pc:
                tp[gc] += 1
    return tp, cm

def evaluate(model, folder):
    img_dir = Path(folder)
    lbl_dir = img_dir.parent / "labels"
    TP, NG, NP = [0] * NC, [0] * NC, [0] * NC
    total_cm = [[0] * NC for _ in range(NC)]
    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img in images:
        r = model.predict(str(img), conf=CONF, iou=IOU, imgsz=640, verbose=False)[0]
        H, W = r.orig_shape
        lab = lbl_dir / f"{img.stem}.txt"
        gt = []
        if lab.exists():
            for line in lab.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    c, x, y, w, h = map(float, parts[:5])
                    ci = int(c)
                    if 0 <= ci < NC:
                        gt.append((ci, [(x - w/2)*W, (y - h/2)*H, (x + w/2)*W, (y + h/2)*H]))
        cls_list = r.boxes.cls.tolist() if r.boxes is not None and r.boxes.cls is not None else []
        xyxy_list = r.boxes.xyxy.tolist() if r.boxes is not None and r.boxes.xyxy is not None else []
        pred = [(int(c), b) for c, b in zip(cls_list, xyxy_list) if 0 <= int(c) < NC]
        for c, _ in gt: NG[c] += 1
        for c, _ in pred: NP[c] += 1
        tp, cm = match_and_matrix(gt, pred)
        for c in range(NC):
            TP[c] += tp[c]
            for p_idx in range(NC):
                total_cm[c][p_idx] += cm[c][p_idx]
    P = [TP[c] / NP[c] if NP[c] else 0.0 for c in range(NC)]
    R = [TP[c] / NG[c] if NG[c] else 0.0 for c in range(NC)]
    F = [2 * p * r / (p + r) if (p + r) else 0.0 for p, r in zip(P, R)]
    return TP, NG, NP, total_cm, sum(P)/NC, sum(R)/NC, sum(F)/NC

if __name__ == "__main__":
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f_sum, open(CM_CSV, "w", newline="", encoding="utf-8") as f_cm:
        sum_w = csv.writer(f_sum)
        cm_w = csv.writer(f_cm)
        sum_w.writerow(["model", "split", "TP_tehdit", "TP_notr", "TP_dost", "GT_tehdit", "GT_notr", "GT_dost", "Pred_tehdit", "Pred_notr", "Pred_dost", "precision", "recall", "F1"])
        cm_w.writerow(["model", "split", "gt_class", "pred_tehdit", "pred_notr", "pred_dost"])
        for name, path in WEIGHTS.items():
            w_path = Path(path)
            if not w_path.exists():
                print(f"[ATLANDI] {name}: {path}")
                continue
            model = YOLO(str(w_path))
            for split, folder in SPLITS.items():
                s_dir = Path(folder)
                if not s_dir.exists():
                    print(f"[ATLANDI] {split}: {folder}")
                    continue
                TP, NG, NP, cm, p, r, f1 = evaluate(model, str(s_dir))
                row = [name, split, *TP, *NG, *NP, round(p, 4), round(r, 4), round(f1, 4)]
                print(row); sum_w.writerow(row)
                for gi, cname in enumerate(CLASS_NAMES):
                    cm_w.writerow([name, split, cname, *cm[gi]])
