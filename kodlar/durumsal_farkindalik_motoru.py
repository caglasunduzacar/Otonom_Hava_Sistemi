import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class TespitNesnesi:
    sinif_id: int
    sinif_adi: str
    guven: float
    bbox_norm: List[float]  # [x1, y1, x2, y2] normalize (0-1)

    @property
    def merkez(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_norm
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class DurumsalRapor:
    risk_seviyesi: str
    ozet_cumle: str
    sayimlar: Dict[str, int]
    ort_guven: Optional[float]
    uyarilar: List[str] = field(default_factory=list)
    kapsam_notu: str = (
        "Kural tabanlı anlık kare yorumu üretir; çoklu nesne takibi (ID/yörünge) "
        "ve otomatik angajman/raporlama sistemi kapsam dışıdır."
    )

    def to_dict(self) -> dict:
        return {
            "risk_seviyesi": self.risk_seviyesi,
            "ozet_cumle": self.ozet_cumle,
            "sayimlar": self.sayimlar,
            "ort_guven": self.ort_guven,
            "uyarilar": self.uyarilar,
            "kapsam_notu": self.kapsam_notu,
        }


class DurumsalFarkindalikMotoru:
    def __init__(
        self,
        min_guven: float = 0.25,
        yuksek_guven_esigi: float = 0.60,
        yakinlik_esigi: float = 0.20,
    ):
        self.min_guven = min_guven
        self.yuksek_guven_esigi = yuksek_guven_esigi
        self.yakinlik_esigi = yakinlik_esigi

    @staticmethod
    def _kanonik_sinif(ad: str) -> str:
        k = (ad or "").strip().lower()
        if k in {"tehdit", "threat", "dusman", "düşman", "hostile", "enemy", "0"}:
            return "Tehdit"
        if k in {"dost", "friendly", "ally", "1"}:
            return "Dost"
        if k in {"notr", "nötr", "neutral", "2"}:
            return "Notr"
        return ad

    def ultralytics_sonucundan_cevir(self, sonuc, goruntu_boyutu: Tuple[int, int]) -> List[TespitNesnesi]:
        w, h = goruntu_boyutu
        tespitler: List[TespitNesnesi] = []
        if sonuc.boxes is None or len(sonuc.boxes) == 0:
            return tespitler

        isimler = sonuc.names or {}
        boxes_xyxy = sonuc.boxes.xyxy.cpu().numpy()
        confs = sonuc.boxes.conf.cpu().numpy()
        clss = sonuc.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
            if float(conf) < self.min_guven:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            bbox_norm = [
                max(0.0, min(1.0, x1 / max(w, 1))),
                max(0.0, min(1.0, y1 / max(h, 1))),
                max(0.0, min(1.0, x2 / max(w, 1))),
                max(0.0, min(1.0, y2 / max(h, 1))),
            ]
            ham_ad = isimler.get(int(cls_id), str(cls_id))
            tespitler.append(
                TespitNesnesi(
                    sinif_id=int(cls_id),
                    sinif_adi=self._kanonik_sinif(ham_ad),
                    guven=float(conf),
                    bbox_norm=bbox_norm,
                )
            )
        return tespitler

    def degerlendir(self, tespitler: List[TespitNesnesi]) -> DurumsalRapor:
        gecerli = [t for t in tespitler if t.guven >= self.min_guven]
        sayimlar = {"Tehdit": 0, "Dost": 0, "Notr": 0}
        for t in gecerli:
            if t.sinif_adi in sayimlar:
                sayimlar[t.sinif_adi] += 1

        tehdit_nesneler = [t for t in gecerli if t.sinif_adi == "Tehdit"]
        dost_nesneler = [t for t in gecerli if t.sinif_adi == "Dost"]

        t_say = sayimlar["Tehdit"]
        d_say = sayimlar["Dost"]
        n_say = sayimlar["Notr"]

        uyarilar: List[str] = []
        min_mesafe: Optional[float] = None

        if t_say > 0 and d_say > 0:
            for tn in tehdit_nesneler:
                tx, ty = tn.merkez
                for dn in dost_nesneler:
                    dx, dy = dn.merkez
                    dist = math.hypot(tx - dx, ty - dy)
                    if min_mesafe is None or dist < min_mesafe:
                        min_mesafe = dist

        yuksek_guvenli_tehdit = any(t.guven >= self.yuksek_guven_esigi for t in tehdit_nesneler)

        if t_say == 0:
            risk = "DUSUK"
            uyarilar.append("Sahnede aktif Tehdit unsuru tespit edilmedi.")
        else:
            uyarilar.append(f"Sahnede {t_say} adet Tehdit unsuru algılandı.")
            if d_say > 0:
                uyarilar.append(
                    "Tehdit ve Dost unsurlar aynı karede birlikte bulunuyor; dost-düşman karışıklığına karşı dikkatli olunmalı."
                )
            if min_mesafe is not None and min_mesafe <= self.yakinlik_esigi:
                uyarilar.append(
                    f"Tehdit ve Dost unsurlar birbirine yakın konumda (min. merkez mesafesi: {min_mesafe:.2f} <= {self.yakinlik_esigi:.2f})."
                )

            if (t_say >= 2 and yuksek_guvenli_tehdit) or (
                min_mesafe is not None and min_mesafe <= self.yakinlik_esigi and yuksek_guvenli_tehdit
            ):
                risk = "KRITIK"
            elif t_say >= 2 or yuksek_guvenli_tehdit or (d_say > 0 and min_mesafe is not None and min_mesafe <= self.yakinlik_esigi):
                risk = "YUKSEK"
            else:
                risk = "ORTA"

        ort_guven = round(sum(t.guven for t in gecerli) / len(gecerli), 4) if gecerli else None
        ozet_cumle = (
            f"Risk Seviyesi: {risk} | Tehdit: {t_say}, Dost: {d_say}, Notr: {n_say} "
            f"(conf >= {self.min_guven:.2f})."
        )

        return DurumsalRapor(
            risk_seviyesi=risk,
            ozet_cumle=ozet_cumle,
            sayimlar=sayimlar,
            ort_guven=ort_guven,
            uyarilar=uyarilar,
        )
