"""Görev 2 - Fikstür doluluk kontrolü.

TM_CCOEFF_NORMED skor haritasına eşik ve cv2.dnn.NMSBoxes uygulanır.
Her cep "dogru", "bos", "ters/egik" veya "kusurlu" olarak raporlanır ve
*_dogru_cevap.json ile karşılaştırılır. fikstur_B üzerinde 0.6 ve 0.8
eşikleri karşılaştırılır.

İki sınıflandırma yapılır:
  saf TM   : sadece eşik + NMS (+ boş cep / merkez deliği kontrolü)
  TM + açı : tespit edilen parçalarda dönme açısı da ölçülür (|açı| >= 3° -> eğik)

Çıktılar: sonuclar/g2_fikstur_A.png, g2_fikstur_B_esik06.png,
          g2_fikstur_B_esik08.png, g2_rapor.txt
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from tm_ortak import (SONUC, cepleri_siniflandir, esik_nms,  # noqa: E402
                      karsilastir, oku_gri, oku_json, oku_renkli)

RENK = {"dogru": (0, 200, 0), "bos": (200, 200, 200),
        "ters/egik": (0, 165, 255), "kusurlu": (0, 0, 255)}


def ciz(renkli, tespit, cepler, w, h, baslik):
    img = renkli.copy()
    for x, y, _, _, s in tespit:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 1)
    for c in cepler:
        cx, cy = c["merkez"]
        r = RENK[c["durum"]]
        cv2.circle(img, (cx, cy), 40, r, 3)
        yazi = c["durum"]
        if c["aci"] is not None and c["durum"] == "ters/egik":
            yazi += f" {abs(c['aci']):.0f}"
        cv2.putText(img, yazi, (cx - 38, cy + 54), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, r, 1, cv2.LINE_AA)
    ust = cv2.copyMakeBorder(img, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
    cv2.putText(ust, baslik, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return ust


def calistir(ad, esik, sablon, rapor, kaydet=True):
    renkli = oku_renkli(f"fikstur_{ad}.png")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
    gt = oku_json(f"fikstur_{ad}_dogru_cevap.json")
    h, w = sablon.shape
    skor = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
    tespit = esik_nms(skor, esik, w, h)

    saf = cepleri_siniflandir(gri, tespit, w, h)            # açı kontrolü yok
    tam = cepleri_siniflandir(gri, tespit, w, h, sablon)   # açı kontrolü var
    n_saf, hata_saf = karsilastir(saf, gt)
    n_tam, hata_tam = karsilastir(tam, gt)

    rapor.append(f"\n=== fikstur_{ad}  eşik = {esik}  "
                 f"(NMS sonrası tespit: {len(tespit)}, "
                 f"JSON'daki doğru yönlü dolu cep: {gt['dolu_dogru_yonlu']})")
    rapor.append(f"saf TM   : {n_saf}/24 cep doğru  hatalar: {hata_saf}")
    rapor.append(f"TM + açı : {n_tam}/24 cep doğru  hatalar: {hata_tam}")
    rapor.append("satır sütun  durum        skor   açı")
    for c in tam:
        s = f"{c['skor']:.3f}" if c["skor"] is not None else "  -  "
        a = f"{c['aci']:+.0f}" if c["aci"] is not None else "-"
        rapor.append(f"  {c['satir']}     {c['sutun']}    {c['durum']:10s}  {s}  {a}")
    sayim = {k: sum(c["durum"] == k for c in tam) for k in RENK}
    rapor.append(f"özet: {sayim}")

    if kaydet:
        dosya = f"g2_fikstur_{ad}" + ("" if ad == "A" else f"_esik{str(esik).replace('.', '')}") + ".png"
        img = ciz(renkli, tespit, tam, w, h,
                  f"fikstur_{ad}  esik={esik}  tespit={len(tespit)}  "
                  f"dogru cep={n_tam}/24")
        cv2.imwrite(str(SONUC / dosya), img)
    return tespit


def main():
    sablon = oku_gri("sablon_parca.png")
    rapor = []
    calistir("A", 0.8, sablon, rapor)
    t06 = calistir("B", 0.6, sablon, rapor)
    t08 = calistir("B", 0.8, sablon, rapor)

    # 0.6 ile 0.8 arasındaki fark: sadece 0.6'da bulunan tespitler
    def merkez(t):
        return (t[0] + 34, t[1] + 34)
    m08 = [merkez(t) for t in t08]
    fark = [(merkez(t), round(t[4], 3)) for t in t06
            if all(abs(merkez(t)[0] - m[0]) + abs(merkez(t)[1] - m[1]) > 10 for m in m08)]
    rapor.append(f"\nfikstur_B: 0.6'da bulunup 0.8'de bulunmayan tespitler: {fark}")

    # eşik taraması (yorum için)
    gri_b = oku_gri("fikstur_B.png")
    skor_b = cv2.matchTemplate(gri_b, sablon, cv2.TM_CCOEFF_NORMED)
    rapor.append("\nfikstur_B eşik taraması (NMS sonrası tespit sayısı):")
    for e in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95):
        rapor.append(f"  eşik {e:.2f}: {len(esik_nms(skor_b, e, 68, 68))}")

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g2_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
