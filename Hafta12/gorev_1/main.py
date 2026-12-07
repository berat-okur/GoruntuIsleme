"""Görev 1 - Fikstürde tek parça bulma: 6 matchTemplate yöntemi.

fikstur_A.png üzerinde sablon_parca.png şablonu altı yöntemle aranır.
cv2.minMaxLoc ile en iyi konum bulunur ve işaretlenir. Bulunan konum doğru
yönde takılmış bir parçanın cebine düşüyorsa yöntem "doğru" kabul edilir.

fikstur_A temiz ışıklı olduğu için yöntemler arasındaki fark tek en iyi
konuma bakınca görünmez. Bu yüzden iki ek ölçüm yapılır:
  * aynı deney eğimli ışıklı fikstur_B üzerinde de tekrarlanır,
  * "pay": doğru cepteki en iyi skor ile doğru cepler dışındaki en iyi skor
    arasındaki fark, haritanın değer aralığına bölünerek (%) verilir.
    Pay küçükse ya da negatifse yöntem kolayca yanılır.

Çıktılar: sonuclar/g1_alti_yontem.png (fikstur_A),
          sonuclar/g1_alti_yontem_B.png (fikstur_B), sonuclar/g1_rapor.txt
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from tm_ortak import SONUC, gt_durum, oku_gri, oku_json, oku_renkli  # noqa: E402

YONTEMLER = ["TM_SQDIFF", "TM_SQDIFF_NORMED", "TM_CCORR",
             "TM_CCORR_NORMED", "TM_CCOEFF", "TM_CCOEFF_NORMED"]


def dogru_maske(harita_shape, cepler, w, h, r=6):
    """Skor haritasında, merkezi doğru bir cebe r pikselden yakın olan
    (sol üst köşe koordinatlı) noktaları True yapar."""
    m = np.zeros(harita_shape, bool)
    yy, xx = np.ogrid[:harita_shape[0], :harita_shape[1]]
    for c in cepler:
        if gt_durum(c) != "dogru":
            continue
        cx, cy = c["merkez_xy"]
        m |= (xx + w // 2 - cx) ** 2 + (yy + h // 2 - cy) ** 2 <= r * r
    return m


def deney(ad, sablon, rapor):
    renkli = oku_renkli(f"fikstur_{ad}.png")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
    h, w = sablon.shape
    gt = oku_json(f"fikstur_{ad}_dogru_cevap.json")

    fig, ax = plt.subplots(2, 6, figsize=(26, 7.5))
    rapor.append(f"\n=== fikstur_{ad}")
    rapor.append(f"{'Yöntem':18s} {'konum (sol üst)':>16s} {'en iyi değer':>13s}  "
                 f"{'cep':6s} {'sonuç':7s} pay")
    for i, yad in enumerate(YONTEMLER):
        yontem = getattr(cv2, yad)
        harita = cv2.matchTemplate(gri, sablon, yontem)
        mn, mx, mn_loc, mx_loc = cv2.minMaxLoc(harita)
        # SQDIFF yöntemleri farkı ölçer: en iyi eşleşme en KÜÇÜK değerdir.
        sqdiff = yontem in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED)
        sol_ust, deger = (mn_loc, mn) if sqdiff else (mx_loc, mx)

        # Bulunan konum hangi cepte?
        cx, cy = sol_ust[0] + w // 2, sol_ust[1] + h // 2
        cep = min(gt["cepler"], key=lambda c: np.hypot(c["merkez_xy"][0] - cx,
                                                       c["merkez_xy"][1] - cy))
        d = np.hypot(cep["merkez_xy"][0] - cx, cep["merkez_xy"][1] - cy)
        dogru = d < 10 and gt_durum(cep) == "dogru"
        cep_yazi = f"({cep['satir']},{cep['sutun']})" if d < 40 else "cep dışı"

        # Pay: doğru cep tepesi ile en iyi yanlış konum arasındaki fark
        m = dogru_maske(harita.shape, gt["cepler"], w, h)
        iyi = -harita if sqdiff else harita        # büyük = iyi olacak şekilde
        pay = (iyi[m].max() - iyi[~m].max()) / (iyi.max() - iyi.min()) * 100

        etiket = "DOĞRU" if dogru else "YANLIŞ"
        rapor.append(f"{yad:18s} {str(sol_ust):>16s} {deger:13.4g}  "
                     f"{cep_yazi:8s} {etiket:7s} {pay:+6.1f} %")

        isaretli = renkli.copy()
        renk = (0, 200, 0) if dogru else (0, 0, 255)
        cv2.rectangle(isaretli, sol_ust, (sol_ust[0] + w, sol_ust[1] + h), renk, 4)

        ax[0, i].imshow(harita, cmap="jet")
        ax[0, i].plot(*sol_ust, "w+", ms=18, mew=3)
        ax[0, i].set_title(f"{yad}\n({'min' if sqdiff else 'max'} = en iyi)  "
                           f"pay {pay:+.1f}%", fontsize=11)
        ax[1, i].imshow(cv2.cvtColor(isaretli, cv2.COLOR_BGR2RGB))
        ax[1, i].set_title(f"{etiket}: {sol_ust}", color="green" if dogru else "red",
                           fontsize=12, fontweight="bold")
        for a in ax[:, i]:
            a.axis("off")

    fig.suptitle(f"Görev 1 - fikstur_{ad} üzerinde 6 template matching yöntemi "
                 "(üst: skor haritası, alt: minMaxLoc en iyi konum)", fontsize=14)
    fig.tight_layout()
    dosya = "g1_alti_yontem.png" if ad == "A" else f"g1_alti_yontem_{ad}.png"
    fig.savefig(SONUC / dosya, dpi=80)
    plt.close(fig)


def main():
    sablon = oku_gri("sablon_parca.png")
    rapor = []
    deney("A", sablon, rapor)
    deney("B", sablon, rapor)
    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g1_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
