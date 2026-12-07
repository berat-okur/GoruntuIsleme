"""Görev 1 - n x n komşulukta 8 selelik parlaklık histogramının en yüksek
selesi (yerel histogram modu).

Her piksel için:
  1. n x n komşuluktaki parlaklıklar 8 seleye ayrılır: sele = I // 32
     (0-31 -> 0, 32-63 -> 1, ..., 224-255 -> 7)
  2. Komşulukta her selede kaç piksel olduğu sayılır.
  3. Çıktı piksel = en çok piksel içeren selenin id'si (0..7).
Çıktı resim 32 ile çarpılarak (0..224) kaydedilir.

İki gerçekleme var:
  sele_modu_dongu : tanımın birebir hali (iç içe döngü, yavaş, doğrulama için)
  sele_modu       : her sele için 0/1 maske + cv2.boxFilter (kutu toplamı)
                    -> 8 sayım haritası, argmax. Döngü yok.

Çıktılar: sonuclar/g1_kahve_n{3,7,15,31}_x32.png, g1_panel.png, g1_rapor.txt
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from oz_ortak import SONUC, kaydet, oku  # noqa: E402

SELE = 8
GENISLIK = 256 // SELE   # 32


def sele_modu(gri, n):
    """Vektörel sürüm. Kenarda yansıtma (BORDER_REFLECT_101) kullanılır."""
    seleler = (gri // GENISLIK).astype(np.uint8)
    sayim = np.empty((SELE,) + gri.shape, np.float32)
    for b in range(SELE):
        maske = (seleler == b).astype(np.float32)
        sayim[b] = cv2.boxFilter(maske, -1, (n, n), normalize=False,
                                 borderType=cv2.BORDER_REFLECT_101)
    # Eşitlikte argmax küçük id'li seleyi seçer
    return sayim.argmax(axis=0).astype(np.uint8)


def sele_modu_dongu(gri, n):
    """Tanımın birebir hali: her piksel için komşuluk histogramı."""
    r = n // 2
    seleler = (gri // GENISLIK).astype(np.uint8)
    pad = cv2.copyMakeBorder(seleler, r, r, r, r, cv2.BORDER_REFLECT_101)
    cikti = np.empty_like(seleler)
    for y in range(gri.shape[0]):
        for x in range(gri.shape[1]):
            hist = np.bincount(pad[y:y + n, x:x + n].ravel(), minlength=SELE)
            cikti[y, x] = hist.argmax()
    return cikti


def main():
    renkli = oku("kahve.png")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
    rapor = [f"Görüntü: kahve.png {gri.shape[1]}x{gri.shape[0]}, 8 sele (genişlik 32)\n"]

    # Doğrulama: küçük bir kesitte döngülü sürümle karşılaştır
    kesit = gri[100:180, 200:300]
    for n in (3, 7):
        a = sele_modu(kesit, n)
        b = sele_modu_dongu(kesit, n)
        rapor.append(f"doğrulama n={n}: vektörel ve döngülü sürüm "
                     f"{'AYNI' if np.array_equal(a, b) else 'FARKLI'}")

    nler = (3, 7, 15, 31)
    sonuclar = {}
    rapor.append(f"\n{'n':>3s} {'süre (ms)':>10s} "
                 f"{'giriş selesinden farklı piksel':>32s}  sele dağılımı (0..7, %)")
    seleler = gri // GENISLIK
    t_d0 = time.perf_counter()
    sele_modu_dongu(kesit, 7)
    t_dongu_piksel = (time.perf_counter() - t_d0) / kesit.size
    for n in nler:
        t0 = time.perf_counter()
        cikti = sele_modu(gri, n)
        t = (time.perf_counter() - t0) * 1000
        sonuclar[n] = cikti
        kaydet(f"g1_kahve_n{n}_x32.png", cikti * 32)
        fark = (cikti != seleler).mean() * 100
        dagilim = np.bincount(cikti.ravel(), minlength=SELE) / cikti.size * 100
        rapor.append(f"{n:3d} {t:10.1f} "
                     f"{fark:31.1f}%  " + " ".join(f"{d:4.1f}" for d in dagilim))

    rapor.append(f"\ndöngülü sürüm (n=7) tüm görüntü için tahmini süre: "
                 f"{t_dongu_piksel * gri.size:.2f} s")

    # Karşılaştırma için: sadece nicemleme (n=1) ve aynı boyutta ortalama filtre
    kaydet("g1_kahve_n1_x32.png", (seleler * 32).astype(np.uint8))

    fig, ax = plt.subplots(2, 3, figsize=(18, 9.6))
    ax = ax.ravel()
    ax[0].imshow(gri, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("giriş (gri)")
    ax[1].imshow(seleler * 32, cmap="gray", vmin=0, vmax=255)
    ax[1].set_title("sadece 8 seleye nicemleme (n = 1) x32")
    for a, n in zip(ax[2:], nler):
        a.imshow(sonuclar[n] * 32, cmap="gray", vmin=0, vmax=255)
        a.set_title(f"n = {n}: en yüksek sele id x32")
    for a in ax:
        a.axis("off")
    fig.suptitle("Görev 1 - n x n komşulukta 8 selelik histogramın en yüksek selesi", fontsize=14)
    fig.tight_layout()
    fig.savefig(SONUC / "g1_panel.png", dpi=80)
    plt.close(fig)

    # Kenar korunumu: aynı n ile ortalama filtre ile yakın plan karşılaştırma
    n = 15
    ort = cv2.blur(gri, (n, n))
    y0, y1, x0, x1 = 60, 260, 150, 450
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for a, (b, im) in zip(ax, [("giriş (yakın plan)", gri),
                               (f"ortalama filtre {n}x{n}", ort),
                               (f"sele modu {n}x{n} (x32)", sonuclar[n] * 32)]):
        a.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        a.set_title(b)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(SONUC / "g1_ortalama_ile_karsilastirma.png", dpi=80)
    plt.close(fig)

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g1_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
