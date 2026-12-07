"""Görev 3 - HOG (Histogram of Oriented Gradients) öznitelikleri.

Adımlar (Dalal & Triggs 2005):
  1. Gradyan: gx, gy (Sobel benzeri [-1, 0, 1] türev), büyüklük ve yön.
  2. Görüntü 8x8 piksellik hücrelere bölünür. Her hücrede yönler 0..180°
     aralığında 9 seleye ayrılır. Her piksel kendi selesine büyüklüğü kadar oy verir.
  3. 2x2 hücrelik bloklar kayarak normalize edilir (L2-Hys). Bu adım ışık ve
     kontrast değişimine karşı dayanıklılık sağlar.
  4. Bütün blok histogramları uç uca eklenir: öznitelik vektörü.

Hem kendi hücre histogramı hesabımız hem skimage.feature.hog kullanılır.
Ayrıca cv2.HOGDescriptor ile 64x128 pencere (yaya tespiti standardı) gösterilir.

Çıktılar: sonuclar/g3_hog_kahve.png, g3_hog_panel.png, g3_hog_hucre_yakin.png,
          g3_rapor.txt
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import exposure
from skimage.feature import hog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from oz_ortak import SONUC, kaydet, oku  # noqa: E402

HUCRE = 8
SELE = 9


def hucre_histogramlari(gri):
    """Kendi gerçeklememiz: adım 1 ve 2 (normalize edilmemiş hücre histogramları).
    Oylar iki komşu seleye doğrusal olarak paylaştırılır."""
    g = gri.astype(np.float32)
    gx = cv2.filter2D(g, -1, np.array([[-1, 0, 1]], np.float32))
    gy = cv2.filter2D(g, -1, np.array([[-1], [0], [1]], np.float32))
    buyukluk = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180            # işaretsiz yön 0..180
    genislik = 180 / SELE
    konum = aci / genislik - 0.5                           # sele merkezleri 10, 30, ...
    alt = np.floor(konum).astype(int)
    pay = konum - alt
    alt_s = alt % SELE
    ust_s = (alt + 1) % SELE

    hy, hx = gri.shape[0] // HUCRE, gri.shape[1] // HUCRE
    hist = np.zeros((hy, hx, SELE), np.float64)
    for cy in range(hy):
        for cx in range(hx):
            sl = (slice(cy * HUCRE, (cy + 1) * HUCRE), slice(cx * HUCRE, (cx + 1) * HUCRE))
            b = buyukluk[sl].ravel()
            np.add.at(hist[cy, cx], alt_s[sl].ravel(), b * (1 - pay[sl].ravel()))
            np.add.at(hist[cy, cx], ust_s[sl].ravel(), b * pay[sl].ravel())
    return gx, gy, buyukluk, aci, hist


def hucre_ciz(hist, olcek=HUCRE):
    """Her hücrede, sele yönüne DİK (kenar yönünde) çizgiler; uzunluk = oy."""
    hy, hx, _ = hist.shape
    img = np.zeros((hy * olcek, hx * olcek), np.float32)
    mx = np.percentile(hist, 99.5) + 1e-9   # birkaç çok güçlü kenar ölçeği bozmasın
    for cy in range(hy):
        for cx in range(hx):
            merkez = np.array([cx * olcek + olcek / 2, cy * olcek + olcek / 2])
            for s in range(SELE):
                v = min(hist[cy, cx, s] / mx, 1.0)
                if v < 0.02:
                    continue
                t = np.deg2rad(s * 180 / SELE + 90 / SELE + 90)   # gradyana dik
                d = np.array([np.cos(t), np.sin(t)]) * olcek / 2 * 0.95
                p1, p2 = (merkez - d).astype(int), (merkez + d).astype(int)
                cv2.line(img, tuple(p1), tuple(p2), float(v), 1, cv2.LINE_AA)
    return img


def main():
    rapor = []
    renkli = oku("kahve.png")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    # skimage HOG
    vektor, hog_img = hog(gri, orientations=SELE, pixels_per_cell=(HUCRE, HUCRE),
                          cells_per_block=(2, 2), block_norm="L2-Hys",
                          visualize=True, feature_vector=True)
    hog_img = exposure.rescale_intensity(hog_img, in_range=(0, hog_img.max() * 0.5))
    kaydet("g3_hog_kahve.png", (np.clip(hog_img, 0, 1) * 255).astype(np.uint8))
    hy, hx = gri.shape[0] // HUCRE, gri.shape[1] // HUCRE
    beklenen = (hy - 1) * (hx - 1) * 2 * 2 * SELE
    rapor.append(f"Görüntü {gri.shape[1]}x{gri.shape[0]}, hücre {HUCRE}x{HUCRE}, "
                 f"{SELE} yön selesi, blok 2x2 hücre, L2-Hys")
    rapor.append(f"hücre ızgarası {hx}x{hy}, blok sayısı {hx - 1}x{hy - 1}")
    rapor.append(f"öznitelik vektörü uzunluğu: {vektor.size} "
                 f"(= {hy - 1}*{hx - 1} blok * 4 hücre * {SELE} sele = {beklenen})")

    # Kendi hücre histogramlarımız
    gx, gy, buyukluk, aci, hist = hucre_histogramlari(gri)
    kendi_img = hucre_ciz(hist)
    rapor.append(f"kendi hücre histogramları: {hist.shape} (normalize öncesi "
                 f"{hist.size} değer)")

    # cv2.HOGDescriptor: 64x128 pencere
    hd = cv2.HOGDescriptor()   # varsayılan: 64x128 pencere, 8x8 hücre, 16x16 blok, 9 sele
    pencere = cv2.resize(gri[100:300, 220:320], (64, 128))
    d = hd.compute(pencere)
    rapor.append(f"cv2.HOGDescriptor (64x128 pencere) vektör uzunluğu: {d.size} "
                 f"(= 7*15 blok * 4 hücre * 9 sele = 3780)")

    # Fotometrik değişime dayanıklılık: normalize HOG vektörlerinin benzerliği
    def kos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    karanlik = cv2.convertScaleAbs(gri, alpha=0.5, beta=20)
    v2 = hog(karanlik, SELE, (HUCRE, HUCRE), (2, 2), "L2-Hys", feature_vector=True)
    don = cv2.warpAffine(gri, cv2.getRotationMatrix2D((300, 200), 30, 1), (600, 400))
    v3 = hog(don, SELE, (HUCRE, HUCRE), (2, 2), "L2-Hys", feature_vector=True)
    kay = np.roll(gri, 4, axis=1)
    v4 = hog(kay, SELE, (HUCRE, HUCRE), (2, 2), "L2-Hys", feature_vector=True)
    rapor.append("\nHOG vektörü kosinüs benzerliği (1 = aynı):")
    rapor.append(f"  orijinal vs 0.5·I + 20 (karanlık)  : {kos(vektor, v2):.3f}")
    rapor.append(f"  orijinal vs 4 piksel sağa kaydırma : {kos(vektor, v4):.3f}")
    rapor.append(f"  orijinal vs 30° döndürme           : {kos(vektor, v3):.3f}")

    # Panel
    fig, ax = plt.subplots(2, 3, figsize=(20, 10.6))
    ax = ax.ravel()
    ax[0].imshow(cv2.cvtColor(renkli, cv2.COLOR_BGR2RGB))
    ax[0].set_title("giriş")
    ax[1].imshow(buyukluk, cmap="gray", vmax=np.percentile(buyukluk, 99))
    ax[1].set_title("gradyan büyüklüğü |∇I|")
    yon = np.where(buyukluk > 20, aci, np.nan)
    ax[2].imshow(yon, cmap="hsv", vmin=0, vmax=180)
    ax[2].set_title("gradyan yönü 0..180° (zayıf gradyanlar boş)")
    ax[3].imshow(kendi_img, cmap="gray")
    ax[3].set_title("kendi hücre histogramlarımız (8x8, 9 sele)")
    ax[4].imshow(hog_img, cmap="gray")
    ax[4].set_title(f"skimage HOG (L2-Hys), vektör {vektor.size} boyut")
    ax[5].imshow(gri, cmap="gray", alpha=0.6)
    ax[5].imshow(np.ma.masked_less(hog_img, 0.08), cmap="autumn", alpha=0.9)
    ax[5].set_title("HOG görüntünün üstünde")
    for a in ax:
        a.axis("off")
    fig.suptitle("Görev 3 - HOG öznitelikleri", fontsize=15)
    fig.tight_layout()
    fig.savefig(SONUC / "g3_hog_panel.png", dpi=75)
    plt.close(fig)

    # Yakın plan: fincan kulpu ve kaşık
    y0, y1, x0, x1 = 176, 304, 224, 384
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ax[0].imshow(gri[y0:y1, x0:x1], cmap="gray")
    for v in range(0, x1 - x0 + 1, HUCRE):
        ax[0].axvline(v - 0.5, color="yellow", lw=0.4)
    for h in range(0, y1 - y0 + 1, HUCRE):
        ax[0].axhline(h - 0.5, color="yellow", lw=0.4)
    ax[0].set_title("yakın plan, 8x8 hücre ızgarası")
    ax[1].imshow(hog_img[y0:y1, x0:x1], cmap="gray")
    ax[1].set_title("aynı bölgenin HOG gösterimi (çizgi = baskın kenar yönü)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(SONUC / "g3_hog_hucre_yakin.png", dpi=80)
    plt.close(fig)

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g3_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
