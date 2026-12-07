"""Görev 2 - LBP (Local Binary Patterns) öznitelikleri.

Kendi gerçeklememiz (lbp_3x3):
  Her pikselin 8 komşusu merkezle karşılaştırılır: komşu >= merkez ise 1.
  Bitler sol üstten başlayıp saat yönünde dizilir:
      7 0 1        (bit numaraları; 2^k ile çarpılıp toplanır)
      6 c 2
      5 4 3
  Sonuç 0..255 arası bir kod. Kodlar görüntü olarak gösterilir.
  Öznitelik vektörü = kodların 256 selelik histogramı (normalize).

Uniform LBP (skimage, method="uniform"):
  0->1 / 1->0 geçiş sayısı <= 2 olan desenler (kenar, köşe, nokta, düz bölge)
  P+1 ayrı koda, kalan hepsi tek bir "uniform olmayan" koda toplanır.
  P = 8 için 10 kod olur, döndürmeye karşı değişmezdir.

Çıktılar: sonuclar/g2_lbp_kahve.png, g2_lbp_tugla.png, g2_lbp_panel.png, g2_rapor.txt
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from oz_ortak import SONUC, kaydet, oku  # noqa: E402

# (dy, dx) sırası: sol üstten saat yönünde
KOMSULAR = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_3x3(gri):
    """8 komşulu, yarıçap 1 temel LBP. Kenarda yansıtma kullanılır."""
    g = cv2.copyMakeBorder(gri, 1, 1, 1, 1, cv2.BORDER_REFLECT_101).astype(np.int16)
    merkez = g[1:-1, 1:-1]
    H, W = gri.shape
    kod = np.zeros((H, W), np.uint8)
    for bit, (dy, dx) in enumerate(KOMSULAR):
        komsu = g[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        kod |= ((komsu >= merkez).astype(np.uint8) << bit)
    return kod


def lbp_tek_piksel(gri, y, x):
    """Bir pikselin LBP kodunu adım adım hesaplar (rapor için)."""
    c = int(gri[y, x])
    bitler = [int(int(gri[y + dy, x + dx]) >= c) for dy, dx in KOMSULAR]
    return c, gri[y - 1:y + 2, x - 1:x + 2], bitler, sum(b << i for i, b in enumerate(bitler))


def lbp_histogram(kod, sele):
    h = np.bincount(kod.ravel().astype(np.int64), minlength=sele).astype(np.float64)
    return h / h.sum()


def main():
    rapor = []
    kahve = cv2.cvtColor(oku("kahve.png"), cv2.COLOR_BGR2GRAY)
    tugla = oku("tugla.png", gri=True)

    # Tek piksel örneği
    c, komsuluk, bitler, kod = lbp_tek_piksel(kahve, 244, 6)
    rapor.append("Örnek piksel (y=244, x=6), kenar üzerinde:")
    rapor.append(f"3x3 komşuluk:\n{komsuluk}")
    rapor.append(f"merkez = {c}, bitler (sol üstten saat yönünde) = {bitler}")
    rapor.append(f"LBP kodu = {kod}  (ikili: {kod:08b}, en sağdaki bit 0. komşu)")
    assert lbp_3x3(kahve)[244, 6] == kod

    sonuclar = {}
    for ad, gri in (("kahve", kahve), ("tugla", tugla)):
        k = lbp_3x3(gri)
        u1 = local_binary_pattern(gri, P=8, R=1, method="uniform")
        u3 = local_binary_pattern(gri, P=24, R=3, method="uniform")
        sonuclar[ad] = (gri, k, u1, u3)
        kaydet(f"g2_lbp_{ad}.png", k)
        h = lbp_histogram(k, 256)
        hu = lbp_histogram(u1, 10)
        rapor.append(f"\n{ad}: temel LBP öznitelik vektörü 256 boyut, "
                     f"en sık 5 kod: {[(int(i), round(float(h[i]) * 100, 1)) for i in np.argsort(h)[::-1][:5]]} (kod, %)")
        rapor.append(f"{ad}: uniform LBP (P=8,R=1) 10 boyut: "
                     f"{np.round(hu * 100, 1).tolist()} (%)  "
                     f"uniform desenlerin oranı: {(1 - hu[9]) * 100:.1f} %")

    # Döndürmeye karşı değişmezlik: tuğla dokusunu 90° döndür, histogramları karşılaştır
    don = cv2.rotate(tugla, cv2.ROTATE_90_CLOCKWISE)
    h_temel = lbp_histogram(lbp_3x3(tugla), 256)
    h_temel_d = lbp_histogram(lbp_3x3(don), 256)
    h_uni = lbp_histogram(local_binary_pattern(tugla, 8, 1, "uniform"), 10)
    h_uni_d = lbp_histogram(local_binary_pattern(don, 8, 1, "uniform"), 10)
    h_kahve_uni = lbp_histogram(local_binary_pattern(kahve, 8, 1, "uniform"), 10)

    def ki_kare(a, b):
        return 0.5 * np.sum((a - b) ** 2 / (a + b + 1e-12))

    rapor.append("\nHistogram uzaklığı (ki-kare, küçük = benzer):")
    rapor.append(f"  tuğla vs 90° döndürülmüş tuğla, temel LBP   : {ki_kare(h_temel, h_temel_d):.4f}")
    rapor.append(f"  tuğla vs 90° döndürülmüş tuğla, uniform LBP : {ki_kare(h_uni, h_uni_d):.4f}")
    rapor.append(f"  tuğla vs kahve (farklı doku),   uniform LBP : {ki_kare(h_uni, h_kahve_uni):.4f}")
    # Monoton parlaklık değişimi: LBP sadece sıralamaya baktığı için değişmez
    # tuğla 63..207 aralığında: I + 40 taşma yapmaz, kesin monoton.
    kayik = tugla + np.uint8(40)
    ayni = np.array_equal(lbp_3x3(tugla), lbp_3x3(kayik))
    rapor.append(f"  tuğla vs I + 40 (parlaklık kayması): LBP kodları birebir aynı mı? {ayni}")
    # 0.6·I + 50 tamsayıya yuvarlanınca bazı farklı gri seviyeler aynı değere
    # düşer (eşitlik). ">=" karşılaştırması bu piksellerde değişebilir.
    parlak = np.round(tugla.astype(np.float32) * 0.6 + 50).astype(np.uint8)
    oran = (lbp_3x3(tugla) == lbp_3x3(parlak)).mean() * 100
    rapor.append(f"  tuğla vs 0.6·I + 50 (kontrast + parlaklık): aynı kalan LBP kodu oranı {oran:.1f} % "
                 f"(farklar yuvarlamadan doğan eşitliklerden)")

    # Görselleştirme
    fig, ax = plt.subplots(2, 5, figsize=(26, 10))
    for r, ad in enumerate(("kahve", "tugla")):
        gri, k, u1, u3 = sonuclar[ad]
        ax[r, 0].imshow(gri, cmap="gray")
        ax[r, 0].set_title(f"{ad}: giriş")
        ax[r, 1].imshow(k, cmap="gray")
        ax[r, 1].set_title("kendi LBP (8 komşu, R=1), kod 0..255")
        ax[r, 2].imshow(u1, cmap="nipy_spectral", vmin=0, vmax=9)
        ax[r, 2].set_title("uniform LBP P=8 R=1 (10 kod)")
        ax[r, 3].imshow(u3, cmap="nipy_spectral", vmin=0, vmax=25)
        ax[r, 3].set_title("uniform LBP P=24 R=3 (26 kod)")
        for a in ax[r, :4]:
            a.axis("off")
        hu = lbp_histogram(u1, 10)
        ax[r, 4].bar(range(10), hu * 100, color="#2a9d8f")
        ax[r, 4].set_xticks(range(10))
        ax[r, 4].set_xticklabels([str(i) for i in range(9)] + ["uniform\ndeğil"], fontsize=9)
        ax[r, 4].set_ylabel("%")
        ax[r, 4].set_title("uniform LBP histogramı = öznitelik vektörü")
    fig.suptitle("Görev 2 - LBP öznitelikleri "
                 "(uniform kodlar: 0 = parlak nokta, 4 = kenar, 8 = düz bölge / koyu nokta)", fontsize=14)
    fig.tight_layout()
    fig.savefig(SONUC / "g2_lbp_panel.png", dpi=70)
    plt.close(fig)

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g2_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
