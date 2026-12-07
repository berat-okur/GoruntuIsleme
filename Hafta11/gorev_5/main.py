"""Görev 5 - ORB (Oriented FAST and Rotated BRIEF) öznitelikleri.

cv2.ORB_create() ile:
  1. FAST köşe dedektörü: bir pikselin çevresindeki 16 pikselden en az 9
     ardışık olanı merkezden belirgin parlak ya da koyuysa köşedir.
     Görüntü piramidinde (8 seviye, 1.2 kat) çalıştırılarak ölçek bilgisi elde edilir.
  2. Harris yanıtına göre en iyi N nokta seçilir.
  3. Yön: yama içindeki yoğunluk ağırlık merkezinin (intensity centroid)
     merkeze göre açısı.
  4. rBRIEF tanımlayıcısı: yama yöne göre döndürülür. 256 piksel çifti
     karşılaştırılır (p < q ise 1): 256 bit = 32 bayt. Eşleştirme Hamming
     uzaklığıyla yapılır (XOR + bit sayma). Bu çok hızlıdır.

Çıktılar: sonuclar/g5_orb_noktalar.png, g5_orb_panel.png,
          g5_orb_eslesme.png, g5_rapor.txt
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
from oz_ortak import (SONUC, donusumler, dogru_eslesme_sayisi,  # noqa: E402
                      eslestir, kaydet, oku, saglamlik_tablosu)


def main():
    rapor = []
    renkli = oku("kahve.png")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1000)
    t0 = time.perf_counter()
    kp, d = orb.detectAndCompute(gri, None)
    sure = (time.perf_counter() - t0) * 1000
    rapor.append(f"ORB: {len(kp)} anahtar nokta, tanımlayıcı {d.shape} {d.dtype} "
                 f"(= 256 bit), {sure:.0f} ms")
    seviyeler = np.bincount([k.octave for k in kp])
    rapor.append(f"piramit seviyelerine göre nokta sayısı: {seviyeler.tolist()}")

    zengin = cv2.drawKeypoints(renkli, kp, None, (0, 255, 0),
                               cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    kaydet("g5_orb_noktalar.png", zengin)
    sade = cv2.drawKeypoints(renkli, kp, None, (0, 255, 0))
    # Panelde okunur olsun diye en güçlü 120 nokta zengin çizilir
    guclu = sorted(kp, key=lambda k: -k.response)[:120]
    guclu_img = cv2.drawKeypoints(renkli, guclu, None, (0, 255, 0),
                                  cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    idx = int(np.argmax([k.response for k in kp]))
    k0 = kp[idx]
    bitler = np.unpackbits(d[idx]).reshape(16, 16)
    rapor.append(f"örnek nokta: konum ({k0.pt[0]:.0f}, {k0.pt[1]:.0f}), çap {k0.size:.0f}, "
                 f"yön {k0.angle:.0f}°, piramit seviyesi {k0.octave}, "
                 f"1 olan bit sayısı {int(bitler.sum())}/256")

    # Hamming uzaklığı dağılımı: doğru eşleşme vs rastgele çift
    ad, img2, M = donusumler(gri)[0]     # döndürme 30°
    kp2, d2 = orb.detectAndCompute(img2, None)
    es = eslestir(d, d2, cv2.NORM_HAMMING)
    p1 = np.float64([kp[m.queryIdx].pt for m in es])
    p2 = np.float64([kp2[m.trainIdx].pt for m in es])
    hata = np.linalg.norm(p1 @ M[:, :2].T + M[:, 2] - p2, axis=1)
    dogru_mesafe = [m.distance for m, e in zip(es, hata) if e < 4]
    rng = np.random.default_rng(0)
    rast = [cv2.norm(d[i], d2[j], cv2.NORM_HAMMING)
            for i, j in zip(rng.integers(0, len(d), 3000), rng.integers(0, len(d2), 3000))]

    fig = plt.figure(figsize=(22, 11))
    a1 = fig.add_subplot(2, 3, (1, 2))
    a1.imshow(cv2.cvtColor(guclu_img, cv2.COLOR_BGR2RGB))
    a1.set_title("ORB: en güçlü 120 nokta (daire = piramit ölçeği, çizgi = yön)")
    a2 = fig.add_subplot(2, 3, 3)
    a2.imshow(cv2.cvtColor(sade, cv2.COLOR_BGR2RGB))
    a2.set_title(f"bütün {len(kp)} noktanın konumu: köşeler ve dokulu bölgeler")
    a3 = fig.add_subplot(2, 3, 4)
    r = int(k0.size / 2)
    x, y = map(int, k0.pt)
    a3.imshow(cv2.cvtColor(renkli[max(y - r, 0):y + r, max(x - r, 0):x + r], cv2.COLOR_BGR2RGB))
    a3.set_title(f"örnek noktanın yaması (yön {k0.angle:.0f}°)")
    a4 = fig.add_subplot(2, 3, 5)
    a4.imshow(bitler, cmap="gray_r")
    a4.set_title("tanımlayıcı: 256 bit (16x16 olarak), siyah = 1")
    a4.set_xticks([])
    a4.set_yticks([])
    a5 = fig.add_subplot(2, 3, 6)
    a5.hist(rast, bins=np.arange(0, 257, 4), alpha=0.7, label="rastgele nokta çiftleri", color="#e76f51")
    a5.hist(dogru_mesafe, bins=np.arange(0, 257, 4), alpha=0.8, label=f"doğru eşleşmeler ({ad})",
            color="#2a9d8f")
    a5.set_xlabel("Hamming uzaklığı (farklı bit sayısı)")
    a5.legend()
    a5.set_title("doğru eşleşme ile rastgele çiftin uzaklığı")
    for a in (a1, a2, a3):
        a.axis("off")
    fig.suptitle("Görev 5 - ORB öznitelikleri", fontsize=15)
    fig.tight_layout()
    fig.savefig(SONUC / "g5_orb_panel.png", dpi=70)
    plt.close(fig)
    rapor.append(f"Hamming uzaklığı medyanı: doğru eşleşmeler {np.median(dogru_mesafe):.0f}, "
                 f"rastgele çiftler {np.median(rast):.0f} (256 bit üzerinden)")

    ad, img2, M = donusumler(gri)[2]
    kp2, d2 = orb.detectAndCompute(img2, None)
    es = eslestir(d, d2, cv2.NORM_HAMMING)
    dogru = dogru_eslesme_sayisi(kp, kp2, es, M)
    es = sorted(es, key=lambda m: m.distance)[:80]
    kaydet("g5_orb_eslesme.png", cv2.drawMatches(
        gri, kp, img2, kp2, es, None, matchColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS))
    rapor.append(f"\n{ad}: oran testinden geçen eşleşmelerin {dogru} tanesi doğru")

    rapor.append("\nSağlamlık (Lowe oran testi 0.75, doğru = bilinen dönüşümle 4 px içinde):")
    rapor.append(f"{'bozulma':34s} {'nokta':>6s} {'eşleşme':>8s} {'doğru':>6s} {'doğru %':>8s} {'tekrar %':>9s}")
    for s in saglamlik_tablosu(gri, orb, cv2.NORM_HAMMING, kp, d):
        rapor.append(f"{s[0]:34s} {s[1]:6d} {s[2]:8d} {s[3]:6d} {s[4]:8.1f} {s[5]:9.1f}")

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g5_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
