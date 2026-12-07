"""Görev 4 - SIFT (Scale-Invariant Feature Transform) öznitelikleri.

cv2.SIFT_create() ile:
  1. Ölçek uzayı: görüntü farklı σ'larla bulanıklaştırılır, ardışık
     Gaussların farkı (DoG) alınır. DoG'nin uzay + ölçek ekstremumları
     anahtar noktalardır. Düşük kontrastlı ve kenar üstündeki noktalar elenir.
  2. Yön: noktanın çevresindeki gradyan yön histogramının tepesi.
     Bu yön sayesinde tanımlayıcı döndürmeye karşı değişmez olur.
  3. Tanımlayıcı: noktanın çevresi 4x4 alt bölgeye ayrılır. Her bölgede
     8 selelik yön histogramı çıkarılır: 4*4*8 = 128 boyutlu vektör.

Görselleştirme: DRAW_RICH_KEYPOINTS (daire = ölçek, çizgi = yön), bir
noktanın 128 boyutlu tanımlayıcısı, döndürülmüş + ölçeklenmiş görüntüyle
eşleştirme ve bozulmalara karşı sağlamlık tablosu.

Çıktılar: sonuclar/g4_sift_noktalar.png, g4_sift_panel.png,
          g4_sift_eslesme.png, g4_rapor.txt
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

    sift = cv2.SIFT_create()
    t0 = time.perf_counter()
    kp, d = sift.detectAndCompute(gri, None)
    sure = (time.perf_counter() - t0) * 1000
    rapor.append(f"SIFT: {len(kp)} anahtar nokta, tanımlayıcı {d.shape} {d.dtype}, {sure:.0f} ms")
    olcekler = np.array([k.size for k in kp])
    rapor.append(f"nokta çapı (ölçek): min {olcekler.min():.1f}, medyan {np.median(olcekler):.1f}, "
                 f"max {olcekler.max():.1f} piksel")

    zengin = cv2.drawKeypoints(renkli, kp, None, (0, 255, 0),
                               cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    kaydet("g4_sift_noktalar.png", zengin)

    # En büyük ölçekli 40 nokta (daha okunur görselleştirme)
    buyuk = sorted(kp, key=lambda k: -k.size)[:40]
    buyuk_img = cv2.drawKeypoints(renkli, buyuk, None, (0, 255, 255),
                                  cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # Bir noktanın tanımlayıcısı: 4x4 hücre, her hücrede 8 yön
    # Görselleştirme için yeterince büyük (çap >= 20) noktalar arasında en güçlüsü
    adaylar = [i for i, k in enumerate(kp) if k.size >= 20]
    idx = max(adaylar, key=lambda i: kp[i].response)
    k0 = kp[idx]
    tanim = d[idx].reshape(4, 4, 8)
    rapor.append(f"örnek nokta: konum ({k0.pt[0]:.0f}, {k0.pt[1]:.0f}), çap {k0.size:.1f}, "
                 f"yön {k0.angle:.0f}°, yanıt {k0.response:.3f}")

    fig = plt.figure(figsize=(22, 11))
    a1 = fig.add_subplot(2, 3, (1, 2))
    a1.imshow(cv2.cvtColor(zengin, cv2.COLOR_BGR2RGB))
    a1.set_title(f"SIFT: {len(kp)} nokta (daire = ölçek, çizgi = baskın yön)")
    a2 = fig.add_subplot(2, 3, 3)
    a2.imshow(cv2.cvtColor(buyuk_img, cv2.COLOR_BGR2RGB))
    a2.set_title("en büyük ölçekli 40 nokta")
    a3 = fig.add_subplot(2, 3, 4)
    r = int(k0.size)
    x, y = map(int, k0.pt)
    yama = renkli[max(y - r, 0):y + r, max(x - r, 0):x + r]
    a3.imshow(cv2.cvtColor(yama, cv2.COLOR_BGR2RGB))
    a3.set_title(f"örnek noktanın çevresi (çap {k0.size:.0f}, yön {k0.angle:.0f}°)")
    a4 = fig.add_subplot(2, 3, 5)
    # 4x4 hücrenin her birinde 8 yön okunu çiz
    for cy in range(4):
        for cx in range(4):
            h = tanim[cy, cx] / (tanim.max() + 1e-9)
            for o in range(8):
                t = o * np.pi / 4
                a4.arrow(cx + 0.5, 3.5 - cy, 0.45 * h[o] * np.cos(t), 0.45 * h[o] * np.sin(t),
                         head_width=0.04, color="#1d3557")
    a4.set_xlim(0, 4)
    a4.set_ylim(0, 4)
    a4.set_xticks(range(5))
    a4.set_yticks(range(5))
    a4.grid(True)
    a4.set_aspect("equal")
    a4.set_title("tanımlayıcı: 4x4 hücre x 8 yön okları")
    a5 = fig.add_subplot(2, 3, 6)
    a5.bar(range(128), d[idx], color="#2a9d8f", width=1.0)
    for v in range(8, 128, 8):
        a5.axvline(v - 0.5, color="gray", lw=0.3)
    a5.set_title("aynı tanımlayıcı: 128 boyutlu vektör")
    a5.set_xlabel("boyut (her 8'li grup bir hücre)")
    for a in (a1, a2, a3):
        a.axis("off")
    fig.suptitle("Görev 4 - SIFT öznitelikleri", fontsize=15)
    fig.tight_layout()
    fig.savefig(SONUC / "g4_sift_panel.png", dpi=70)
    plt.close(fig)

    # Döndürme 45° + ölçek 1.4 ile eşleştirme
    ad, img2, M = donusumler(gri)[2]
    kp2, d2 = sift.detectAndCompute(img2, None)
    es = eslestir(d, d2, cv2.NORM_L2)
    dogru = dogru_eslesme_sayisi(kp, kp2, es, M)
    es = sorted(es, key=lambda m: m.distance)[:80]
    esl_img = cv2.drawMatches(gri, kp, img2, kp2, es, None, matchColor=(0, 255, 0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    kaydet("g4_sift_eslesme.png", esl_img)
    rapor.append(f"\n{ad}: oran testinden geçen eşleşmelerin {dogru} tanesi doğru "
                 f"(en iyi 80 tanesi g4_sift_eslesme.png'de)")

    rapor.append("\nSağlamlık (Lowe oran testi 0.75, doğru = bilinen dönüşümle 4 px içinde):")
    rapor.append(f"{'bozulma':34s} {'nokta':>6s} {'eşleşme':>8s} {'doğru':>6s} {'doğru %':>8s} {'tekrar %':>9s}")
    for s in saglamlik_tablosu(gri, sift, cv2.NORM_L2, kp, d):
        rapor.append(f"{s[0]:34s} {s[1]:6d} {s[2]:8d} {s[3]:6d} {s[4]:8.1f} {s[5]:9.1f}")

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g4_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
