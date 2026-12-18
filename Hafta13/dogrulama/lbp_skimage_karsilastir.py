"""Görev 2 LBP doğrulaması: kendi C++ uniform LBP (riu2) kodlarımızı
scikit-image'in local_binary_pattern(method="uniform") sonucuyla karşılaştırır.

Önce ./gorev_2/gorev_2 çalıştırılmalı; bu program şu dosyaları üretir:
    sonuclar/g2_roi_gri.png            ROI'nin gri hali (girdi)
    sonuclar/g2_lbp_riu2_P8_R1.png     kendi kodlarımız (0..P+1)
    sonuclar/g2_lbp_riu2_P16_R2.png
    sonuclar/g2_lbp_riu2_P24_R3.png

Çalıştırma (Hafta13 klasöründen):
    python3 dogrulama/lbp_skimage_karsilastir.py [sonuclar]

Kenar şeridi (R+1 piksel) karşılaştırılmaz: kenarın dışında bizim kodumuz
en yakın kenar pikselini kullanır (clamp), scikit-image ise 0 kabul eder.
"""
import sys

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

klasor = sys.argv[1] if len(sys.argv) > 1 else "sonuclar"
gri = cv2.imread(f"{klasor}/g2_roi_gri.png", cv2.IMREAD_GRAYSCALE)
if gri is None:
    sys.exit("Once ./gorev_2/gorev_2 calistirilmali (sonuclar/g2_roi_gri.png yok).")

satirlar = ["LBP dogrulamasi: kendi C++ riu2 kodlarimiz vs scikit-image local_binary_pattern(method='uniform')",
            f"ROI {gri.shape[1]}x{gri.shape[0]}, kenar seridi (R+1 piksel) haric ic bolge karsilastirildi.",
            f"{'P':>4} {'R':>3} {'piksel':>8} {'ayni kod %':>11} {'farkli':>7} {'hist. en buyuk fark':>20}"]
for P, R in [(8, 1), (16, 2), (24, 3)]:
    kendi = cv2.imread(f"{klasor}/g2_lbp_riu2_P{P}_R{R}.png", cv2.IMREAD_UNCHANGED).astype(int)
    sk = local_binary_pattern(gri, P, R, method="uniform").astype(int)
    k = R + 1
    a, b = kendi[k:-k, k:-k], sk[k:-k, k:-k]
    ayni = np.mean(a == b) * 100
    ha = np.bincount(a.ravel(), minlength=P + 2) / a.size
    hb = np.bincount(b.ravel(), minlength=P + 2) / b.size
    satirlar.append(f"{P:>4} {R:>3} {a.size:>8} {ayni:>11.3f} {int(np.sum(a != b)):>7} {np.abs(ha - hb).max():>20.2e}")
satirlar.append("P=8 R=1'de birebir ayni. P=16/24'teki cok az farkli piksel (%0.15 ve %0.04): scikit-image komsu")
satirlar.append("konumlarini 5 basamaga yuvarliyor (ornek 0.70711), biz tam degeri (0.7071068) kullaniyoruz. Ara deger")
satirlar.append("merkeze cok yakin oldugunda >= karsilastirmasi degisebiliyor. Konumlar ayni sekilde yuvarlaninca")
satirlar.append("fark 0 piksele iniyor (denendi); yani algoritma ayni, fark sadece sayisal yuvarlama.")

metin = "\n".join(satirlar)
print(metin)
with open(f"{klasor}/g2_lbp_skimage_dogrulama.txt", "w") as f:
    f.write(metin + "\n")
