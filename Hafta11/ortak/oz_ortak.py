"""Hafta 11 - Öznitelik çıkarma ortak yardımcıları.

- veri / sonuç klasörleri
- test görüntüsüne bilinen geometrik ve fotometrik dönüşümler uygulama
- anahtar nokta eşleşmelerini bilinen dönüşümle doğrulama
"""
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri"
SONUC = KOK / "sonuclar"
SONUC.mkdir(exist_ok=True)


def oku(ad, gri=False):
    img = cv2.imread(str(VERI / ad),
                     cv2.IMREAD_GRAYSCALE if gri else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(VERI / ad)
    return img


def kaydet(ad, img):
    cv2.imwrite(str(SONUC / ad), img)


# ---------------------------------------------------------------------------
# Bilinen dönüşümler: (ad, dönüştürülmüş görüntü, 2x3 afin matris)
# Matris orijinal koordinatı yeni koordinata taşır. Fotometrik
# dönüşümlerde matris birimdir.
# ---------------------------------------------------------------------------
def donusumler(img):
    h, w = img.shape[:2]
    merkez = (w / 2, h / 2)
    sonuc = []

    M = cv2.getRotationMatrix2D(merkez, 30, 1.0)
    sonuc.append(("döndürme 30°", cv2.warpAffine(img, M, (w, h)), M))

    M = cv2.getRotationMatrix2D(merkez, 0, 0.6)
    sonuc.append(("ölçek 0.6", cv2.warpAffine(img, M, (w, h)), M))

    M = cv2.getRotationMatrix2D(merkez, 45, 1.4)
    sonuc.append(("döndürme 45° + ölçek 1.4", cv2.warpAffine(img, M, (w, h)), M))

    birim = np.float64([[1, 0, 0], [0, 1, 0]])
    karanlik = cv2.convertScaleAbs(img, alpha=0.5, beta=20)
    sonuc.append(("parlaklık/kontrast (0.5·I + 20)", karanlik, birim))

    bulanik = cv2.GaussianBlur(img, (0, 0), 2.0)
    sonuc.append(("Gauss bulanıklık σ=2", bulanik, birim))

    rng = np.random.default_rng(0)
    gurultu = np.clip(img.astype(np.float32) + rng.normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    sonuc.append(("Gauss gürültü σ=15", gurultu, birim))
    return sonuc


def dogru_eslesme_sayisi(kp1, kp2, eslesmeler, M, tolerans=4.0):
    """Eşleşen noktanın orijinal konumu M ile taşındığında ikinci görüntüdeki
    noktaya tolerans pikselden yakınsa eşleşme doğrudur."""
    if not eslesmeler:
        return 0
    p1 = np.float64([kp1[m.queryIdx].pt for m in eslesmeler])
    p2 = np.float64([kp2[m.trainIdx].pt for m in eslesmeler])
    tahmin = p1 @ M[:, :2].T + M[:, 2]
    return int((np.linalg.norm(tahmin - p2, axis=1) < tolerans).sum())


def saglamlik_tablosu(img_gri, dedektor, norm, kp0=None, d0=None):
    """Görüntüyü donusumler() ile bozar, her durumda öznitelik çıkarıp
    orijinalle eşleştirir. Dönüş: [(ad, kp sayısı, eşleşme, doğru eşleşme,
    doğru oranı %, tekrar bulunabilirlik %), ...]

    tekrar bulunabilirlik = doğru eşleşme / orijinaldeki nokta sayısı
    """
    if kp0 is None:
        kp0, d0 = dedektor.detectAndCompute(img_gri, None)
    satirlar = []
    for ad, img2, M in donusumler(img_gri):
        kp2, d2 = dedektor.detectAndCompute(img2, None)
        es = eslestir(d0, d2, norm)
        dogru = dogru_eslesme_sayisi(kp0, kp2, es, M)
        satirlar.append((ad, len(kp2), len(es), dogru,
                         100 * dogru / max(len(es), 1),
                         100 * dogru / max(len(kp0), 1)))
    return satirlar


def eslestir(d1, d2, norm, oran=0.75):
    """Lowe oran testi ile eşleştirme."""
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return []
    bf = cv2.BFMatcher(norm)
    iyi = []
    for ikili in bf.knnMatch(d1, d2, k=2):
        if len(ikili) == 2 and ikili[0].distance < oran * ikili[1].distance:
            iyi.append(ikili[0])
    return iyi
