"""Görev 6 - FAST, BRIEF, ORB, HOG, SIFT, LBP ve renk histogramının
karşılaştırılması.

Araştırma raporu README.md içindedir. Bu betik rapordaki iddiaları aynı
görüntü ve aynı bozulmalar üzerinde ölçer:

Yerel (anahtar nokta) yöntemler: FAST, FAST + BRIEF, ORB, SIFT
  - süre, nokta sayısı, tanımlayıcı boyutu
  - FAST bir dedektördür, tanımlayıcısı yoktur. Onun için "tekrar bulunabilirlik"
    ölçülür: orijinal noktaların yüzde kaçı bozulmuş görüntüde 4 px içinde
    yeniden bulunuyor.
  - tanımlayıcılı yöntemlerde: oran testinden sonra doğru eşleşme sayısı

Global (bütün görüntüyü tek vektörle özetleyen) yöntemler: HOG, LBP, renk histogramı
  - orijinal ile bozulmuş görüntünün vektör benzerliği (kosinüs)
  - aynı ölçü orijinal ile tamamen farklı bir görüntü (kedi) arasında
    (ayırt edicilik için taban değer)

Çıktılar: sonuclar/g6_tablo_yerel.md, g6_tablo_global.md, g6_grafik.png, g6_rapor.txt
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog, local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from oz_ortak import (SONUC, donusumler, dogru_eslesme_sayisi,  # noqa: E402
                      eslestir, oku)


# ---------------------------------------------------------------------------
# Yerel yöntemler
# ---------------------------------------------------------------------------
class FastBrief:
    """FAST köşeleri + BRIEF tanımlayıcısı (yön yok, tek ölçek).
    BRIEF opencv-contrib içindedir (cv2.xfeatures2d)."""

    def __init__(self):
        self.fast = cv2.FastFeatureDetector_create(threshold=20)
        self.brief = cv2.xfeatures2d.BriefDescriptorExtractor_create(32)

    def detectAndCompute(self, img, maske):
        kp = self.fast.detect(img, maske)
        # En güçlü 1000 nokta (ORB ile aynı sayı)
        kp = sorted(kp, key=lambda k: -k.response)[:1000]
        return self.brief.compute(img, kp)


def fast_tekrar(fast, img, img2, M, tolerans=4.0):
    kp1 = fast.detect(img, None)
    kp2 = fast.detect(img2, None)
    if not kp1 or not kp2:
        return 0.0
    p1 = np.float64([k.pt for k in kp1]) @ M[:, :2].T + M[:, 2]
    p2 = np.float64([k.pt for k in kp2])
    h, w = img.shape[:2]
    # Sadece dönüşümden sonra da görüntü içinde kalan noktalar sayılır
    icinde = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
    p1 = p1[icinde]
    # En yakın komşu uzaklığı (ızgara yerine basit parça parça hesap)
    bulunan = 0
    for i in range(0, len(p1), 500):
        d = np.linalg.norm(p1[i:i + 500, None, :] - p2[None, :, :], axis=2)
        bulunan += int((d.min(axis=1) < tolerans).sum())
    return 100 * bulunan / max(len(p1), 1)


def yerel_karsilastirma(gri, rapor):
    yontemler = [
        ("FAST + BRIEF", FastBrief(), cv2.NORM_HAMMING),
        ("ORB", cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING),
        ("SIFT", cv2.SIFT_create(), cv2.NORM_L2),
    ]
    bozulmalar = donusumler(gri)
    sonuc = {}

    # FAST tek başına
    fast = cv2.FastFeatureDetector_create(threshold=20)
    t0 = time.perf_counter()
    for _ in range(10):
        kpf = fast.detect(gri, None)
    t_fast = (time.perf_counter() - t0) * 100
    sonuc["FAST"] = dict(sure=t_fast, nokta=len(kpf), boyut="yok (sadece dedektör)",
                         satir=[fast_tekrar(fast, gri, img2, M) for _, img2, M in bozulmalar])

    for ad, y, norm in yontemler:
        t0 = time.perf_counter()
        for _ in range(3):
            kp, d = y.detectAndCompute(gri, None)
        t = (time.perf_counter() - t0) / 3 * 1000
        boyut = (f"{d.shape[1]} bayt = {d.shape[1] * 8} bit" if d.dtype == np.uint8
                 else f"{d.shape[1]} x float32 = {d.shape[1] * 4} bayt")
        satir = []
        for _, img2, M in bozulmalar:
            kp2, d2 = y.detectAndCompute(img2, None)
            es = eslestir(d, d2, norm)
            satir.append(dogru_eslesme_sayisi(kp, kp2, es, M))
        sonuc[ad] = dict(sure=t, nokta=len(kp), boyut=boyut, satir=satir)

    basliklar = [b[0] for b in bozulmalar]
    md = ["| Yöntem | Süre (ms) | Nokta | Tanımlayıcı | " + " | ".join(basliklar) + " |",
          "|---|---|---|---|" + "---|" * len(basliklar)]
    for ad, s in sonuc.items():
        if ad == "FAST":
            hucre = [f"%{v:.0f} tekrar" for v in s["satir"]]
        else:
            hucre = [str(v) for v in s["satir"]]
        md.append(f"| {ad} | {s['sure']:.1f} | {s['nokta']} | {s['boyut']} | " + " | ".join(hucre) + " |")
    tablo = "\n".join(md)
    (SONUC / "g6_tablo_yerel.md").write_text(tablo + "\n", encoding="utf-8")
    rapor.append("Yerel yöntemler (hücreler: doğru eşleşme sayısı; FAST için tekrar bulunabilirlik):")
    rapor.append(tablo)
    return sonuc, basliklar


# ---------------------------------------------------------------------------
# Global yöntemler
# ---------------------------------------------------------------------------
def v_hog(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (256, 256))
    return hog(g, 9, (16, 16), (2, 2), "L2-Hys", feature_vector=True)


def v_lbp(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = local_binary_pattern(g, 8, 1, "uniform")
    h = np.bincount(k.ravel().astype(int), minlength=10).astype(np.float64)
    return h / h.sum()


def v_renk(img):
    """HSV uzayında H (30 sele) x S (32 sele) histogramı."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]).ravel()
    return h / h.sum()


def v_renk_rgb(img):
    """BGR uzayında 8x8x8 histogram (parlaklığa duyarlı)."""
    h = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
    return h / h.sum()


def global_bozulmalar(img):
    """Global tanımlayıcılar bütün görüntüye baktığı için warpAffine'in
    eklediği siyah kenarlar sonucu bozar (0.6 ölçekte görüntünün %64'ü siyah
    olur). Burada siyah dolgu eklemeyen dönüşümler kullanılır."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
    return [
        ("döndürme 90°", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
        ("döndürme 30° (yansıtmalı kenar)",
         cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)),
        ("ölçek 0.5 (yeniden boyutlandırma)", cv2.resize(img, None, fx=0.5, fy=0.5,
                                                          interpolation=cv2.INTER_AREA)),
        ("kırpma (ortadaki %70)", img[int(h * .15):int(h * .85), int(w * .15):int(w * .85)]),
        ("parlaklık/kontrast (0.5·I + 20)", cv2.convertScaleAbs(img, alpha=0.5, beta=20)),
        ("Gauss bulanıklık σ=2", cv2.GaussianBlur(img, (0, 0), 2.0)),
        ("Gauss gürültü σ=15", np.clip(img.astype(np.float32) + np.random.default_rng(0)
                                        .normal(0, 15, img.shape), 0, 255).astype(np.uint8)),
        ("renk değişimi (R ve B takas)", img[:, :, ::-1].copy()),
    ]


def kos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def global_karsilastirma(renkli, rapor):
    kedi = cv2.resize(oku("kedi.png"), (renkli.shape[1], renkli.shape[0]))
    yontemler = [("HOG", v_hog), ("LBP (uniform hist.)", v_lbp),
                 ("Renk hist. (HSV H-S)", v_renk), ("Renk hist. (BGR 8x8x8)", v_renk_rgb)]
    bozulmalar = global_bozulmalar(renkli)
    basliklar = [b[0] for b in bozulmalar]
    sonuc = {}
    for ad, f in yontemler:
        t0 = time.perf_counter()
        v0 = f(renkli)
        t = (time.perf_counter() - t0) * 1000
        satir = [kos(v0, f(img2)) for _, img2 in bozulmalar]
        sonuc[ad] = dict(sure=t, boyut=v0.size, satir=satir, kedi=kos(v0, f(kedi)))

    md = ["| Yöntem | Süre (ms) | Boyut | " + " | ".join(basliklar) + " | **farklı görüntü (kedi)** |",
          "|---|---|---|" + "---|" * (len(basliklar) + 1)]
    for ad, s in sonuc.items():
        md.append(f"| {ad} | {s['sure']:.1f} | {s['boyut']} | "
                  + " | ".join(f"{v:.3f}" for v in s["satir"]) + f" | **{s['kedi']:.3f}** |")
    tablo = "\n".join(md)
    (SONUC / "g6_tablo_global.md").write_text(tablo + "\n", encoding="utf-8")
    rapor.append("\nGlobal yöntemler (kosinüs benzerliği, 1 = aynı). Bir bozulmaya karşı "
                 "dayanıklı olmak için değer, kedi sütunundaki taban değerden belirgin yüksek olmalı:")
    rapor.append(tablo)
    return sonuc, basliklar


def main():
    renkli = oku("kahve.png")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
    rapor = []
    yerel, yb = yerel_karsilastirma(gri, rapor)
    glob, gb = global_karsilastirma(renkli, rapor)

    fig, ax = plt.subplots(1, 2, figsize=(20, 6.5))
    x = np.arange(len(yb))
    gen = 0.27
    for i, ad in enumerate(["FAST + BRIEF", "ORB", "SIFT"]):
        v = np.array(yerel[ad]["satir"]) / yerel[ad]["nokta"] * 100
        ax[0].bar(x + (i - 1) * gen, v, gen, label=ad)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(yb, rotation=20, ha="right")
    ax[0].set_ylabel("doğru eşleşme / orijinal nokta sayısı (%)")
    ax[0].set_title("Yerel tanımlayıcılar: bozulmadan sonra doğru eşleşen nokta oranı")
    ax[0].legend()
    x = np.arange(len(gb))
    gen = 0.2
    for i, (ad, s) in enumerate(glob.items()):
        # taban değere göre ölçekle: 0 = kedi kadar benzer, 1 = birebir aynı
        v = (np.array(s["satir"]) - s["kedi"]) / (1 - s["kedi"])
        ax[1].bar(x + (i - 1.5) * gen, v, gen, label=ad)
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(gb, rotation=20, ha="right")
    ax[1].set_ylabel("(benzerlik − kedi tabanı) / (1 − kedi tabanı)")
    ax[1].set_title("Global tanımlayıcılar: 1 = değişmez, 0 ve altı = farklı görüntü kadar uzak")
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(SONUC / "g6_grafik.png", dpi=80)
    plt.close(fig)

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g6_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
