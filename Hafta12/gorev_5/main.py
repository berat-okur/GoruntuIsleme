"""Görev 5 - Eşik ve şablon analizi.

1. Zor videoda eşik 0.50'den 0.90'a kadar 0.05 adımla değiştirilir.
   Her eşikte sayım yapılır ve geçişler doğru cevapla eşlenir:
   kaç hedef sayıldı, kaç hedef kaçtı, kaç kare pul ve somun yanlışlıkla sayıldı.
2. Geçiş eşiklerini kesin bulmak için konveyor_zor_kare_kutulari.json
   kullanılır. Her karede her nesnenin gerçek merkezindeki (±3 px)
   TM_CCOEFF_NORMED skoru okunur. Türe göre skor dağılımı çıkarılır.
3. Fikstür şablonu (sablon_parca.png) videoda denenir.

Çıktılar: sonuclar/g5_esik_tablosu.md, g5_skor_dagilimi.png,
          g5_fikstur_sablonu_videoda.png, g5_rapor.txt
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from tm_ortak import (SONUC, VERI, gecisleri_esle, oku_gri,  # noqa: E402
                      oku_json, video_say)

TUR_AD = {"hedef": "hedef parça", "square": "kare pul", "hex": "altıgen somun"}


def esik_taramasi(sablon, gt, rapor):
    satirlar = ["| Eşik | Sayım | Doğru hedef | Kaçan hedef | Yanlış: kare pul | "
                "Yanlış: somun | Hata |",
                "|---|---|---|---|---|---|---|"]
    sonuc = []
    for esik in np.round(np.arange(0.50, 0.901, 0.05), 2):
        sayi, kareler = video_say("konveyor_zor.mp4", sablon, float(esik))
        e = gecisleri_esle(kareler, gt["gecisler"])
        hata = e["kacan"] + e["square"] + e["hex"] + e["yanlis"]
        sonuc.append((esik, sayi, e))
        satirlar.append(f"| {esik:.2f} | {sayi} | {e['hedef']} | {e['kacan']} | "
                        f"{e['square']} | {e['hex']} | {hata} |")
        print(f"eşik {esik:.2f}: {sayi} {e}")
    tablo = "\n".join(satirlar)
    (SONUC / "g5_esik_tablosu.md").write_text(tablo + "\n", encoding="utf-8")
    rapor.append("Zor video eşik taraması (doğru cevap: 14 hedef):\n" + tablo)
    return sonuc


def kare_bazli_skorlar(sablon_gri, video_ad, kutu_ad, kenar=40):
    """Her karede her gerçek nesnenin merkezindeki en iyi skor.
    Sadece tamamen görüntü içindeki nesneler alınır (kenar payı)."""
    kutular = oku_json(kutu_ad)["kareler"]
    h, w = sablon_gri.shape
    cap = cv2.VideoCapture(str(VERI / video_ad))
    skorlar = {"hedef": [], "square": [], "hex": []}
    for nesneler in kutular:
        ok, kare = cap.read()
        if not ok:
            break
        if not nesneler:
            continue
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        harita = cv2.matchTemplate(gri, sablon_gri, cv2.TM_CCOEFF_NORMED)
        for n in nesneler:
            cx, cy = n["merkez_xy"]
            if not (kenar <= cx <= gri.shape[1] - kenar):
                continue
            x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
            p = harita[max(y0 - 3, 0):y0 + 4, max(x0 - 3, 0):x0 + 4]
            if p.size:
                skorlar[n["tur"]].append(float(p.max()))
    cap.release()
    return {k: np.array(v) for k, v in skorlar.items()}


def main():
    rapor = []
    sablon = oku_gri("sablon_konveyor.png")
    gt = oku_json("konveyor_zor_dogru_cevap.json")

    # --- 1. Eşik taraması --------------------------------------------------
    sonuc = esik_taramasi(sablon, gt, rapor)
    kacma = next((e for e, _, r in sonuc if r["kacan"] > 0), None)
    pul_son = max((e for e, _, r in sonuc if r["square"] > 0), default=None)
    somun_son = max((e for e, _, r in sonuc if r["hex"] > 0), default=None)
    temiz = [float(e) for e, _, r in sonuc
             if r["kacan"] == 0 and r["square"] == 0 and r["hex"] == 0 and r["yanlis"] == 0]
    rapor.append(f"\nHedef parçaların kaçmaya başladığı ilk eşik : {float(kacma)}")
    rapor.append(f"Kare pulların sayıldığı en yüksek eşik      : {float(pul_son)}")
    rapor.append(f"Somunların sayıldığı en yüksek eşik         : {float(somun_son)}")
    rapor.append(f"Hatasız sayım veren eşikler                 : {temiz}")

    # --- 2. Kare bazlı skor dağılımı ------------------------------------------
    sk = kare_bazli_skorlar(sablon, "konveyor_zor.mp4", "konveyor_zor_kare_kutulari.json")
    rapor.append("\nKare bazlı skor dağılımı (her karede nesnenin gerçek merkezindeki TM_CCOEFF_NORMED):")
    rapor.append(f"{'tür':14s} {'n':>5s} {'min':>6s} {'%5':>6s} {'medyan':>7s} {'%95':>6s} {'max':>6s}")
    for tur, v in sk.items():
        rapor.append(f"{TUR_AD[tur]:14s} {len(v):5d} {v.min():6.3f} {np.percentile(v, 5):6.3f} "
                     f"{np.median(v):7.3f} {np.percentile(v, 95):6.3f} {v.max():6.3f}")

    fig, ax = plt.subplots(figsize=(11, 5))
    bins = np.linspace(0.3, 1.0, 71)
    renk = {"hedef": "#2a9d8f", "square": "#e76f51", "hex": "#6c5ce7"}
    for tur, v in sk.items():
        ax.hist(v, bins=bins, alpha=0.65, label=f"{TUR_AD[tur]} (n={len(v)})", color=renk[tur])
    for e in (0.5, 0.6, 0.7, 0.8, 0.9):
        ax.axvline(e, color="gray", ls=":", lw=1)
    ax.set_xlabel("TM_CCOEFF_NORMED skoru (nesne merkezinde, kare bazlı)")
    ax.set_ylabel("kare sayısı")
    ax.set_title("konveyor_zor: nesne türüne göre şablon skoru dağılımı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SONUC / "g5_skor_dagilimi.png", dpi=90)
    plt.close(fig)

    # --- 3. Fikstür şablonu videoda --------------------------------------------
    fikstur_sablon = oku_gri("sablon_parca.png")
    sk_f = kare_bazli_skorlar(fikstur_sablon, "konveyor_zor.mp4",
                              "konveyor_zor_kare_kutulari.json")
    sk_f_kolay = kare_bazli_skorlar(fikstur_sablon, "konveyor_kolay.mp4",
                                    "konveyor_kolay_kare_kutulari.json")
    sk_k_kolay = kare_bazli_skorlar(sablon, "konveyor_kolay.mp4",
                                    "konveyor_kolay_kare_kutulari.json")
    rapor.append("\nFikstür şablonu (sablon_parca.png) videoda, hedef parça merkezindeki skor:")
    rapor.append(f"  kolay video: medyan {np.median(sk_f_kolay['hedef']):.3f}, "
                 f"max {sk_f_kolay['hedef'].max():.3f}   "
                 f"(konveyör şablonu ile medyan {np.median(sk_k_kolay['hedef']):.3f})")
    rapor.append(f"  zor video  : hedef min {sk_f['hedef'].min():.3f}, medyan {np.median(sk_f['hedef']):.3f}, "
                 f"kare pul max {sk_f['square'].max():.3f}, "
                 f"somun max {sk_f['hex'].max():.3f}")
    rapor.append("\nFikstür şablonu ile sayım:")
    rapor.append("| Video | Eşik | Sayım | Doğru hedef | Kaçan | Yanlış (pul/somun/diğer) |")
    rapor.append("|---|---|---|---|---|---|")
    for vad in ("kolay", "zor"):
        g = oku_json(f"konveyor_{vad}_dogru_cevap.json")
        for e in (0.4, 0.5, 0.6, 0.7, 0.8):
            sayi, kareler = video_say(f"konveyor_{vad}.mp4", fikstur_sablon, e)
            r = gecisleri_esle(kareler, g["gecisler"])
            rapor.append(f"| {vad} | {e:.1f} | {sayi} | {r['hedef']} | {r['kacan']} | "
                         f"{r['square']}/{r['hex']}/{r['yanlis']} |")

    # İki şablonu ve sahnedeki gerçek parçayı yan yana göster
    cap = cv2.VideoCapture(str(VERI / "konveyor_kolay.mp4"))
    kutular = oku_json("konveyor_kolay_kare_kutulari.json")["kareler"]
    for i, n in enumerate(kutular):
        ok, kare = cap.read()
        if n and 400 < n[0]["merkez_xy"][0] < 560:
            cx, cy = map(int, n[0]["merkez_xy"])
            sahne = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)[cy - 33:cy + 33, cx - 33:cx + 33]
            break
    cap.release()
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    for a, (b, im) in zip(ax[:3], [("sablon_parca.png\n(fikstürden kırpılmış, 68x68)", fikstur_sablon),
                                   ("sablon_konveyor.png\n(banttan kırpılmış, 66x66)", sablon),
                                   (f"videodaki parça\n(kare {i}, 66x66)", sahne)]):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(b)
        a.axis("off")
    bins = np.linspace(-0.2, 1.0, 61)
    ax[3].hist(sk_k_kolay["hedef"], bins=bins, alpha=0.7, label="konveyör şablonu", color="#2a9d8f")
    ax[3].hist(sk_f_kolay["hedef"], bins=bins, alpha=0.7, label="fikstür şablonu", color="#e76f51")
    ax[3].set_title("kolay video: hedef parça skoru")
    ax[3].set_xlabel("TM_CCOEFF_NORMED")
    ax[3].legend()
    fig.tight_layout()
    fig.savefig(SONUC / "g5_fikstur_sablonu_videoda.png", dpi=90)
    plt.close(fig)

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g5_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
