"""Görev 3 - Kendi eşleştirme fonksiyonlarımız: my_ssd ve my_ncc (NumPy).

my_ssd(I, T)  ->  sum (I - T)^2                         (= cv2.TM_SQDIFF)
my_ncc(I, T)  ->  sum (I-Iort)(T-Tort) /
                  sqrt(sum (I-Iort)^2 * sum (T-Tort)^2)  (= cv2.TM_CCOEFF_NORMED)

İkisi de pencere toplamlarını integral görüntü (cumsum) ile, I*T çapraz
terimini de sliding_window_view + einsum ile hesaplar. Böylece Python
döngüsü yoktur:
    SSD = sum(I^2) - 2 sum(I*T) + sum(T^2)
    NCC = sum(I*T') / sqrt( sum(T'^2) * (sum(I^2) - sum(I)^2 / n) ),  T' = T - Tort
(T' sıfır ortalamalı olduğu için sum(Iort * T') = 0 olur, I'yı ayrıca
ortalamadan çıkarmaya gerek kalmaz.)

Karşılaştırma: OpenCV çıktısıyla en büyük / ortalama mutlak fark ve süre.
Sonra iki fonksiyon fikstur_B (eğimli ışık) üzerinde denenir.

Çıktılar: sonuclar/g3_karsilastirma.png, sonuclar/g3_fikstur_B.png, g3_rapor.txt
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from tm_ortak import SONUC, esik_nms, gt_durum, oku_gri, oku_json  # noqa: E402


# ---------------------------------------------------------------------------
# Kendi fonksiyonlarımız
# ---------------------------------------------------------------------------
def _pencere_toplami(A, h, w):
    """Integral görüntü ile her (h x w) pencerenin toplamı.
    Çıktı boyutu: (H-h+1, W-w+1)."""
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), np.float64)
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]


def _capraz_korelasyon(I, T):
    """Her konum için sum(I_pencere * T).

    Korelasyon teoremi: korelasyon = IFFT( FFT(I) * eşlenik(FFT(T)) ).
    Doğrudan hesap 463*683 konum * 68*68 çarpım = 1.5 milyar işlem eder.
    FFT ile O(N log N) olur. Döngüsel sarmayı önlemek için T sıfırla
    I boyutuna doldurulur; geçerli (valid) bölge kırpılır."""
    H, W = I.shape
    h, w = T.shape
    FI = np.fft.rfft2(I)
    FT = np.fft.rfft2(T, s=(H, W))
    kor = np.fft.irfft2(FI * np.conj(FT), s=(H, W))
    return kor[:H - h + 1, :W - w + 1]


def _capraz_korelasyon_dogrudan(I, T):
    """Aynı hesap, sliding_window_view ile tanımdaki gibi (yavaş, sadece
    küçük kesitlerde doğrulama için)."""
    pencereler = sliding_window_view(I, T.shape)          # (H', W', h, w) görünüm
    return np.einsum("ijkl,kl->ij", pencereler, T)


def my_ssd(I, T):
    I = I.astype(np.float64)
    T = T.astype(np.float64)
    h, w = T.shape
    return (_pencere_toplami(I * I, h, w)
            - 2.0 * _capraz_korelasyon(I, T)
            + (T * T).sum())


def my_ncc(I, T, eps=1e-12):
    I = I.astype(np.float64)
    T = T.astype(np.float64)
    h, w = T.shape
    n = h * w
    Tp = T - T.mean()                                     # sıfır ortalamalı şablon
    pay = _capraz_korelasyon(I, Tp)
    s1 = _pencere_toplami(I, h, w)
    s2 = _pencere_toplami(I * I, h, w)
    var_I = np.maximum(s2 - s1 * s1 / n, 0.0)             # n * pencere varyansı
    payda = np.sqrt(var_I * (Tp * Tp).sum())
    return pay / (payda + eps)


def my_ssd_dongu(I, T):
    """Ders anlatımındaki tanımın birebir hali (yavaş). Sadece doğrulama ve
    süre karşılaştırması için küçük bir bölgede kullanılır."""
    I = I.astype(np.float64)
    T = T.astype(np.float64)
    h, w = T.shape
    R = np.empty((I.shape[0] - h + 1, I.shape[1] - w + 1))
    for y in range(R.shape[0]):
        for x in range(R.shape[1]):
            R[y, x] = ((I[y:y + h, x:x + w] - T) ** 2).sum()
    return R


def sure(f, *a, tekrar=3):
    en_iyi = 1e9
    for _ in range(tekrar):
        t0 = time.perf_counter()
        r = f(*a)
        en_iyi = min(en_iyi, time.perf_counter() - t0)
    return r, en_iyi * 1000


# ---------------------------------------------------------------------------
def fikstur_B_denemesi(rapor):
    """my_ssd ve my_ncc'yi eğimli ışıklı fikstur_B'de dener.
    Her doğru cep için cebin çevresindeki en iyi skoru alır. Ölçülen şey,
    doğru cepler ile diğer her şey arasında TEK bir eşik koyulabiliyor mu."""
    gri = oku_gri("fikstur_B.png")
    T = oku_gri("sablon_parca.png")
    h, w = T.shape
    gt = oku_json("fikstur_B_dogru_cevap.json")
    ssd = my_ssd(gri, T)
    ncc = my_ncc(gri, T)

    def cep_skoru(harita, cx, cy, en_iyi):
        x0, y0 = cx - w // 2, cy - h // 2
        p = harita[y0 - 4:y0 + 5, x0 - 4:x0 + 5]
        return en_iyi(p)

    satirlar = []
    for c in gt["cepler"]:
        cx, cy = c["merkez_xy"]
        satirlar.append((c["satir"], c["sutun"], gt_durum(c), cx,
                         cep_skoru(ssd, cx, cy, np.min),
                         cep_skoru(ncc, cx, cy, np.max)))

    dogru = [s for s in satirlar if s[2] == "dogru"]
    diger = [s for s in satirlar if s[2] != "dogru"]
    rapor.append("\n=== fikstur_B üzerinde my_ssd ve my_ncc")
    rapor.append("cep    durum       x    my_ssd (küçük iyi)   my_ncc (büyük iyi)")
    for s in sorted(satirlar, key=lambda s: s[4]):
        rapor.append(f"({s[0]},{s[1]})  {s[2]:10s} {s[3]:4d}   {s[4]:14.0f}      {s[5]:8.3f}")

    ssd_en_kotu_dogru = max(s[4] for s in dogru)
    ssd_en_iyi_diger = min(s[4] for s in diger)
    ncc_en_kotu_dogru = min(s[5] for s in dogru)
    ncc_en_iyi_diger = max(s[5] for s in diger)
    rapor.append(f"\nSSD: en kötü doğru cep {ssd_en_kotu_dogru:.0f}, "
                 f"en iyi doğru-olmayan cep {ssd_en_iyi_diger:.0f}  -> "
                 f"{'ayrılabilir' if ssd_en_kotu_dogru < ssd_en_iyi_diger else 'TEK EŞİKLE AYRILAMAZ'}")
    rapor.append(f"NCC: en kötü doğru cep {ncc_en_kotu_dogru:.3f}, "
                 f"en iyi doğru-olmayan cep {ncc_en_iyi_diger:.3f}  -> "
                 f"{'ayrılabilir' if ncc_en_kotu_dogru > ncc_en_iyi_diger else 'TEK EŞİKLE AYRILAMAZ'}")
    oran = max(s[4] for s in dogru) / min(s[4] for s in dogru)
    rapor.append(f"SSD doğru cepler arası en büyük / en küçük oranı: {oran:.1f}x "
                 f"(NCC için: {max(s[5] for s in dogru):.3f} / {ncc_en_kotu_dogru:.3f})")

    # Görselleştirme: skor haritaları + en iyi 17 tespit (NMS ile)
    n = sum(1 for s in satirlar if s[2] == "dogru")
    renkli = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    fig, ax = plt.subplots(2, 2, figsize=(16, 11))
    for j, (ad, harita) in enumerate([("my_ssd", ssd), ("my_ncc", ncc)]):
        iyi = -harita if ad == "my_ssd" else harita
        iyi = (iyi - iyi.min()) / (iyi.max() - iyi.min())   # 0..1, büyük = iyi
        # en iyi n tepe: düşük eşik + NMS, sonra skora göre sırala
        tum = esik_nms(iyi, np.percentile(iyi, 97), w, h)
        tum = sorted(tum, key=lambda t: -t[4])[:n]
        img = renkli.copy()
        isabet = 0
        for x, y, _, _, _ in tum:
            mx, my = x + w // 2, y + h // 2
            c = min(satirlar, key=lambda s: np.hypot(gt["cepler"][s[0] * 6 + s[1]]["merkez_xy"][0] - mx,
                                                     gt["cepler"][s[0] * 6 + s[1]]["merkez_xy"][1] - my))
            cxy = gt["cepler"][c[0] * 6 + c[1]]["merkez_xy"]
            ok = c[2] == "dogru" and np.hypot(cxy[0] - mx, cxy[1] - my) < 10
            isabet += ok
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0) if ok else (0, 0, 255), 3)
        rapor.append(f"{ad}: en iyi {n} tespitten {isabet} tanesi doğru cepte")
        ax[0, j].imshow(harita, cmap="jet")
        ax[0, j].set_title(f"{ad} skor haritası", fontsize=13)
        ax[1, j].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax[1, j].set_title(f"{ad}: en iyi {n} tespit, {isabet} doğru "
                           f"(yeşil doğru, kırmızı yanlış)", fontsize=13)
        for a in ax[:, j]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(SONUC / "g3_fikstur_B.png", dpi=75)
    plt.close(fig)


def main():
    rapor = []
    I = oku_gri("fikstur_A.png")
    T = oku_gri("sablon_parca.png")

    cv_ssd, t_cv_ssd = sure(cv2.matchTemplate, I, T, cv2.TM_SQDIFF)
    cv_ncc, t_cv_ncc = sure(cv2.matchTemplate, I, T, cv2.TM_CCOEFF_NORMED)
    m_ssd, t_m_ssd = sure(my_ssd, I, T)
    m_ncc, t_m_ncc = sure(my_ncc, I, T)

    # Döngülü sürüm: 120x120'lik küçük bir kesitte (53x53 konum) doğrulama
    kesit = I[40:160, 40:160]
    d_ssd, t_d = sure(my_ssd_dongu, kesit, T, tekrar=1)
    toplam_konum = m_ssd.size
    t_d_tahmin = t_d / d_ssd.size * toplam_konum

    def fark(a, b):
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        return d.max(), d.mean()

    rapor.append(f"Görüntü {I.shape[1]}x{I.shape[0]}, şablon {T.shape[1]}x{T.shape[0]}, "
                 f"skor haritası {m_ssd.shape[1]}x{m_ssd.shape[0]} = {toplam_konum} konum")
    rapor.append(f"\n{'Fonksiyon':28s} {'süre (ms)':>10s} {'en büyük fark':>15s} "
                 f"{'ort. fark':>12s} {'göreli fark':>12s}  minMaxLoc aynı mı")
    for ad, mine, ref, tm, tr, en_iyi in [
            ("my_ssd vs TM_SQDIFF", m_ssd, cv_ssd, t_m_ssd, t_cv_ssd, "min"),
            ("my_ncc vs TM_CCOEFF_NORMED", m_ncc, cv_ncc, t_m_ncc, t_cv_ncc, "max")]:
        mx, ort = fark(mine, ref)
        goreli = mx / (np.abs(ref).max() + 1e-12)
        if en_iyi == "min":
            ayni = np.unravel_index(mine.argmin(), mine.shape) == np.unravel_index(ref.argmin(), ref.shape)
            # eşit skorlu birden fazla parça olduğu için konumdaki skorları da kıyasla
            ayni = ayni or np.isclose(mine.min(), ref.min(), rtol=1e-3)
        else:
            ayni = np.unravel_index(mine.argmax(), mine.shape) == np.unravel_index(ref.argmax(), ref.shape)
            ayni = ayni or np.isclose(mine.max(), ref.max(), atol=1e-4)
        rapor.append(f"{ad:28s} {tm:10.1f} {mx:15.4g} {ort:12.4g} {goreli:12.2e}  {ayni}")
        rapor.append(f"{'  (OpenCV)':28s} {tr:10.1f}   -> OpenCV {tm / tr:.0f}x daha hızlı")
    rapor.append(f"\nmy_ssd_dongu (çift for döngüsü): {d_ssd.size} konum {t_d:.0f} ms, "
                 f"tüm görüntü için tahmini {t_d_tahmin / 1000:.1f} s. "
                 f"Vektörel sürümle en büyük fark: "
                 f"{np.abs(d_ssd - my_ssd(kesit, T)).max():.3g}")

    # Fark haritaları
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    for r, (ad, mine, ref) in enumerate([("SSD", m_ssd, cv_ssd), ("NCC", m_ncc, cv_ncc)]):
        for c, (baslik, g) in enumerate([(f"my_{ad.lower()}", mine),
                                         (f"OpenCV {'TM_SQDIFF' if ad == 'SSD' else 'TM_CCOEFF_NORMED'}", ref),
                                         ("|fark|", np.abs(mine - ref.astype(np.float64)))]):
            im = ax[r, c].imshow(g, cmap="jet" if c < 2 else "magma")
            ax[r, c].set_title(baslik, fontsize=13)
            ax[r, c].axis("off")
            plt.colorbar(im, ax=ax[r, c], fraction=0.035)
    fig.suptitle("Görev 3 - kendi fonksiyonlarımız ile OpenCV (fikstur_A)", fontsize=15)
    fig.tight_layout()
    fig.savefig(SONUC / "g3_karsilastirma.png", dpi=75)
    plt.close(fig)

    fikstur_B_denemesi(rapor)

    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g3_rapor.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
