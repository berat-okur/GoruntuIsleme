"""Hafta 12 - Template Matching ortak yardımcı fonksiyonları.

Bütün görev betikleri bu modülü kullanır:
  - veri / sonuç klasörlerinin yolu
  - eşik + cv2.dnn.NMSBoxes ile çoklu tespit
  - fikstür ceplerinin durumunu sınıflandırma ve doğru cevapla karşılaştırma
  - videoda parça takibi ve x = 480 çizgisinden geçiş sayımı
"""
from pathlib import Path
import json

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri"
SONUC = KOK / "sonuclar"
SONUC.mkdir(exist_ok=True)

SAYIM_X = 480          # sayım çizgisi
BANT_HIZI = 6          # piksel / kare (BENIOKU.txt)


def oku_gri(ad):
    img = cv2.imread(str(VERI / ad), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(VERI / ad)
    return img


def oku_renkli(ad):
    img = cv2.imread(str(VERI / ad), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(VERI / ad)
    return img


def oku_json(ad):
    with open(VERI / ad, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Eşik + NMS
# ---------------------------------------------------------------------------
def esik_nms(skor, esik, w, h, nms_esik=0.3):
    """TM_CCOEFF_NORMED gibi 'büyük = iyi' bir skor haritasında eşik üstü
    noktaları kutuya çevirir ve NMSBoxes ile üst üste binenleri eler.

    Dönüş: [(x, y, w, h, skor), ...]  (x, y sol üst köşe)
    """
    ys, xs = np.where(skor >= esik)
    if len(xs) == 0:
        return []
    kutular = [[int(x), int(y), w, h] for x, y in zip(xs, ys)]
    skorlar = [float(skor[y, x]) for x, y in zip(xs, ys)]
    idx = cv2.dnn.NMSBoxes(kutular, skorlar, esik, nms_esik)
    idx = np.array(idx).flatten()
    return [(*kutular[i], skorlar[i]) for i in idx]


# ---------------------------------------------------------------------------
# Fikstür cepleri
# ---------------------------------------------------------------------------
# Fikstür geometrisi: 4 satır x 6 sütun, ilk cep (100, 100), adım 110 piksel.
# Bu bilgi fikstürün mekanik çizimidir; doğru cevap dosyasındaki "durum"
# alanı sınıflandırmada KULLANILMAZ, sadece karşılaştırmada kullanılır.
SATIR, SUTUN, ILK, ADIM = 4, 6, 100, 110


def cep_merkezleri():
    return [(s, c, ILK + c * ADIM, ILK + s * ADIM)
            for s in range(SATIR) for c in range(SUTUN)]


def gt_durum(cep):
    """Doğru cevap dosyasındaki durumu rapordaki 4 sınıfa çevirir."""
    if cep["durum"] == "bos":
        return "bos"
    if cep["durum"] == "kusurlu":
        return "kusurlu"
    if "aci_derece" in cep:
        return "ters/egik"
    return "dogru"


def cep_dolu_mu(gri, cx, cy, r=22):
    """Boş cep koyu ve düz bir disktir. Dolu cepte parlak parça gövdesi var.
    Cebin ortasındaki halkanın (delik hariç) parlaklığını, cebin hemen
    dışındaki plakanın parlaklığıyla kıyaslar. Böylece eğimli ışıktan
    etkilenmez (iki bölge de aynı ışığı görür)."""
    yy, xx = np.ogrid[:gri.shape[0], :gri.shape[1]]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    halka = gri[(d2 >= 12 ** 2) & (d2 <= r ** 2)].astype(np.float32)
    plaka = gri[(d2 >= 38 ** 2) & (d2 <= 45 ** 2)].astype(np.float32)
    return np.median(halka) > np.median(plaka) + 10


def merkez_delik_var_mi(gri, cx, cy):
    """Doğru parçanın ortasında koyu bir delik vardır (r ~ 8 px).
    Delik içi, delik çevresindeki parlak gövdeden belirgin koyu olmalıdır."""
    yy, xx = np.ogrid[:gri.shape[0], :gri.shape[1]]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ic = gri[d2 <= 4 ** 2].astype(np.float32)
    dis = gri[(d2 >= 13 ** 2) & (d2 <= 17 ** 2)].astype(np.float32)
    return np.median(ic) < np.median(dis) - 30


def aci_bul(gri, sablon, cx, cy, aralik=45, adim=1.0, r=60):
    """Cebin çevresini -aralik..+aralik derece döndürüp şablonla eşleştirir.
    En yüksek TM_CCOEFF_NORMED skorunu veren açıyı döndürür.
    Şablon yerine görüntü parçası döndürülür. Böylece şablonun köşelerinde
    dönme sonucu siyah üçgenler oluşmaz."""
    h, w = sablon.shape
    roi = gri[cy - r:cy + r, cx - r:cx + r]
    en_iyi = (-1.0, 0.0)
    for a in np.arange(-aralik, aralik + 1e-6, adim):
        M = cv2.getRotationMatrix2D((r, r), float(a), 1.0)
        don = cv2.warpAffine(roi, M, (2 * r, 2 * r),
                             borderMode=cv2.BORDER_REFLECT)
        parca = don[r - h // 2 - 6:r + h // 2 + 6, r - w // 2 - 6:r + w // 2 + 6]
        s = float(cv2.matchTemplate(parca, sablon, cv2.TM_CCOEFF_NORMED).max())
        en_iyi = max(en_iyi, (s, float(a)))
    return en_iyi  # (skor, açı)


def cepleri_siniflandir(gri, tespitler, w, h, sablon=None, mesafe=15,
                        aci_toleransi=3.0):
    """Her cebi 'dogru', 'bos', 'ters/egik', 'kusurlu' olarak etiketler.

    1. Cebe yakın (merkezler arası < mesafe) bir şablon tespiti varsa:
       - merkez deliği yoksa 'kusurlu'
       - sablon verildiyse açı da ölçülür; |açı| >= aci_toleransi ise 'ters/egik'
       - aksi halde 'dogru'
    2. Tespit yoksa: cep boşsa 'bos'; doluysa ve delik yoksa 'kusurlu';
       aksi halde parça var ama şablona benzemiyor: 'ters/egik'.

    sablon=None verilirse sadece eşik + NMS + boş/delik kontrolü yapılır
    (saf template matching davranışını görmek için).
    """
    merkezler = [(x + w / 2, y + h / 2, s) for x, y, _, _, s in tespitler]
    sonuc = []
    for s, c, cx, cy in cep_merkezleri():
        yakin = [m for m in merkezler
                 if np.hypot(m[0] - cx, m[1] - cy) < mesafe]
        skor = max((m[2] for m in yakin), default=None)
        dolu = cep_dolu_mu(gri, cx, cy)
        delik = merkez_delik_var_mi(gri, cx, cy)
        aci = None
        if dolu and sablon is not None:
            aci = aci_bul(gri, sablon, cx, cy)[1]
        if yakin:
            if not delik:
                durum = "kusurlu"
            elif aci is not None and abs(aci) >= aci_toleransi:
                durum = "ters/egik"
            else:
                durum = "dogru"
        elif not dolu:
            durum = "bos"
        elif not delik:
            durum = "kusurlu"
        else:
            durum = "ters/egik"
        sonuc.append(dict(satir=s, sutun=c, merkez=(cx, cy), durum=durum,
                          skor=skor, aci=aci))
    return sonuc


def karsilastir(tahmin, gt_json):
    """Tahmin edilen cep durumlarını doğru cevapla karşılaştırır."""
    gt = {(c["satir"], c["sutun"]): gt_durum(c) for c in gt_json["cepler"]}
    hatalar = []
    for t in tahmin:
        g = gt[(t["satir"], t["sutun"])]
        if g != t["durum"]:
            hatalar.append(((t["satir"], t["sutun"]), t["durum"], g))
    return len(tahmin) - len(hatalar), hatalar


# ---------------------------------------------------------------------------
# Video: takip + çizgi geçiş sayımı
# ---------------------------------------------------------------------------
class CizgiSayaci:
    """Basit en yakın komşu takibi.

    Parçalar sağa sabit hızla gider. Her iz bir sonraki karede
    x + BANT_HIZI civarında beklenir. Bir izin merkezi bir karede
    x < SAYIM_X iken sonraki eşleşmede x >= SAYIM_X olursa bir kez sayılır.
    """

    def __init__(self, max_mesafe=25, max_kayip=5):
        self.izler = {}          # id -> dict(x, y, kayip, sayildi)
        self.sonraki_id = 0
        self.max_mesafe = max_mesafe
        self.max_kayip = max_kayip
        self.sayi = 0
        self.gecis_kareleri = []

    def guncelle(self, merkezler, kare_no):
        tahmin = {i: (iz["x"] + BANT_HIZI * (iz["kayip"] + 1), iz["y"])
                  for i, iz in self.izler.items()}
        # açgözlü eşleştirme: en yakın çiftlerden başla
        ciftler = sorted(
            (np.hypot(mx - px, my - py), i, j)
            for i, (px, py) in tahmin.items()
            for j, (mx, my) in enumerate(merkezler))
        kullanilan_iz, kullanilan_m = set(), set()
        for d, i, j in ciftler:
            if d > self.max_mesafe or i in kullanilan_iz or j in kullanilan_m:
                continue
            kullanilan_iz.add(i)
            kullanilan_m.add(j)
            iz = self.izler[i]
            yeni_x, yeni_y = merkezler[j]
            if not iz["sayildi"] and iz["x"] < SAYIM_X <= yeni_x:
                iz["sayildi"] = True
                self.sayi += 1
                self.gecis_kareleri.append(kare_no)
            iz.update(x=yeni_x, y=yeni_y, kayip=0)
        # eşleşmeyen izler yaşlanır
        for i in list(self.izler):
            if i not in kullanilan_iz:
                self.izler[i]["kayip"] += 1
                if self.izler[i]["kayip"] > self.max_kayip:
                    del self.izler[i]
        # eşleşmeyen tespitler yeni iz olur
        for j, (mx, my) in enumerate(merkezler):
            if j not in kullanilan_m:
                self.izler[self.sonraki_id] = dict(
                    x=mx, y=my, kayip=0, sayildi=mx >= SAYIM_X)
                self.sonraki_id += 1


def gecisleri_esle(bulunan, gt_gecisler, tolerans=3):
    """Bulunan geçiş karelerini doğru cevaptaki geçişlerle eşler.

    Dönüş: dict(hedef=..., square=..., hex=..., yanlis=..., kacan=...)
      hedef/square/hex: o türden kaç nesne sayıldı
      yanlis: hiçbir gerçek geçişle eşleşmeyen sayım
      kacan: sayılmayan hedef parça sayısı
    """
    kalan = list(gt_gecisler)
    sonuc = dict(hedef=0, square=0, hex=0, yanlis=0)
    for k in bulunan:
        aday = [g for g in kalan if abs(g["kare"] - k) <= tolerans]
        if not aday:
            sonuc["yanlis"] += 1
            continue
        g = min(aday, key=lambda g: abs(g["kare"] - k))
        kalan.remove(g)
        sonuc[g["tur"]] += 1
    toplam_hedef = sum(1 for g in gt_gecisler if g["tur"] == "hedef")
    sonuc["kacan"] = toplam_hedef - sonuc["hedef"]
    return sonuc


def video_say(video_ad, sablon_gri, esik, cikti_ad=None, nms_esik=0.3):
    """Videoyu kare kare tarar, TM_CCOEFF_NORMED + eşik + NMS ile parçaları
    bulur, x = 480 çizgisini geçenleri sayar. cikti_ad verilirse sayacın
    ekranda göründüğü videoyu kaydeder."""
    cap = cv2.VideoCapture(str(VERI / video_ad))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    h, w = sablon_gri.shape
    yazici = None
    if cikti_ad:
        yazici = cv2.VideoWriter(str(SONUC / cikti_ad),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    sayac = CizgiSayaci()
    kare_no = 0
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        skor = cv2.matchTemplate(gri, sablon_gri, cv2.TM_CCOEFF_NORMED)
        tespit = esik_nms(skor, esik, w, h, nms_esik)
        merkezler = [(x + w / 2, y + h / 2) for x, y, _, _, _ in tespit]
        sayac.guncelle(merkezler, kare_no)
        if yazici is not None:
            cv2.line(kare, (SAYIM_X, 0), (SAYIM_X, H), (0, 0, 255), 2)
            for x, y, _, _, s in tespit:
                cv2.rectangle(kare, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(kare, f"{s:.2f}", (x, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.rectangle(kare, (10, 10), (330, 60), (0, 0, 0), -1)
            cv2.putText(kare, f"Sayac: {sayac.sayi}", (20, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
            cv2.putText(kare, f"kare {kare_no}  esik {esik:.2f}", (W - 260, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            yazici.write(kare)
        kare_no += 1
    cap.release()
    if yazici is not None:
        yazici.release()
    return sayac.sayi, sayac.gecis_kareleri
