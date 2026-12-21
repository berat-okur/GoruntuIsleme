"""Hafta 9 Ödev - Görev 1 için sentetik test videosu.

Web kamerası olmayan bir ortamda algoritmayı sınamak ve sonucu sayısal olarak
ölçmek için yapılmıştır. Gerçek kamerada program aynı şekilde çalışır
(./gorev_1/gorev_1 0).

Sahne:
  - Arka plan: kahve.png (scikit-image 'coffee', CC0) 640x480'e ölçeklenmiş.
    Ahşap masa ve kahve ten rengine yakın tonlardadır. Ten tespiti bütün karede
    yapılırsa bu bölgeler yanlışlıkla ten sayılır; ödev tespiti sadece hareketli
    ROI içinde istediği için bu bölgeler bilerek bırakılmıştır.
  - Hareket eden "kişi": sentetik bir figür. Ten renginde yüz (gölgeli, dokulu)
    ve el, koyu saç, mavi gömlek. Gerçek bir kişinin fotoğrafı kullanılmadı.
  - Kare 0-19: kimse hareket etmiyor (figür solda duruyor).
    Kare 20-139: figür sağa yürüyor, sonra geri dönüyor.
    Kare 140-159: figür yine duruyor.
  - Kameradaki gibi her kareye küçük Gauss gürültüsü eklenir.

Çıktılar (bu klasöre):
  test_videosu.avi          : 160 kare, 20 fps, MJPG
  test_videosu_gercek.csv   : her kare için figürün gerçek kutusu, ten kutusu ve hareket edip etmediği
  test_videosu_ten.yml.gz   : her karenin gerçek ten maskesi (m0, m1, ...): ten tespitinin doğruluğu için

Çalıştırma: python3 test_videosu_uret.py   (gereken: numpy, opencv-python)
"""
import csv
import math
import os

import cv2
import numpy as np

KLASOR = os.path.dirname(os.path.abspath(__file__))
W, H, KARE, FPS = 640, 480, 160, 20
rng = np.random.default_rng(9)


def figur_ciz(img, cx, cy, kol_aci):
    """Figürü (cx, cy) baş merkezi olacak şekilde çizer. Dönen: (kutu, ten maskesi)."""
    maske_ten = np.zeros(img.shape[:2], np.uint8)
    katman = img.copy()
    # gövde: mavi gömlek (ten değil)
    cv2.ellipse(katman, (cx, cy + 120), (70, 75), 0, 180, 360, (150, 80, 30), cv2.FILLED)
    cv2.rectangle(katman, (cx - 70, cy + 120), (cx + 70, cy + 200), (150, 80, 30), cv2.FILLED)
    # boyun ve yüz (ten)
    cv2.rectangle(maske_ten, (cx - 14, cy + 30), (cx + 14, cy + 60), 255, cv2.FILLED)
    cv2.ellipse(maske_ten, (cx, cy), (38, 50), 0, 0, 360, 255, cv2.FILLED)
    # kol: gömlek kolu + el (ten), sallanıyor
    ex = int(cx + 70 + 55 * math.cos(kol_aci))
    ey = int(cy + 110 - 55 * math.sin(kol_aci))
    cv2.line(katman, (cx + 60, cy + 95), (ex, ey), (150, 80, 30), 22)
    cv2.circle(maske_ten, (ex, ey), 17, 255, cv2.FILLED)
    # ten rengi: gölgeli ve dokulu (BGR yaklaşık 120,150,205)
    yy, xx = np.mgrid[0:H, 0:W]
    # yüzde kenarlara doğru, elde elin kenarına doğru hafif gölge (en az %75 parlaklık)
    golge = np.clip(1.0 - 0.18 * np.minimum(((xx - cx) / 45.0) ** 2, ((xx - ex) / 20.0) ** 2), 0.75, 1.0)
    ten = np.stack([118 * golge, 148 * golge, 205 * golge], -1) + rng.normal(0, 6, (H, W, 3))
    ten = np.clip(ten, 0, 255).astype(np.uint8)
    katman[maske_ten > 0] = ten[maske_ten > 0]
    # saç (ten değil), yüzün üst kısmını örter
    cv2.ellipse(katman, (cx, cy - 22), (42, 32), 0, 180, 360, (30, 35, 45), cv2.FILLED)
    cv2.ellipse(maske_ten, (cx, cy - 22), (42, 32), 0, 180, 360, 0, cv2.FILLED)
    # gözler ve ağız (ten değil)
    for dx in (-14, 14):
        cv2.circle(katman, (cx + dx, cy - 2), 4, (40, 30, 30), cv2.FILLED)
        cv2.circle(maske_ten, (cx + dx, cy - 2), 4, 0, cv2.FILLED)
    cv2.ellipse(katman, (cx, cy + 22), (12, 5), 0, 0, 180, (60, 60, 160), 2)
    img[:] = katman
    ys, xs = np.nonzero(maske_ten)
    ten_kutu = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    x0, y0 = cx - 75, cy - 55
    x1, y1 = max(cx + 75, ex + 18), min(H - 1, cy + 200)
    return (x0, y0, x1 - x0, y1 - y0), ten_kutu, maske_ten


def main():
    arka = cv2.imread(os.path.join(KLASOR, "kahve.png"))
    arka = cv2.resize(arka, (W, H), interpolation=cv2.INTER_AREA)
    yazar = cv2.VideoWriter(os.path.join(KLASOR, "test_videosu.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    satirlar = []
    fs = cv2.FileStorage(os.path.join(KLASOR, "test_videosu_ten.yml.gz"), cv2.FILE_STORAGE_WRITE)
    for k in range(KARE):
        if k < 20:
            t = 0.0
        elif k < 140:
            t = (k - 20) / 119.0
        else:
            t = 1.0
        # 0 -> 1: sağa git ve geri dön (sinüsle), hafif yukarı aşağı salınım
        konum = math.sin(math.pi * t)
        cx = int(130 + 380 * konum)
        cy = int(170 + 10 * math.sin(4 * math.pi * t))
        kol = 0.6 * math.sin(6 * math.pi * t) if 20 <= k < 140 else 0.0
        kare = arka.copy()
        kutu, ten_kutu, ten_maske = figur_ciz(kare, cx, cy, kol)
        fs.write("m%d" % k, ten_maske)
        kare = np.clip(kare.astype(np.float32) + rng.normal(0, 2.0, kare.shape), 0, 255).astype(np.uint8)
        yazar.write(kare)
        hareket = 1 if 20 < k < 140 else 0   # k = 20 ile 21 arasında ilk yer değiştirme
        satirlar.append([k, *kutu, *ten_kutu, hareket])
    yazar.release()
    fs.release()
    with open(os.path.join(KLASOR, "test_videosu_gercek.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kare", "x", "y", "w", "h", "ten_x", "ten_y", "ten_w", "ten_h", "hareket"])
        w.writerows(satirlar)
    print("test_videosu.avi ve test_videosu_gercek.csv yazildi")


if __name__ == "__main__":
    main()
