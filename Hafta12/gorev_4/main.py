"""Görev 4 - Videoda parça sayımı.

konveyor_kolay.mp4 ve konveyor_zor.mp4 videolarında sablon_konveyor.png ile
her karede TM_CCOEFF_NORMED + eşik + NMSBoxes uygulanır. Tespitler basit bir
en yakın komşu izleyicisiyle kareden kareye bağlanır. Merkezi x = 480
çizgisini soldan sağa geçen her iz bir kez sayılır (ortak/tm_ortak.py ->
CizgiSayaci).

Çıktılar: sonuclar/g4_konveyor_kolay_sayim.mp4, g4_konveyor_zor_sayim.mp4,
          g4_rapor.txt
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
from tm_ortak import (SONUC, gecisleri_esle, oku_gri, oku_json,  # noqa: E402
                      video_say)

ESIK = 0.8   # gorev_5 taramasına göre zor videoda yanlış sayımın bittiği,
             # kaçırmanın henüz başlamadığı aralığın içinde


def main():
    sablon = oku_gri("sablon_konveyor.png")
    rapor = [f"Şablon: sablon_konveyor.png, yöntem TM_CCOEFF_NORMED, eşik {ESIK}, "
             f"NMS 0.3, eşleşme toleransı ±3 kare\n"]
    for ad in ("kolay", "zor"):
        gt = oku_json(f"konveyor_{ad}_dogru_cevap.json")
        t0 = time.perf_counter()
        sayi, kareler = video_say(f"konveyor_{ad}.mp4", sablon, ESIK,
                                  cikti_ad=f"g4_konveyor_{ad}_sayim.mp4")
        sure = time.perf_counter() - t0
        e = gecisleri_esle(kareler, gt["gecisler"])
        rapor.append(f"=== konveyor_{ad}.mp4")
        rapor.append(f"bulunan sayı        : {sayi}")
        rapor.append(f"doğru cevap (hedef) : {gt['cizgiyi_gecen_hedef_parca']}"
                     f"   (çizgiyi geçen diğer nesne: {gt['cizgiyi_gecen_diger_parca']})")
        rapor.append(f"eşleşme             : doğru hedef {e['hedef']}, kaçan {e['kacan']}, "
                     f"yanlış sayılan kare pul {e['square']}, somun {e['hex']}, "
                     f"eşleşmeyen {e['yanlis']}")
        rapor.append(f"geçiş kareleri      : {kareler}")
        rapor.append(f"doğru geçiş kareleri: "
                     f"{[g['kare'] for g in gt['gecisler'] if g['tur'] == 'hedef']}")
        rapor.append(f"süre                : {sure:.1f} s "
                     f"({600 / sure:.0f} kare/s, video yazma dahil)\n")
    metin = "\n".join(rapor)
    print(metin)
    (SONUC / "g4_rapor.txt").write_text(metin + "\n", encoding="utf-8")
    h264e_cevir()


def h264e_cevir():
    """OpenCV 'mp4v' (MPEG-4 Part 2) yazar. Bu biçim tarayıcıda ve GitHub'da
    oynatılmaz. ffmpeg kuruluysa videolar H.264'e çevrilir (dosya da küçülür)."""
    if shutil.which("ffmpeg") is None:
        return
    for ad in ("kolay", "zor"):
        yol = SONUC / f"g4_konveyor_{ad}_sayim.mp4"
        gecici = yol.with_suffix(".h264.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(yol),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(gecici)], check=True)
        gecici.replace(yol)


if __name__ == "__main__":
    main()
