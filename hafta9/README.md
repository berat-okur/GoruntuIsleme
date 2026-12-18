# Hafta 9 - Renkli Görüntüler

Beş görev var. Görev 1 araştırma sorusudur ve cevabı [`gorev_1/readme.md`](gorev_1/readme.md) içindedir. Görev 2–5 C++ ve OpenCV ile yazıldı. Her görevde:

- kendi kodumuzun sonucu OpenCV ile sayısal olarak karşılaştırıldı (doğrulama),
- parametrelerin ve yöntemlerin etkisi ölçüldü (analiz),
- bütün sonuçlar `sonuclar/` klasörüne yazıldı (rapor, görsel kanıt).

Haftalık ödev görevleri (hareketli ROI'de ten tespiti, kırmızı çemberli trafik işaretleri) [`../Hafta9_Odev`](../Hafta9_Odev/README.md) klasöründedir.

| Dosya | Kaynak |
|---|---|
| `veri/kahve.png` | `skimage.data.coffee()`, 600 x 400, serbest lisans (Hafta 11 ve 13 ile aynı) |

## Derleme ve Çalıştırma

C++17 ve OpenCV 4 gerekir (OpenCV 4.6 ile denendi). Programlar `hafta9` klasöründen çalıştırılmalıdır.

```bash
cd hafta9
for g in gorev_2 gorev_3 gorev_4 gorev_5; do
  g++ -std=c++17 -O2 $g/main.cpp -o $g/$g $(pkg-config --cflags --libs opencv4)
done

./gorev_2/gorev_2              # --goster eklenirse görüntüler pencerede de açılır
./gorev_3/gorev_3
./gorev_4/gorev_4
./gorev_5/gorev_5              # ./gorev_5/gorev_5 veri sonuclar kendi_fotografiniz.jpg
```

Kök klasördeki `CMakeLists.txt` de bu programları `hafta9_gorev_2` … `hafta9_gorev_5` adıyla derler. Her program bütün sonuçlarını hem ekrana hem `sonuclar/g*_rapor.txt` dosyasına yazar.

BMP dosyaları (`sonuclar/*.bmp`, 8K olanlar ~100 MB) program çalışınca üretilir ama depoya eklenmez (`.gitignore`). Depoda aynı sonuçların PNG kopyaları ve görselleri vardır.

Ortak kod `ortak/h9_ortak.hpp` içindedir:
- rapor (ekran + dosya) ve süre ölçümü,
- doğrulama ölçütleri: ortalama mutlak hata (MAE), en büyük fark, birebir aynı piksel oranı, PSNR,
- panel ve grafik çizimi.

---

## Görev 2 - 1000x1000 renkli BMP, gri tona çevirme, disk boyutu

`gorev_2/main.cpp`

1. `kahve.png` 1000x1000'e ölçeklenir ve renkli BMP olarak yazılır. Bu BMP `cv::imread` ile açılır: 1000x1000, 3 kanal, `CV_8UC3`.
2. Gri tona çevrilir: `Y = 0.299 R + 0.587 G + 0.114 B` (ITU-R BT.601), sonra BMP olarak kaydedilir. Kaydedilen dosya tekrar okununca birebir aynı çıkıyor (BMP kayıpsızdır).

### Doğrulama: elle gri dönüşüm vs `cv::cvtColor`

| Yöntem | Süre (ms) | `cvtColor` ile fark |
|---|---|---|
| `cv::cvtColor(COLOR_BGR2GRAY)` | 0.21 | - |
| elle, sabit nokta: `(B·3735 + G·19235 + R·9798 + 16384) >> 15` | 1.07 | **birebir aynı** |
| elle, kayan nokta: `0.299 R + 0.587 G + 0.114 B` | 2.42 | en büyük fark 1, pikselin %99.88'i aynı |
| `(R+G+B)/3` (karşılaştırma için) | - | MAE 5.2, en büyük fark 19 |

- OpenCV 8 bit gri dönüşümü katsayıları 2¹⁵ ile ölçeklenmiş tamsayılarla yapar. Bu katsayıları bulup elle uyguladık ve **2²⁴ = 16 777 216 BGR renginin hepsinde** `cvtColor` ile birebir aynı sonucu aldık.
- Tam katsayılarla (0.299…) yapılan hesap yuvarlama sınırındaki birkaç pikselde 1 seviye farklı.
- Ağırlıksız ortalama yeşili az, maviyi çok sayar. İnsan gözü yeşile en duyarlı olduğu için yanlış parlaklık verir.

### Disk boyutu: çözünürlük ve kanal sayısı

Sıkıştırmasız BMP = 54 bayt başlık + (gri ise 1024 bayt palet) + yükseklik × satır boyu. Satır boyu = genişlik × kanal sayısı, 4'ün katına tamamlanır (satır dolgusu).

| Boyut | Renkli: hesap = disk | Gri: hesap = disk | Dolgu (renkli / gri) |
|---|---|---|---|
| 250x250 | 188 054 | 64 078 | 500 / 500 bayt |
| 500x500 | 750 054 | 251 078 | 0 / 0 |
| 999x999 | 2 997 054 | 1 000 078 | 2 997 / 999 |
| **1000x1000** | **3 000 054** | **1 001 078** | 0 / 0 |
| 1001x1001 | 3 007 058 | 1 006 082 | 1 001 / 3 003 |
| 2000x2000 | 12 000 054 | 4 001 078 | 0 / 0 |

- Bütün durumlarda formülle hesaplanan boyut diskteki boyutla **birebir aynı**.
- Renkli/gri oranı 2.997: ham veri tam 3 kat (3 kanal / 1 kanal), gri dosyadaki palet oranı biraz düşürüyor.
- Boyut piksel sayısıyla doğrusal artar: kenar 2 katına çıkınca dosya 4 kat büyür.
- 999 px genişlikte renkli satır 2997 → 3000 bayta tamamlanır.

| Format (1000x1000) | Renkli (KB) | Gri (KB) | Oran | Geri okununca |
|---|---|---|---|---|
| BMP | 2929.7 | 977.6 | 3.00 | birebir aynı |
| PNG | 1405.5 | 475.6 | 2.96 | birebir aynı (kayıpsız) |
| JPEG kalite 95 | 285.1 | 235.2 | 1.21 | PSNR 42.1 dB (kayıplı) |
| JPEG kalite 75 | 116.3 | 99.4 | 1.17 | PSNR 37.6 dB |

BMP boyutu sadece çözünürlüğe ve kanal sayısına bağlıdır, içerikten bağımsızdır. PNG ve JPEG boyutu içeriğe bağlıdır. Renk kanalları birbiriyle ilişkili olduğu için sıkıştırma bu tekrarı kullanır ve renkli/gri oranı 3'ten küçük kalır.

![Görev 2](sonuclar/g2_panel.png)
![Boyut grafiği](sonuclar/g2_boyut_grafigi.png)

---

## Görev 3 - 8K BMP, her pikseli 2'ye bölme, hassas süre ölçümü

`gorev_3/main.cpp`

1. 7680x4320 (8K UHD) 3 kanallı görüntü oluşturulur: `kahve.png`'nin 16:9 kesiti büyütüldü, böylece her piksel farklıdır. Görüntü BMP olarak yazılır (99 532 854 bayt = 54 + 7680·4320·3).
2. BMP `cv::imread` ile açılır (75 ms).
3. Her piksel değeri 2'ye bölünür. Altı farklı yöntem denendi.
4. Sonuç BMP olarak kaydedilir (139 ms). Tekrar okununca düzenlenmiş görüntüyle birebir aynı.

**Süre ölçümü:**
- **Sadece düzenleme ölçülür; açma ve kaydetme hariçtir.**
- Saat: `std::chrono::steady_clock` (1 ns çözünürlük).
- Her yöntem önce bir kez ısınma için çalıştırılır, sonra 10 kez ölçülür.
- Girdi her ölçümden önce kopyalanır; kopyalama ölçüme girmez.
- Ölçümün kendisi `cv::getTickCount` ile ayrıca kontrol edildi ve aynı düzeyde çıktı.

| Yöntem | En kısa | Medyan | En uzun | Mpiksel/s | Referansla (tamsayı v/2) |
|---|---|---|---|---|---|
| 1) `at<Vec3b>(y,x)` döngüsü | 40.4 ms | 41.0 ms | 45.9 ms | 809 | birebir aynı |
| 2) satır işaretçisi, `v >> 1` | 32.1 ms | 32.4 ms | 38.2 ms | 1025 | birebir aynı |
| 3) sürekli bellek, tek döngü | 31.3 ms | 31.6 ms | 32.0 ms | 1049 | birebir aynı |
| 4) `cv::LUT` (arama tablosu) | 37.5 ms | 40.4 ms | 43.9 ms | 821 | birebir aynı |
| 5) `cv::parallel_for_` | 28.3 ms | 32.0 ms | 37.4 ms | 1037 | birebir aynı |
| 6) OpenCV aritmetiği `img / 2` | 22.9 ms | 23.6 ms | 26.5 ms | 1406 | %25.2 değer 1 fazla |

Bu 2 çekirdekli sanal makinede süreler çalıştırmadan çalıştırmaya ±%20 değişiyor. Önceki çalıştırmalarda yöntem 5, 22 ms ile en hızlıydı. Doğruluk sütunu her çalıştırmada aynı.

- **`at<>`** her erişimde indeks hesaplar. Satır işaretçisi satır başına adresi bir kez alır, iç döngü düz bir dizi olur.
- **Yöntem 2 ve 3** aynı işi yapar. Asıl maliyet 99.5 MB'yi okuyup yazmak: işlem basit olduğu için bellek bant genişliği belirleyici.
- **`cv::LUT`** bu işlemde basit döngüden hızlı değil: tablodan okuma, tek bir kaydırmadan pahalı. LUT karmaşık fonksiyonlarda (gama, log) avantajlıdır.
- **Paralel döngü** iki çekirdekle hızlanıyor ama 2 kat değil, çünkü bellek bant genişliği çekirdekler arasında paylaşılıyor.
- **`img / 2`** SIMD vektör komutlarıyla en hızlılardan, ama farklı yuvarlıyor:

| v | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 254 | 255 |
|---|---|---|---|---|---|---|---|---|---|---|
| C++ `v / 2` (aşağı yuvarlar) | 0 | 0 | 1 | 1 | 2 | 2 | 3 | 3 | 127 | 127 |
| OpenCV `img / 2` (en yakın, eşitlikte çift) | 0 | 0 | 1 | **2** | 2 | 2 | 3 | **4** | 127 | **128** |

Görev "her piksel değerini 2'ye bölün" dediği için referans tamsayı bölmesidir. İki tanım da geçerli, fark en fazla 1.

Mantık kontrolü: kanal ortalamalarının oranı 0.4975, en büyük değer 127. Görüntü yarı yarıya karardı.

![Görev 3](sonuclar/g3_once_sonra.png)
![Süreler](sonuclar/g3_sure_grafigi.png)

---

## Görev 4 - HSV, HSI, YUV ve CIE Lab dönüşümleri

`gorev_4/main.cpp`

`kahve.png` BMP olarak yazılıp açıldı. Her dönüşüm hem `cv::cvtColor` ile hem de formülleri piksel piksel uygulayarak elle yapıldı, ve her uzay 3 kanallı 8 bit BMP olarak kaydedildi.

8 bit gösterimler:
- **HSV:** H = derece/2 (0..179), S = 255·(max−min)/max, V = max
- **HSI** (Gonzalez & Woods): H = arccos(…) derece·255/360, S = 1 − 3·min/(R+G+B), I = (R+G+B)/3
- **YUV:** Y = 0.299R + 0.587G + 0.114B, U = 0.492(B−Y) + 128, V = 0.877(R−Y) + 128
- **Lab:** sRGB gama çözülür → XYZ (D65) → L\*a\*b\*; L·255/100, a + 128, b + 128

### Doğrulama

| Uzay | Elle (ms) | OpenCV (ms) | Elle vs `cvtColor` |
|---|---|---|---|
| HSV | 1.45 | 0.18 | %99.28 aynı, en büyük fark 1 |
| YUV | 1.09 | 0.11 | %87.41 aynı, en büyük fark 1 |
| Lab | 11.7 | 0.59 | %84.83 aynı, en büyük fark 2 |
| HSI | 8.2 | - | OpenCV'de yok. Geri dönüşüm BGR→HSI→BGR: PSNR 52.1 dB, en büyük fark 3 |

Formüller aynı. Farklar yuvarlamadan geliyor: OpenCV 8 bitte sabit noktalı tamsayı aritmetiği ve arama tabloları kullanıyor, biz double hesaplayıp yuvarlıyoruz.

Bilinen renkler ile kontrol:

| Renk | HSV | HSI | YUV | Lab |
|---|---|---|---|---|
| kırmızı | (0, 255, 255) | (0, 255, 85) | (76, 91, 255) | (136, 208, 195) |
| yeşil | (60, 255, 255) | (85, 255, 85) | (150, 54, 0) | (224, 42, 211) |
| mavi | (120, 255, 255) | (170, 255, 85) | (29, 239, 103) | (82, 207, 20) |
| gri 128 | (0, 0, 128) | (0, 0, 128) | (128, 128, 128) | (137, 128, 128) |

Yeşil HSV'de 60 (= 120°/2), HSI'da 85 (= 120·255/360). Gri renklerde S = 0, ton tanımsız, ve Lab'da a = b = 128.

### Analiz

**8 bit gidiş-dönüş kaybı (BGR → uzay → BGR):**

| Uzay | PSNR | En büyük fark |
|---|---|---|
| HSV | 49.7 dB | 4 |
| HSV_FULL (H 0..255) | 51.5 dB | 4 |
| YUV | 52.8 dB | 1 |
| YCrCb | 52.4 dB | 1 |
| Lab | 50.5 dB | 4 |
| HSI (elle) | 52.1 dB | 3 |

- En kayıplı uzay HSV: H 360 dereceyi 180 seviyeye sıkıştırır.
- YUV ve YCrCb doğrusal oldukları için en az kayıplı.

**HSV tonu ile HSI tonu:** doygun 232 578 pikselde ortalama fark 0.79°, en büyük 2.1°. HSV tonu altıgen üzerinde doğrusal parçalı, HSI tonu gerçek açıdır (arccos). Pratikte eşdeğerler.

**BMP ve renk uzayı:** BMP dosyası renk uzayı bilgisi taşımaz; 3 kanal B, G, R gibi gösterilir. Bu yüzden ham görünüm anlamsız renkler verir. Anlamlı görünüm için kanallar ayrı ayrı çizildi:

![Kanallar](sonuclar/g4_kanallar.png)
![Ham görünüm](sonuclar/g4_ham_gorunum.png)

---

## Görev 5 - Ten tespiti: RGB, YCbCr, HSV

`gorev_5/main.cpp`

Ten olmayan her piksel tam kırmızı (0, 0, 255) yapılır. Üç kural kullanıldı:

| Kural | Koşul |
|---|---|
| RGB (Kovac ve ark. 2003) | R > 95, G > 40, B > 20, max−min > 15, \|R−G\| > 15, R > G, R > B |
| YCbCr (Chai & Ngan 1999) | 133 ≤ Cr ≤ 173, 77 ≤ Cb ≤ 127 |
| HSV (Sobottka & Pitas 1998) | 0 ≤ H ≤ 50° (OpenCV 0..25), 0.23 ≤ S ≤ 0.68 (59..173), V ≥ 40 |

**Test görüntüsü:** Doğruluğu ölçebilmek için hangi pikselin ten olduğu bilinmeli. Bu yüzden şu görüntü oluşturuldu:
- **Ten:** Monk Skin Tone ölçeğinin 10 tonu (Google 2022, CC-BY 4.0). Her ton loş (×0.6), normal ve parlak (×1.25) ışıkta, hücre içinde gölgelenme ve kamera gürültüsüyle (σ = 4) çizildi.
- **Ten olmayan yamalar:** `kahve.png`'den masa, fincan, köpük ve tabak, ayrıca düz renkler.
- **İkinci test:** `kahve.png`'nin tamamı. Görüntüde insan teni yok; ahşap ve kahve ise tene çok benzer.

Kendi fotoğrafınızla da çalıştırılabilir: `./gorev_5/gorev_5 veri sonuclar fotograf.jpg`.

**Doğrulama:** Piksel döngüsüyle uygulanan kurallar, aynı kuralların OpenCV maske işlemleriyle (`cv::inRange`, `Mat` karşılaştırmaları) hesaplanmış haliyle karşılaştırıldı. Üç kuralda da **0 farklı piksel**.

![Test sonuçları](sonuclar/g5_test_sonuclari.png)

| Kural | Doğru tespit (TPR) | Yanlış alarm, yamalar | Yanlış alarm, kahve.png |
|---|---|---|---|
| RGB | %30.8 | %28.9 | %59.3 |
| YCbCr | **%63.4** | %16.8 | %59.7 |
| HSV | %46.4 | **%2.0** | **%26.9** |

![Tonlara göre](sonuclar/g5_ton_grafigi.png)

- **RGB:** R > 95 şartı yüzünden en koyu tonları (MST 9–10) hiç bulamıyor. Loş ışıkta orta tonlar da kaçıyor. Çok açık tonlarda R − G = 9..13 olduğu için \|R−G\| > 15 şartı sağlanmıyor. Işığa en hassas kural.
- **YCbCr:** parlaklığı (Y) ayrı kanalda tuttuğu için orta tonları her üç ışıkta da eşit iyi buluyor; en yüksek TPR. Parlak ışıkta açık tonlar 255'te kırpılınca renk farkı kayboluyor.
- **HSV:** doygunluk aralığı çok açık tonları (S < 59) ve doygun kırmızıları dışarıda bırakıyor. En az yanlış alarm.
- **Hiçbir sabit eşik bütün ten tonlarını kapsamıyor.** En açık ve en koyu tonlar her kuralda zayıf. Bu, sabit eşikli ten tespitinin bilinen bir sınırlamasıdır.
- **Ahşap ve kahve** her kuralda yanlış alarm veriyor. Renk tek başına "ten" ile "ten rengi nesne"yi ayıramaz; hareket veya şekil gerekir (bkz. `Hafta9_Odev` görev 1).

![Kahve sonuçları](sonuclar/g5_kahve_sonuclari.png)

### Parametre analizi

| YCbCr Cr alt sınırı | 125 | 129 | **133** | 137 | 141 | 145 |
|---|---|---|---|---|---|---|
| TPR | 91.6 | 85.6 | **63.4** | 44.8 | 29.4 | 19.4 |
| Yanlış alarm, yamalar | 28.7 | 22.5 | **16.8** | 15.5 | 14.1 | 12.9 |

Sınır düşünce açık tonlar yakalanır ama yanlış alarm da artar.

| HSV S üst sınırı | 150 | **173 (0.68)** | 200 | 255 |
|---|---|---|---|---|
| Yanlış alarm, kahve.png | 16.8 | **26.9** | 48.0 | 86.4 |
| Kırmızı fincan yaması | %3 | **%4** | %7 | %79 |

Ten hiçbir zaman çok doygun değildir. Üst sınır kaldırılınca kırmızı fincan "ten" sayılıyor. Bu kodun ilk sürümündeki HSV kuralında (S 40..255) bu hata vardı.

| Yöntem | TPR | Yanlış alarm, yamalar | Yanlış alarm, kahve.png |
|---|---|---|---|
| YCbCr | 63.4 | 16.8 | 59.7 |
| YCbCr VE HSV | 44.3 | 1.8 | 26.2 |
| YCbCr VEYA HSV | 65.5 | 16.9 | 60.4 |
| YCbCr + morfolojik açma | 44.9 | 9.3 | 54.1 |
| YCbCr VE HSV + açma | 36.1 | **0.1** | **19.2** |

Kuralları "VE" ile birleştirmek yanlış alarmı azaltır, "VEYA" ile birleştirmek tespiti artırır. Açma işlemi tek tük pikselleri siler, ama eşiğe yakın tonlardaki benekli doğru tespitleri de götürür.

---

## Özet

| Görev | Kendi gerçeklememiz | Karşılaştırılan | Sonuç |
|---|---|---|---|
| 2 | gri dönüşüm (sabit nokta) | `cv::cvtColor` | 16.7 milyon rengin hepsinde birebir aynı |
| 2 | BMP boyut formülü | diskteki dosya | 6 çözünürlükte birebir aynı |
| 3 | 5 bölme yöntemi | tamsayı `v/2` referansı | birebir aynı |
| 4 | HSV, YUV, Lab | `cv::cvtColor` | en büyük fark 1–2 seviye |
| 4 | HSI | ters dönüşüm | PSNR 52 dB |
| 5 | 3 ten kuralı (döngü) | `cv::inRange` maskeleri | 0 farklı piksel |
