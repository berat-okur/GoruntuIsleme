# Hafta 9 - Haftalık Görevler

Bu klasörde Hafta 9'un iki haftalık görevi var. Haftanın ana görevleri (renk uzayları, BMP, 8K, ten tespiti) [`../hafta9`](../hafta9/README.md) klasöründe.

1. **Hareketli bölgede ten tespiti:** OpenCV ile web kamerasını açmak; ardışık karelerde yeterince piksel hareket ettiyse hareketli bölgeyi bulmak; geri kalanı arka plan saymak; insan tenini sadece ROI içinde tespit edip renklendirmek.
2. **Kırmızı çemberli trafik işaretleri:** Kaggle "Traffic Signs Dataset (Germany, UK, USA)" verisinde, farklı renk uzaylarını ve Hough algoritmasını kullanarak kırmızı çember içeren trafik işaretlerini bulan bir sistem geliştirmek.

## Derleme

C++17 ve OpenCV 4 gerekir (OpenCV 4.6 ile denendi). Programlar `Hafta9_Odev` klasöründen çalıştırılmalıdır.

```bash
cd Hafta9_Odev
g++ -std=c++17 -O2 gorev_1/main.cpp -o gorev_1/gorev_1 $(pkg-config --cflags --libs opencv4)
g++ -std=c++17 -O2 gorev_2/main.cpp -o gorev_2/gorev_2 $(pkg-config --cflags --libs opencv4)
```

Kök klasördeki `CMakeLists.txt` de bu programları `Hafta9_Odev_gorev_1` ve `Hafta9_Odev_gorev_2` adıyla derler.

---

## Görev 1 - Hareketli bölgede (ROI) ten tespiti

`gorev_1/main.cpp`

**Yöntem:**

1. Kamera (`cv::VideoCapture(0)`) ya da bir video dosyası açılır.
2. Ardışık iki kare gri tona çevrilir ve Gauss filtresiyle (21x21) bulanıklaştırılır. Sonra farkları alınır (`cv::absdiff`).
3. Fark 25 eşiğiyle ikili hale getirilir. Açma ve genişletme ile gürültü temizlenir.
4. **Yeterince piksel hareket ettiyse** hareket var sayılır: hareketli piksel sayısı ≥ 1500. Bu durumda alanı 500 pikselden büyük her hareketli konturun sınırlayıcı kutusu, 20 piksel payla birlikte **ROI** olur.
5. ROI dışında kalan her yer **arka plandır** ve sonuçta soluk gri gösterilir.
6. Ten tespiti **sadece ROI içinde** yapılır. Kural: YCrCb'de Cr 133-173 ve Cb 77-127, **ve** HSV'de H 0-25, S 30-180, V 60-255. Ten pikselleri yeşile boyanır.

**Çalıştırma:**

```bash
./gorev_1/gorev_1                 # web kamerası (pencereli; q/ESC çıkış, s kaydet)
./gorev_1/gorev_1 video.mp4       # video dosyası
# Pencere açmadan çalıştırıp sonuçları kaydetmek ve ölçmek:
./gorev_1/gorev_1 veri/test_videosu.avi --kaydet sonuclar --gercek veri/test_videosu
```

### Test

Programı kamerasız bir ortamda sınamak ve sonucu sayısal olarak ölçmek için, `veri/test_videosu_uret.py` ile **sentetik bir test videosu** üretildi:
- Video 640x480 boyutunda, 160 kare, 20 fps.
- Arka plan `kahve.png` (scikit-image coffee, CC0). Ahşap masa ve kahve ten rengine yakın tonlarda; bu bilerek seçildi.
- Önünde ten renkli yüzü ve eli olan sentetik bir figür yürüyor. Gerçek bir kişinin fotoğrafı kullanılmadı.
- Kare 0-20'de figür duruyor, kare 21-139'da sağa gidip geri dönüyor, sonra yine duruyor.
- Üretici her kare için figürün gerçek konumunu ve gerçek ten maskesini de kaydediyor. Bunlarla ölçüm yapılabiliyor.

```bash
python3 veri/test_videosu_uret.py     # veri/test_videosu.avi, _gercek.csv, _ten.yml.gz (sabit tohum)
```

Sonuçlar (`sonuclar/g1_rapor.txt`):

| Ölçüm | Sonuç |
|---|---|
| Hareket kararı doğru | 132 / 159 kare (%83.0) |
| Yanlış alarm (hareket yokken "var") | 0 |
| Kaçırılan hareketli kare | 27 |
| Ten tespiti kesinliği / duyarlılığı / F1 | %48.9 / %71.1 / %57.9 |
| ROI dışında ten olarak işaretlenen piksel | **0** |
| Arka planda yanlış ten pikseli, kare başına: tüm karede ten tespiti | **76 396** |
| Arka planda yanlış ten pikseli, kare başına: sadece ROI içinde (bu program) | **4 283** |

![Örnek kareler](sonuclar/g1_ornek_kareler.png)

Her satır sırasıyla şunları gösteriyor: kare, hareket maskesi, ten maskesi (sadece ROI), sonuç ve karşılaştırma için aynı kuralın tüm karede uygulanmış hali. Sonuç videosu `sonuclar/g1_sonuc_video.mp4` dosyasında; solda orijinal, sağda sonuç var.

**Yorum:**
- **Neden ROI?** Ahşap masa ve kahve ten kuralına uyuyor. Kural bütün karede uygulansaydı kare başına 76 bin piksel yanlışlıkla ten sayılırdı. Hareketli bölgeyle sınırlamak bunu 18 kat azaltıyor, çünkü sabit nesneler ROI'ye hiç girmiyor.
- **Kaçırılan 27 kare:** Figürün yön değiştirirken (sinüs hareketinin tepesi) ve dururken yavaşladığı karelerde ardışık kare farkı 1500 pikselin altında kalıyor. Eşik düşürülürse kamera gürültüsü yanlış alarm üretir; bu bir ödünleşim.
- **Kesinlik (%48.9):** ROI'nin içine giren ahşap zemin de ten kuralına uyuyor. Kare farkı sadece hareketli kenarları buluyor; düz renkli gömleğin içi her karede aynı göründüğü için hareketli sayılmıyor. Bu yüzden ROI'ler birkaç küçük kutuya bölünebiliyor.

---

## Görev 2 - Kırmızı çember içeren trafik işaretleri

`gorev_2/main.cpp`

**Veri:** [Traffic Signs Dataset: Germany, UK, USA](https://www.kaggle.com/datasets/tabishalam0/traffic-signs-dataset-germany-uk-usa) (CC BY 4.0).
- 16 sınıf x 3 ülke, toplam 2614 resim.
- Veri seti 25 MB olduğu ve Kaggle girişi gerektirdiği için repoya konmadı.
- Kullanmak için Kaggle'dan indirilip `veri/trafik/` klasörüne açılmalı: `veri/trafik/dataset/<sinif>/<ulke>/*.jpg`.

### Yöntem

1. **Farklı renk uzaylarıyla kırmızı maske:**
   - HSV: kırmızı ton, ton çemberinin iki ucunda olduğu için iki aralık kullanılır: H 0-10 ve 160-180, S ≥ 70, V ≥ 50.
   - CIE Lab: a* ≥ 150.
   - YCrCb: Cr ≥ 155.
   - Bir piksel en az iki uzayda kırmızıysa kırmızı kabul edilir (çoğunluk oyu). Tek uzayın hatası böylece elenir.
2. **Hough çember dönüşümü:** `cv::HoughCircles` hem gri görüntüde (levhanın kenarı) hem kırmızı maskede (kırmızı halka) çalışır.
3. **Elips düzeltme + Hough:**
   - Veri setindeki resimlerin çoğu kareye sıkıştırılmış ya da eğik çekilmiş; levhalar daire değil **elips** görünüyor ve doğrudan Hough onları bulamıyordu.
   - Bu yüzden her kırmızı bölgeye `cv::fitEllipse` ile elips uydurulur.
   - Bölge, bu elips daire olacak şekilde döndürülüp ölçeklenir (afin dönüşüm).
   - Hough çember dönüşümü bu düzeltilmiş parçada çalıştırılır.
4. **Aday doğrulama:**
   - Çemberin halkasındaki kırmızı oranı ≥ 0.35.
   - Çevrenin 36 açı diliminin en az %80'inde kırmızı var. Bu kural üçgenleri ve kırmızı kenarlı dikdörtgenleri eler.
   - Çemberin hemen dışındaki kırmızı oranı ≤ 0.30. Bu kural büyük kırmızı alanları eler.
5. **STOP levhasını ayırma (sekizgen kontrolü):**
   - Kırmızı bölgenin merkezden uzaklığı açının fonksiyonu olarak, r(θ), 128 açıda örneklenir.
   - Çemberde r(θ) sabittir. Sekizgende ise 45 derecede bir köşe olduğu için r(θ) 8 kez salınır.
   - Bu salınım r(θ)'nın Fourier dönüşümünde 8. harmonikte tepe verir (Hafta 7'deki DFT ile aynı fikir). |F[8]| / F[0] > 0.012 ise aday reddedilir.

```bash
./gorev_2/gorev_2 veri/trafik/dataset sonuclar --etiket veri/elle_etiketler.csv --gorsel-yok
./gorev_2/gorev_2 resim.jpg --goster          # tek resim, pencerede sonuç ve kırmızı maske
```

### Değerlendirme

Veri seti internetten toplanmış ve klasör adları her zaman resmin içeriğiyle örtüşmüyor. Örneğin `stop/Germany` klasöründe park yasağı levhaları var, hız sınırı klasörlerinde levha listeleri var. Bu yüzden başarı iki şekilde ölçüldü:

1. **Elle etiketlenmiş test kümesi:**
   - Sabit tohumla rastgele seçilen 150 resim tek tek gözle etiketlendi: "kırmızı çember (halka veya kırmızı daire) içeren bir trafik işareti var mı?" Etiketler `veri/elle_etiketler.csv` dosyasında; 57 pozitif, 93 negatif.
   - Bu 150 resim parametre ayarında **kullanılmadı**. Ayarlar, bunların dışında kalan 375 resimlik bir kümede, klasör bazındaki oranlara bakılarak yapıldı.
2. **Bütün veri seti:** 2614 resmin hepsinde sınıf ve ülke bazında tespit oranı.

| Elle etiketli 150 resim | Kesinlik | Duyarlılık | F1 | Doğruluk |
|---|---|---|---|---|
| Sadece Hough (ilk sürüm) | %68.6 | %42.1 | %52.2 | %70.7 |
| **Hough + elips düzeltme + sekizgen kontrolü** | **%83.1** | **%86.0** | **%84.5** | **%88.0** |

Sınıf ve ülke bazında kırmızı çember bulunan resimlerin oranı (`sonuclar/g2_rapor.txt`):

| Sınıf | Germany | United Kingdom | United States | Levhada kırmızı çember var mı? |
|---|---|---|---|---|
| no_entry | 63% | 77% | 84% | evet (kırmızı daire) |
| no_u_turn | 69% | 76% | 78% | evet |
| no_parking | 76% | 55% | 60% | evet (DE, UK); ABD'de çoğu dikdörtgen |
| speed_limit_30 | 73% | 61% | 48% | DE ve UK evet; ABD hayır (beyaz dikdörtgen) |
| speed_limit_50 | 61% | 57% | 51% | DE ve UK evet; ABD hayır |
| speed_limit_80 | 59% | 60% | 47% | DE ve UK evet; ABD hayır |
| stop | 52% | 34% | 34% | hayır (sekizgen); klasörde başka levhalar da var |
| road_work | 36% | 24% | 48% | hayır (üçgen / turuncu baklava) |
| turn_left / turn_right | 17-34% | | | hayır (mavi daire) |
| pedestrian_crossing, school_ahead, slippery_road, curve_ahead | 4-17% | | | hayır |

![Doğru tespitler](sonuclar/g2_dogru_tespitler.png)
![Yanlış alarmlar](sonuclar/g2_yanlis_alarmlar.png)
![Kaçırılanlar](sonuclar/g2_kacirilanlar.png)

**Yorum:**
- **Elips düzeltmesi:** Duyarlılığı %42'den %86'ya çıkaran asıl adım bu oldu. Kırmızı maskeler zaten çok temizdi; sorun, sıkıştırılmış resimlerde levhanın daire olmamasıydı.
- **Kalan yanlış alarmlar:**
  - Turuncu "ROAD WORKS" levhaları: koyu turuncu, iki renk uzayında kırmızı sayılıyor ve elips düzeltmesi baklava şeklini de daireye benzetiyor.
  - Trafik ışıklarının kırmızı lambaları: gerçekten kırmızı daireler, ama levha değiller.
  - Kırmızı zeminli ok levhaları ve bazı STOP levhaları: sekizgen kontrolü eğik ya da kısmen görünen STOP'larda yetersiz kalıyor.
- **Kaçırılanlar:**
  - Uzakta çok küçük kalan levhalar: yarıçap, 400 px'e indirilmiş resimde 20 pikselin altında.
  - Solmuş ya da kirli levhalar: kırmızı maskeye girmiyor.
  - Resmin kenarından taşan levhalar.
  - Onlarca levhanın küçük küçük gösterildiği kolaj resimler.
- **Neden çoğunluk oyu?** Renk uzaylarından biri tek başına yanılabiliyor: HSV düşük doygunlukta, Lab a* turuncuda. Üç uzayın en az ikisinin anlaşmasını istemek bu hataları azaltıyor.

Çıktılar:
- `sonuclar/g2_rapor.txt`: sonuçlar ve sınıf/ülke tablosu.
- `sonuclar/g2_ozet.csv`: her resim için bulunan çember sayısı.
- Doğru tespit, yanlış alarm ve kaçırılan örnek panelleri.
