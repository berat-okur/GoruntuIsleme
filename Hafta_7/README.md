# Hafta 7 - Sinyaller, DFT ve Frekans Uzayında Filtreleme

On görev var: 1-6 bir boyutlu sinyaller, 7-10 görüntüler. Her görev kendi klasöründe bir `main.cpp`. Ortak fonksiyonlar `ortak/fft_ortak.hpp` içinde:
- sinüs üretme ve gürültü ekleme,
- 1B filtreler,
- DFT, FFT ve ters dönüşümler,
- 2B DFT,
- görüntü gürültüleri, ölçütler ve frekans filtreleri,
- grafik çizimi.

Her program sonuçlarını hem ekrana hem de `sonuclar/gN_rapor.txt` dosyasına yazar; grafikleri ve görüntüleri `sonuclar/` klasörüne kaydeder. Rastgele sayılar sabit tohumla üretildiği için her çalıştırmada aynı sonuç çıkar.

## Derleme ve Çalıştırma

C++17 ve OpenCV 4 gerekir (OpenCV 4.6 ile denendi). Programlar `Hafta_7` klasöründen çalıştırılmalıdır:

```bash
cd Hafta_7
for g in 1 2 3 4 5 6 7 8 9 10; do
  g++ -std=c++17 -O2 gorev_$g/main.cpp -o gorev_$g/gorev_$g $(pkg-config --cflags --libs opencv4)
  ./gorev_$g/gorev_$g          # sonuclar/ klasörüne yazar, toplam birkaç saniye
done
```

Kök klasördeki `CMakeLists.txt` de bu programları `Hafta_7_gorev_1` … `Hafta_7_gorev_10` adıyla derler.

Sinyal ayarları (Görev 1-6):
- N = 256 = 2⁸ örnek, örnekleme frekansı 256 Hz; sinyal 1 saniye sürer.
- Frekans çözünürlüğü fs / N = 1 Hz, yani X[k] tam k Hz'e karşılık gelir.

Görüntüler (Görev 7-10):
- **Sentetik kare:** 256 x 256 siyah zemin üzerinde 64 x 64 beyaz kare.
- **Fotoğraf:** `veri/kahve.png` (scikit-image `coffee`, CC0). Ortadan kare kırpılıp 256 x 256 gri tona çevrilir.

| Görev | İstenen | Fonksiyon / yer | Çıktı |
|---|---|---|---|
| 1 | Faz, genlik, periyot ya da frekans alıp verilen vektörü sinüsle dolduran fonksiyon; vektör boyu 2'nin kuvveti; vektörün ve sinüs dalgasının görselleştirilmesi | `sinusDoldur`, `sinusDoldurPeriyot` | `g1_sinus.png`, `g1_vektor_ve_dalga.png`, `g1_vektor.csv` |
| 2 | Vektör ve [0, 1] gürültü oranı alıp genliğe göre rastgele gürültü ekleyen fonksiyon; grafik | `gurultuEkle` | `g2_gurultu.png` |
| 3 | Gürültülü veriyi sırasıyla Gauss ve medyan filtreleriyle temizleme, sonuçlar ve yorum | `gaussFiltre1D`, `medyanFiltre1D` | `g3_filtreler.png` |
| 4 | 2ⁿ uzunlukta vektörü DFT ile frekans uzayına çeviren, harmonik vektörünü döndüren fonksiyon; gürültüsüz ve gürültülü vektörlerin yorumu | `dft1D` (tanımdan), `fft1D` (radix-2) | `g4_harmonikler.png`, `g4_harmonik_vektorleri.csv` |
| 5 | 50 Hz / A = 12 ve 30 Hz / A = 5 gürültülü sinyallerin ayrı DFT'leri, toplam sinyal ve DFT'si | `dft1D` | `g5_sinyaller.png`, `g5_harmonikler.png` |
| 6 | Eşik altındaki harmonikleri silip sinyali yeniden üreten frekans filtresi; 5. görevin sinyalleri ve birleşimi | `frekansFiltresi` | `g6_filtre.png` |
| 7 | Resmi girdi alıp harmonik matrisini döndüren 2B DFT fonksiyonu | `dft2D` (kendi FFT'mizle) | `g7_spektrum.png` |
| 8 | Gauss ve tuz-biber gürültüsü fonksiyonları (kuvvet / oran parametreli); harmonik matrislerinin orijinalle kıyası | `gaussGurultusu`, `tuzBiberGurultusu` | `g8_kare_spektrum.png`, `g8_kahve_spektrum.png` |
| 9 | Gürültülü resimlerden ters DFT ile orijinale dönme; ZMNCC ile ölçüm; başka ölçütler ve avantaj / dezavantajları | `idft2D`, `zmncc`, `mse`, `psnr`, `mae`, `ssim` | `g9_geri_donus.png`, `g9_metrikler.csv` |
| 10 | Görüntü ve gürültülü halleri üzerinde alçak, yüksek, bant geçiren ve bant durduran filtreler; gürültü, kenar ve parlaklık etkisinin yorumu | `filtreMaskesi`, `maskeUygula` | `g10_filtreler_ideal.png`, `g10_filtreler_gauss.png`, `g10_maskeler.png`, `g10_olcumler.csv` |

---

## Görev 1 - Sinüs fonksiyonu

```cpp
void sinusDoldur(Sinyal& v, double faz, double genlik, double frekansHz, double orneklemeHz);
void sinusDoldurPeriyot(Sinyal& v, double faz, double genlik, double periyotSn, double orneklemeHz);  // f = 1 / T
```

- Fonksiyon parametre olarak verilen vektörü `x[n] = A sin(2π f n / fs + φ)` değerleriyle doldurur.
- Vektörün boyu 2'nin kuvveti değilse `std::invalid_argument` fırlatır. Örneğin 300 elemanlı bir vektör reddedilir.
- Program üç parametre setini dener: (φ = 0, A = 10, f = 5 Hz), (φ = π/2, A = 6, f = 3 Hz) ve (φ = π, A = 3, T = 0.1 s).
- Her sette doğrulama yapılır: en büyük değer genliğe eşit, x[0] = A sin φ, sıfır geçişi sayısı 2f.

![Görev 1](sonuclar/g1_sinus.png)

Oluşturulan vektörün kendisi ayrıca görselleştirildi:
- Grafikte vektörün elemanları v[n] nokta olarak, 16 kat sık örneklenmiş sürekli sinüs dalgası ise çizgi olarak gösteriliyor. Böylece vektörün dalganın örnekleri olduğu görülüyor.
- Vektörün 256 elemanının tamamı `g1_vektor.csv` dosyasında.

![Vektör ve dalga](sonuclar/g1_vektor_ve_dalga.png)

## Görev 2 - Gürültü fonksiyonu

`gurultuEkle(v, oran)` her elemana `u · oran · genlik(v)` ekler:
- u, [-1, 1] aralığında düzgün dağılımlı bir rastgele sayıdır.
- `genlik(v)`, vektörün en büyük mutlak değeridir. Böylece gürültü sinyalin genliğiyle orantılı olur.
- Oran [0, 1] aralığının dışındaysa (ör. -0.2 ya da 1.5) fonksiyon reddeder.

| oran | en büyük \|gürültü\| | gürültü std | SNR (dB) |
|---|---|---|---|
| 0.1 | 1.00 | 0.55 | 22.3 |
| 0.3 | 3.00 | 1.63 | 12.7 |
| 0.6 | 5.99 | 3.27 | 6.7 |
| 1.0 | 9.99 | 5.45 | 2.3 |

Düzgün dağılımda standart sapma `oran · A / √3` olur. Oran iki katına çıkınca gürültü gücü 4 katına çıkar, SNR yaklaşık 6 dB düşer.

![Görev 2](sonuclar/g2_gurultu.png)

## Görev 3 - Gauss ve medyan filtreleri

Görev 2'nin `gurultuEkle(v, 0.3)` ile bozulmuş sinyali filtrelendi. Medyanın asıl üstün olduğu durumu göstermek için bir de dürtü gürültüsü denendi: örneklerin %6'sı ±20'ye sıçrıyor. Tablodaki değerler, filtre sonucunun temiz sinyale göre MSE'si:

| | sürekli gürültü | dürtü gürültüsü |
|---|---|---|
| filtresiz | 2.670 | 25.367 |
| Gauss k = 5, σ = 1 | 0.745 | 7.676 |
| Gauss k = 9, σ = 2 | **0.444** | 4.289 |
| medyan k = 5 | 1.065 | **1.898** |
| medyan k = 9 | 0.860 | 1.995 |
| sırasıyla Gauss (5, σ = 1) → medyan 5 | 0.650 | 4.219 |
| sırasıyla medyan 5 → Gauss (5, σ = 1) | 0.724 | **1.072** |

- **Sürekli (düzgün dağılımlı) gürültüde Gauss daha iyi.** Ağırlıklı ortalama rastgele sapmaları birbirine götürür.
- **Dürtü gürültüsünde medyan çok daha iyi.** Sıçrayan örnek sıralamada uca düşer, pencerenin ortasındaki değer temiz kalır. Gauss ise sıçramayı komşularına yayar.
- **Sırasıyla (arka arkaya) uygulama:** Sürekli gürültüde Gauss → medyan, aynı pencereli tek başına Gauss'tan biraz iyi (0.650'ye karşı 0.745). Dürtü gürültüsünde sıra önemli: önce medyan uygulanırsa en iyi sonuç çıkıyor (1.072). Önce Gauss uygulanırsa sıçrama komşulara yayılıyor ve medyan onu artık aykırı değer olarak göremiyor (4.219).
- Pencere büyüdükçe gürültü daha çok bastırılır ama tepeler basıklaşır. 5 Hz'de bir periyot 51 örnek olduğu için k = 9 sinyali bozmuyor.

![Görev 3](sonuclar/g3_filtreler.png)

## Görev 4 - DFT ve harmonik vektörü

`dft1D(x)` DFT'yi tanımından hesaplar: `X[k] = Σ x[n] e^{-j2πkn/N}`. O(N²) sürer, boyu 2'nin kuvveti olmayan vektörü reddeder ve harmonik vektörünü (N kompleks sayı) döndürür.

Doğrulama (gürültülü vektör üzerinde):

| Karşılaştırma | En büyük fark |
|---|---|
| kendi radix-2 FFT'miz (`fft1D`, O(N log N)) | 5.7e-13 |
| `cv::dft` | 4.6e-12 |
| ters DFT ile geri dönüş | 1.8e-14 |

| | X[5] | Tek taraflı genlik 2\|X₅\|/N | Diğer harmoniklerin ortalama genliği |
|---|---|---|---|
| gürültüsüz 10 sin(2π5t) | 1280.00 (= A·N/2) | 10.000 | 0.0000 |
| gürültülü (oran 0.3) | 1269.44 | 9.918 | 0.1741 |

- **Gürültüsüz sinyal:** Bütün enerji k = 5'te ve simetrik eşi k = 251'de; tek frekans tek çizgi verir.
- **Gürültülü sinyal:** 5 Hz tepesi korunuyor (gürültü frekansı ve genliği değiştirmiyor). Ama gürültü bütün frekanslara küçük rastgele değerler olarak yayılıyor; bu bir "gürültü tabanı" oluşturuyor. Düzgün dağılımlı gürültünün spektrumu düzdür.
- Tepe tabandan yaklaşık 57 kat büyük. Görev 6'daki eşik filtresi bu farka dayanıyor.

Harmonik vektörlerinin tamamı `g4_harmonik_vektorleri.csv` dosyasında: k, frekans, gerçek ve sanal kısım, genlik.

![Görev 4](sonuclar/g4_harmonikler.png)

## Görev 5 - İki sinyalin DFT'si ve toplamı

s1 = 12 sin(2π·50t) ve s2 = 5 sin(2π·30t). İkisine de `gurultuEkle(·, 0.2)` ile bağımsız gürültü eklendi (farklı tohumlarla). Örnekleme 256 Hz, yani Nyquist frekansı 128 Hz; 50 Hz bunun altında.

| Sinyal | En büyük harmonikler (Hz: genlik) |
|---|---|
| s1 | 50: 11.92, 103: 0.36, 90: 0.34 |
| s2 | 30: 5.01, 46: 0.15, 100: 0.14 |
| s1 + s2 | 50: 11.89, 30: 5.10, 95: 0.38 |

- Zaman uzayında toplam sinyalden iki sinüsü ayırt etmek zor. Frekans uzayında ise 30 ve 50 Hz'te, kendi genlikleriyle iki ayrı tepe olarak görünüyorlar.
- DFT doğrusal: `max |DFT(s1+s2) − (DFT(s1)+DFT(s2))| = 9.1e-13`.

![Görev 5 sinyaller](sonuclar/g5_sinyaller.png)
![Görev 5 harmonikler](sonuclar/g5_harmonikler.png)

## Görev 6 - Eşik tabanlı frekans filtresi

`frekansFiltresi(X, esik)` iki adımda çalışır: `|X_k| < esik` olan bütün harmonikleri sıfırlar, sonra kalanlardan ters dönüşümle sinyali yeniden üretir. Eşik, `oran · max|X_k|` olarak seçildi. Tabloda yeniden üretilen sinyalin **gürültüsüz** orijinale göre SNR'si (dB) ve kalan harmonik sayısı var:

| oran | s1 | s2 | s1 + s2 |
|---|---|---|---|
| filtresiz | 16.2 (256) | 15.6 (256) | 16.1 (256) |
| 0.005 | 16.2 (218) | 15.6 (232) | 16.1 (232) |
| 0.02 | 19.7 (36) | 19.4 (42) | 18.9 (50) |
| 0.05 - 0.4 | **31.5 (2)** | **36.1 (2)** | **31.5 (4)** |
| 0.6 | 31.5 (2) | 36.1 (2) | 8.3 (2) |

- **Doğru eşik:** Her sinüs için sadece f ve N−f harmonikleri kalır. SNR 15-16 dB'den 31-36 dB'ye çıkar.
- **Eşik çok küçükse:** Gürültü harmonikleri de eşiği geçer, iyileşme azalır.
- **Eşik çok büyükse (s1 + s2'de 0.6):** Küçük genlikli 30 Hz bileşeni de silinir; genlik oranı 5/12 = 0.42 < 0.6. Sonuç olarak SNR 8.3 dB'ye düşer.
- Eşik, gürültü tabanının üstünde ama korunacak en küçük bileşenin altında seçilmelidir.

Tek tek sayılar `g6_rapor.txt` dosyasında.

![Görev 6](sonuclar/g6_filtre.png)

## Görev 7 - 2B DFT fonksiyonu

`cv::Mat dft2D(const cv::Mat& resim)` tek kanallı bir resmi alır ve **harmonik matrisini** döndürür. Matris CV_64FC2 türünde; her eleman F(u, v)'nin gerçek ve sanal kısmını tutar.

- Hazır `cv::dft` kullanılmadı. 2B DFT ayrışabilir olduğu için önce her satıra, sonra her sütuna kendi 1B FFT'miz uygulanıyor.
- `cv::dft` ile karşılaştırıldığında bağıl fark 6e-15 (kare) ve 1.3e-15 (kahve). `idft2D` ile resim tekrar elde ediliyor; en büyük fark 1e-13.
- F(0,0) piksellerin toplamına eşit, yani DC bileşeni ortalama parlaklığı taşıyor.

![Görev 7](sonuclar/g7_spektrum.png)

- **Kare:** Keskin yatay ve dikey kenarları, spektrumda eksenler üzerinde sinc şeklinde azalan çizgiler üretiyor. Kare 64 piksel geniş olduğu için sinc'in sıfırları 256/64 = 4 frekans aralıkla tekrarlanıyor.
- **Fotoğraf:** Enerji merkezde, yani düşük frekanslarda toplanıyor. Merkeze uzaklığı 32'den büyük frekanslar enerjinin sadece %4.1'ini taşıyor. Fincanın kenarları spektrumda kenara dik yönde çizgiler olarak görünüyor.

## Görev 8 - Gauss ve tuz-biber gürültüsü

- `gaussGurultusu(resim, sigma)` her piksele N(0, σ) dağılımından bir değer ekler ve sonucu 0..255'e kırpar. Gürültü kuvveti σ ile verilir.
- `tuzBiberGurultusu(resim, oran)` piksellerin `oran` kadarını rastgele seçer; yarısını 255 (tuz), yarısını 0 (biber) yapar.

Her gürültülü resmin harmonik matrisi, orijinalle **aynı log ölçeğinde** gösterildi. Yanlarında log spektrum farkı da var.

| kahve | PSNR (dB) | ortalama parlaklık F(0,0)/MN | yüksek frekans enerjisi | log spektrum farkı |
|---|---|---|---|---|
| orijinal | - | 96.30 | %4.1 | 0 |
| Gauss σ = 10 | 28.3 | 96.37 | %6.4 | 0.77 |
| Gauss σ = 30 | 19.1 | 97.21 | %21.0 | 1.43 |
| tuz-biber %2 | 21.8 | 97.02 | %13.6 | 1.21 |
| tuz-biber %10 | 14.9 | 99.61 | %40.7 | 1.81 |

- İki gürültü de spektrumun her yerine düz bir enerji ekliyor. Orijinalde karanlık olan yüksek frekans bölgeleri grileşiyor; bu payın büyüklüğü gürültü kuvvetiyle artıyor.
- **Düşük frekanslar** (merkez) az etkileniyor: resmin yapısı orada.
- **Gauss gürültüsü** ortalama parlaklığı fotoğrafta neredeyse değiştirmiyor. Karede ise siyah zemindeki negatif gürültü 0'da kırpıldığı için ortalama yükseliyor (15.94'ten 26.43'e).
- **Tuz-biber**, tek piksellik sıçramalar yaptığı için yüksek frekanslara Gauss'tan daha çok enerji ekliyor.

![Görev 8 kahve](sonuclar/g8_kahve_spektrum.png)
![Görev 8 kare](sonuclar/g8_kare_spektrum.png)

## Görev 9 - Ters DFT ile geri dönüş ve ölçütler

Gürültülü resmin harmonik matrisi hiç değiştirilmeden ters çevrilirse yine **aynı gürültülü resim** çıkar, çünkü DFT kayıpsızdır. Bu yüzden ters dönüşümden önce gürültünün yoğun olduğu harmonikler bastırıldı:
- (b) Gauss alçak geçiren filtre, farklı D0 değerleriyle,
- (c) sadece en büyük genlikli harmoniklerin %p'sini tutmak (Görev 6'nın 2B hali).

| Gauss σ = 25 | ZMNCC | MSE | PSNR | MAE | SSIM |
|---|---|---|---|---|---|
| gürültülü / filtresiz ters DFT | 0.9299 | 567.4 | 20.59 | 18.93 | 0.317 |
| Gauss AG, D0 = 35 | 0.9836 | 130.0 | 26.99 | 7.78 | **0.750** |
| Gauss AG, D0 = 50 | **0.9843** | **121.2** | **27.30** | 8.26 | 0.676 |
| en büyük %5 harmonik | 0.9724 | 207.5 | 24.96 | 10.71 | 0.550 |
| (karşılaştırma) uzaysal medyan 3x3 | 0.9800 | 151.2 | 26.34 | 9.31 | 0.598 |

| tuz-biber %5 | ZMNCC | MSE | PSNR | MAE | SSIM |
|---|---|---|---|---|---|
| gürültülü / filtresiz ters DFT | 0.8765 | 1049.5 | 17.92 | 6.41 | 0.365 |
| Gauss AG, D0 = 35 | 0.9793 | 169.0 | 25.85 | 8.32 | 0.692 |
| en büyük %2 harmonik | 0.9633 | 281.5 | 23.64 | 11.85 | 0.566 |
| (karşılaştırma) uzaysal medyan 3x3 | **0.9948** | **39.8** | **32.14** | **2.17** | **0.944** |

Bütün D0 ve %p değerleri `g9_rapor.txt` ve `g9_metrikler.csv` dosyalarında.

![Görev 9](sonuclar/g9_geri_donus.png)

- **Gauss gürültüsü:** Gauss alçak geçiren filtreyle ZMNCC 0.930'dan 0.984'e çıkıyor. D0 küçükse resim bulanıklaşıyor, büyükse gürültü kalıyor. Ölçütler en iyi D0 konusunda anlaşamıyor: ZMNCC ve PSNR D0 = 50'yi, SSIM D0 = 35'i seçiyor.
- **Tuz-biber:** Alçak geçiren filtre PSNR'yi artırıyor ama tek piksellik darbeleri silmiyor, çevresine yayıp lekeye çeviriyor. Bu yüzden MAE kötüleşiyor (6.4'ten 8.3'e). Bu gürültü için uzaysal medyan filtre çok daha iyi; frekans uzayı bu gürültü tipine uygun değil.

**Ölçütlerin avantajları ve dezavantajları:**

| Ölçüt | Avantaj | Dezavantaj |
|---|---|---|
| ZMNCC | Ortalama çıkarılıp normalize edildiği için parlaklık ve kontrast değişimine duyarsız: orijinal ile `0.6 I + 60` arasında **1.0000**. -1..1 aralığında, yorumu kolay; yapısal benzerliği ölçer. | Aynı sebeple parlaklık hatasını göremez. Yerel bozulmaları tek sayıda ortalar. |
| MSE | Basit, hızlı, türevlenebilir. | Ölçeği resme bağlı. Parlaklık değişimine (`0.6 I + 60` için 1070) ve 2 piksellik kaymaya (413) çok duyarlı; insan algısıyla ilişkisi zayıf. |
| PSNR | MSE'nin dB cinsinden hali; farklı resimleri karşılaştırmak kolay. | MSE'nin bütün zayıflıklarını taşır. |
| MAE | Büyük hatalara MSE kadar duyarlı değil, aykırı değerlere dayanıklı. | Piksel bazlı, yapıyı görmez. Tuz-biber örneğinde MSE iyileşme gösterirken MAE kötüleşme gösterdi: tek ölçüte bakmak yanıltıcı olabilir. |
| SSIM | Parlaklık, kontrast ve yapıyı ayrı ayrı ölçer; insan algısına en yakın ölçüt. | Hesabı daha ağır, pencere boyutuna bağlı, kaymaya yine duyarlı (0.695). |

## Görev 10 - Alçak, yüksek, bant geçiren ve bant durduran filtreler

Dört filtre de iki tipte gerçeklendi:
- **ideal:** keskin kesim, maske 0 ya da 1,
- **Gauss:** yumuşak kesim, `exp(−D²/2D0²)`.

Ayarlar: alçak ve yüksek geçirende D0 = 30, bantlarda D0..D1 = 30..70. Filtreler orijinal resme ve iki gürültülü haline uygulandı.

![Maskeler](sonuclar/g10_maskeler.png)
![İdeal filtreler](sonuclar/g10_filtreler_ideal.png)
![Gauss filtreler](sonuclar/g10_filtreler_gauss.png)

Yüksek ve bant geçirenin çıktıları gösterilirken +128 kaydırıldı (ortalamaları 0). Gauss filtreler için ölçümler:

| girdi | filtre | MSE (orijinale) | kenar gücü | ortalama parlaklık |
|---|---|---|---|---|
| orijinal | yok | 0 | 55.8 | 96.3 |
| | AG | 111.5 | 40.5 | 96.3 |
| | YG | 12767 | 33.6 | 0.0 |
| | BG | 12832 | 21.7 | 0.0 |
| | BD | 43.0 | 44.2 | 96.3 |
| Gauss σ = 25 | yok | 567.4 | 126.9 | 96.9 |
| | AG | **145.0** | 48.5 | 96.9 |
| | BD | 323.6 | 78.1 | 96.9 |
| tuz-biber %5 | yok | 1049.5 | 120.4 | 97.8 |
| | AG | **176.8** | 52.0 | 97.8 |
| | BD | 565.0 | 78.9 | 97.8 |

Kenar gücü, Sobel gradyan büyüklüğünün ortalaması. İdeal filtrelerin ölçümleri de dahil hepsi `g10_rapor.txt` ve `g10_olcumler.csv` dosyalarında.

**Gürültüye etkisi:**
- **Alçak geçiren (AG)** gürültüyü en çok azaltan filtre. MSE Gauss gürültüsünde 567'den 145'e, tuz-biberde 1050'den 177'ye iniyor; gürültü enerjisi yüksek frekanslarda.
- **Bant durduran (BD)** 30..70 bandını siliyor ama D > 70'teki gürültüyü geçiriyor. Bu yüzden daha az etkili: ideal BD'de MSE neredeyse aynı kalıyor.
- **Yüksek geçiren (YG) ve bant geçiren (BG)** resmin yapısını taşıyan düşük frekansları atıyor; çıktıları gürültü ve kenar deseninden ibaret.

**Kenar geçişlerine etkisi:**
- AG kenarları yumuşatıyor ve kenar gücünü düşürüyor (55.8'den 40.5'e), yani resim bulanıklaşıyor.
- YG sadece kenarları ve ince ayrıntıları bırakıyor. Gürültülü resimde YG'nin kenar gücü gürültüden şişiyor (103).
- BG orta boy yapıları ve kalın kenarları bırakıyor. BD ise bu bandı silip yumuşak geçişleri ve ince ayrıntıları tutuyor.

**Genel parlaklığa etkisi:**
- DC bileşeni (ortalama) AG ve BD'de korunuyor; ortalama 96.3'te kalıyor.
- YG ve BG DC'yi sildiği için ortalama 0'a iniyor: resim tamamen kararıyor, sadece değişimler kalıyor.

**İdeal ve Gauss filtre farkı:**
- İdeal filtrenin keskin kesimi, kenarların çevresinde halkalanma (ringing) yapıyor. İdeal AG'de fincanın çevresindeki dalgalar bunu gösteriyor.
- Gauss filtre yumuşak kesimli olduğu için halkalanma yapmıyor. Aynı D0'da daha erken kestiği için daha az ayrıntı tutuyor: kenar gücü 40.5'e karşı ideal filtrede 50.6.
