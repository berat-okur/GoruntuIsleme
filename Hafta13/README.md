# Hafta 13 - Öznitelik Vektörü Oluşturma

Bu hafta bir görüntü bölgesini (ROI) sayılardan oluşan bir **öznitelik vektörüne** çevirdik ve iki vektörün birbirine ne kadar yakın olduğunu ölçen bir ölçüt yazdık. Üç görev var:

1. ROI'deki renk histogramını bir öznitelik vektörüne çevirmek.
2. ROI'deki LBP histogramını, HOG'u ve diğer öznitelikleri birer öznitelik vektörüne çevirmek.
3. İki öznitelik vektörünün birbirine yakınlığını ölçen bir ölçüt yazıp gerçeklemek.

Her görevde kendi kodumuzun sonucunu OpenCV (veya scikit-image) ile sayısal olarak karşılaştırdık, parametrelerin etkisini ölçtük ve bütün sonuçları `sonuclar/` klasörüne kaydettik.

| Dosya | Kaynak | Kullanım |
|---|---|---|
| `veri/kahve.png` | `skimage.data.coffee()`, 600 x 400 (Hafta 11 ile aynı) | Ana görüntü. ROI: fincan, `(x, y, w, h) = (180, 25, 230, 230)` |
| `veri/kedi.png` | `skimage.data.chelsea()`, 451 x 300 | Negatif örnekler (başka nesne) |
| `veri/tugla.png` | `skimage.data.brick()`, 512 x 512 | Negatif örnekler (başka doku) |

![ROI](sonuclar/g1_roi.png)

## Derleme ve Çalıştırma

C++17 ve OpenCV 4 gerekir (OpenCV 4.6 ile denendi). Ek kütüphane gerekmez. Programlar `Hafta13` klasöründen çalıştırılmalıdır.

```bash
cd Hafta13
for g in gorev_1 gorev_2 gorev_3; do
  g++ -std=c++17 -O2 $g/main.cpp -o $g/$g $(pkg-config --cflags --libs opencv4)
done

./gorev_1/gorev_1                          # varsayılan: veri/ okunur, sonuclar/ klasörüne yazılır
./gorev_1/gorev_1 veri sonuclar 180 25 230 230   # başka bir ROI: x y w h
./gorev_2/gorev_2
./gorev_3/gorev_3

# LBP doğrulaması (scikit-image ile), gorev_2'den sonra:
python3 dogrulama/lbp_skimage_karsilastir.py
```

Kök klasördeki `CMakeLists.txt` bu programları `Hafta13_gorev_1` … `Hafta13_gorev_3` adıyla derler. Her program bütün sonuçları hem ekrana hem `sonuclar/g*_rapor.txt` dosyasına yazar. Süreler 2 çekirdekli bir makinede ölçüldü ve çalıştırmadan çalıştırmaya yaklaşık %5-10 değişir. Doğruluk, AUC ve uzaklık değerleri her çalıştırmada aynıdır.

Ortak kod `ortak/vektor_ortak.hpp` içindedir:

| Bölüm | İçerik |
|---|---|
| Renk histogramı | marjinal BGR, ortak 3B BGR, HSV H-S; döngüyle elle sayım ve aynı vektörlerin `cv::calcHist` sürümleri |
| LBP | temel 3x3 (256 kod), döndürmeye karşı değişmez uniform LBP (riu2), ızgaralı LBP |
| HOG | `cv::HOGDescriptor` ile **birebir aynı** sonucu veren kendi gerçeklememiz |
| Diğer öznitelikler | renk momentleri, Hu momentleri (elle) |
| Vektör işlemleri | L1/L2 normalizasyon, parçaları ağırlıklı birleştirme |
| Ölçütler | 8 ölçüt, hepsi aynı imza: `double f(const Vektor&, const Vektor&)`, fonksiyon pointer (`OlcutFonk`) ile çağrılır |
| Değerlendirme kümesi | aynı ROI'nin 12 bozulmuş hali (pozitif) ve 29 başka bölge (negatif); AUC ve ayırma payı |

### Değerlendirme kümesi

Bir öznitelik vektörünün iyi olup olmadığını ölçmek için iki şeye bakılır:

- **Aynı nesne bozulunca vektör yakın kalmalı.** Pozitifler, fincan ROI'sinin 12 farklı bozulmuş halidir: 4/8/16 px kaydırma, parlaklık `0.6I+40`, kontrast `1.3I-10`, 10° ve 20° döndürme, 0.9 ve 1.1 ölçek, Gauss bulanıklık σ=2, Gauss gürültü σ=10, JPEG kalite 25.
- **Başka bir bölgenin vektörü uzak olmalı.** Negatifler 29 bölgedir: kahve.png'de ROI ile örtüşmeyen 15 bölge, kedi.png'den 7, tugla.png'den 7.

Bu kümeden iki ölçüm hesaplanır:

- **AUC:** rastgele seçilen bir pozitifin, rastgele seçilen bir negatiften sorguya daha yakın olma olasılığı. 1 = mükemmel, 0.5 = yazı tura.
- **Ayırma payı:** (en yakın negatif − en uzak pozitif) / bütün uzaklıkların aralığı. Pay > 0 ise tek bir eşikle bütün örnekler doğru ayrılır.

---

## Görev 1 - ROI renk histogramı → öznitelik vektörü

`gorev_1/main.cpp`

Histogram, ROI'deki her piksel döngüyle tek tek dolaşılarak sayılır. Bir değerin hangi seleye düştüğü `sele = deger * seleSayisi / aralik` formülüyle bulunur. `deger / (aralik / seleSayisi)` yazılmadı, çünkü aralık sele sayısına tam bölünmüyorsa son seleler kayar (örneğin H için 180 / 16).

Vektörler **L1 normalize** edilir, yani toplamları 1 olur. Böylece farklı boyuttaki ROI'ler karşılaştırılabilir (bkz. 4c).

| Vektör | Boyut | Ne tutar |
|---|---|---|
| a) marjinal BGR, 16 sele | 48 | Her kanal ayrı ayrı selelenir: `[B0..B15, G0..G15, R0..R15]` |
| b) ortak 3B BGR, 8 sele | 512 (71'i dolu) | `(b, g, r)` hücreleri. Renklerin birlikte görülmesini korur. Marjinal histogramda kırmızı+mavi ile mor aynı görünebilir. |
| c) HSV H-S, 30 x 32 | 960 (155'i dolu) | Ton x doygunluk. Parlaklık (V) kullanılmaz. |

![Görev 1](sonuclar/g1_panel.png)

- R kanalı 192–255 aralığında (R12–R15) yoğun: kırmızı fincan ve krem rengi kahve.
- B kanalının tepesi B0'da: gölgedeki koyu kırmızı bölgeler.
- B13 ve G14'teki ikinci tepeler fincanın beyaz iç yüzeyi. 3B histogramın en dolu hücreleri de turuncu kahve, koyu kırmızı fincan ve beyaz iç yüzeydir.

Vektörler CSV olarak da kaydedildi: `g1_vektor_marjinal_bgr16.csv`, `g1_vektor_3b_bgr8.csv`, `g1_vektor_hs30x32.csv`.

### Doğrulama: `cv::calcHist`

Aynı ROI ve aynı sele sayısıyla, 3 vektör türü x 4–5 sele sayısı denendi. H için 180'e tam bölünmeyen 7x9 sele de denendi.

| Vektör | Sele sayıları | En büyük fark | Kendi (ms) | calcHist (ms) |
|---|---|---|---|---|
| marjinal BGR | 4, 8, 16, 32, 64 | **0** | ~0.17 | ~0.09 |
| ortak 3B BGR | 4, 8, 16, 32 | **0** | 0.15–0.25 | 0.12–0.26 |
| HSV H-S | 4, 8, 16, 32, 64 ve 7x9 | **0** | ~0.20 | ~0.16 |

Kendi sayımımız bütün durumlarda `cv::calcHist` ile **birebir aynı**. calcHist optimize edildiği için (SIMD, paralel) yaklaşık 2 kat hızlı.

### Parametre analizi

**4a) Sele sayısı** (ölçüt: Bhattacharyya)

| Vektör | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| marjinal BGR, AUC | 0.957 | 0.937 | 0.928 | 0.922 | 0.899 |
| ortak 3B BGR, AUC | 0.937 | 0.899 | 0.894 | 0.882 | - |
| HSV H-S, AUC | 0.937 | 0.937 | 0.899 | 0.851 | 0.851 |

![Sele analizi](sonuclar/g1_sele_analizi.png)

- Sele sayısı arttıkça vektör uzar ve ayrıntı artar, ama AUC düşer. Gürültü, JPEG ve kaydırma gibi küçük bozulmalar pikselleri komşu selelere taşır. Sele daraldıkça bu daha çok sele değişimi demektir.
- 3B histogram en hızlı bozulur: hücre sayısı n³ ile artar, her hücreye az piksel düşer.
- Hiçbir ayarda ayırma payı > 0 olmadı. Parlaklık örneği her renk histogramını başka bir bölge kadar uzaklaştırıyor (4b). **Renk tek başına yetmez.**
- Öneri: 8 sele. H-S'de 4 ile aynı AUC'yi verip 4 kat ayrıntı taşır. Birleşik vektörde H-S 8x8 kullanıldı.

**4b) Renk uzayı ve ışık değişimi** (16 sele; değer = uzaklık / medyan negatif uzaklık; 1 = tipik başka bir bölge kadar farklı)

| Vektör | 0.5·I | 0.7·I | 1.3·I | I + 40 | gama 1.5 |
|---|---|---|---|---|---|
| marjinal BGR | 1.309 | 1.049 | 0.710 | 0.906 | 0.499 |
| ortak 3B BGR | 1.358 | 1.280 | 1.149 | 1.238 | 0.747 |
| HSV H-S | **0.051** | **0.041** | 0.896 | 1.400 | 0.666 |

![Işık dayanıklılığı](sonuclar/g1_isik_dayanikliligi.png)

- **Çarpımsal karartmada** (0.5I, 0.7I) H-S neredeyse hiç değişmiyor. H ve S, R:G:B oranına bağlıdır ve V kullanılmaz. Aynı karartma BGR histogramlarında bütün kütleyi başka selelere taşır.
- **1.3I'da** kırmızı kanal 255'te kırpılır, oran bozulur ve H-S de etkilenir.
- **Toplamsal değişimde** (I+40) en kötü sonucu H-S verir. Sabit eklemek S = (max−min)/max değerini büyük ölçüde düşürür.
- Sonuç: hiçbir renk vektörü her ışık değişimine dayanıklı değildir.

**4c) ROI boyutu ve normalizasyon** (ROI merkezi sabit, kenar uzunluğu ölçeklendi)

| Ölçek | Piksel | Ham sayım L1 | Normalize L1 (0..2) |
|---|---|---|---|
| 0.50 | 13 225 | 119 025 | 0.733 |
| 0.75 | 29 584 | 69 948 | 0.348 |
| 1.00 | 52 900 | 0 | 0 |
| 1.25 | 81 508 | 85 824 | 0.301 |

Ham sayımda uzaklık piksel sayısıyla büyür ve farklı boyuttaki ROI'ler karşılaştırılamaz. L1 normalizasyonundan sonra vektör bir olasılık dağılımı olur ve uzaklık sadece renk dağılımındaki değişimi ölçer. 0.5'te ROI sadece fincanın içini kapsadığı için dağılım gerçekten değişiyor.

---

## Görev 2 - LBP, HOG ve diğer öznitelik vektörleri

`gorev_2/main.cpp`

### 1. LBP

**Temel 3x3 LBP:** her pikselin 8 komşusu merkezle karşılaştırılır. `komşu >= merkez` ise o bit 1 olur. Kod 0..255 arasındadır. Program bir pikseli adım adım hesaplayıp fonksiyonun sonucuyla karşılaştırır:

```
  161 162 162      bit sırası:  0 1 2
  157 [156] 157                 7 c 3
  154 156 155                   6 5 4
bitler (0..7) = 1,1,1,1,0,1,0,1  ->  1+2+4+8+32+128 = 175   (lbp3x3 sonucu: 175, AYNI)
```

**Uniform LBP (riu2, Ojala 2002):** P komşu, R yarıçaplı çember üzerinde çift doğrusal ara değerle örneklenir.
- 0↔1 geçişi en fazla 2 olan desenler (düz, kenar, köşe, nokta) "1 olan bit sayısı" ile kodlanır: 0..P.
- Diğer bütün desenler tek bir koda (P+1) toplanır.
- P = 8 için 10 boyutlu ve **döndürmeye karşı değişmez** bir vektör elde edilir.

| LBP türü | Boyut | `calcHist` ile fark |
|---|---|---|
| temel 3x3 | 256 | 0 |
| riu2 P=8 R=1 | 10 | 0 |
| riu2 P=16 R=2 | 18 | 0 |
| riu2 P=24 R=3 | 26 | 0 |
| riu2 P=8 R=1, 4x4 ızgara | 160 | - |

riu2 P=8 R=1 vektörü (kod 0..9): `0.0475 0.0595 0.0338 0.0969 0.2228 0.1373 0.0667 0.0806 0.1221 0.1327`. En sık kod 4'tür (kenar deseni: komşuların yarısı merkezden parlak).

**Doğrulama, scikit-image** (`dogrulama/lbp_skimage_karsilastir.py`, kenar şeridi hariç):

| P | R | Aynı kod | Histogram farkı |
|---|---|---|---|
| 8 | 1 | **%100.000** | 0 |
| 16 | 2 | %99.855 (73 piksel) | 2.2e-4 |
| 24 | 3 | %99.961 (19 piksel) | 1.2e-4 |

P=16 ve P=24'teki az sayıdaki farkın nedeni: scikit-image komşu konumlarını 5 basamağa yuvarlıyor (0.70711), biz tam değeri kullanıyoruz. Konumlar aynı şekilde yuvarlanınca fark 0 piksele iniyor (denendi). Yani algoritma aynı, fark sadece sayısal yuvarlamadan geliyor.

**Değişmezlik testleri:**
- **90° döndürme:** temel LBP histogramı değişiyor (ki-kare 0.171, çünkü bitler kayıyor). riu2 histogramı **değişmiyor** (ki-kare 0.000000).
- **I + 20:** temel LBP kodlarının %91.9'u aynı kalıyor. Farklı olanlar 255'te kırpılan bölgede (ROI'nin %9.6'sı). LBP sadece sıralamaya baktığı için kırpılma olmasa monoton ışık değişimine tam değişmezdir.

![LBP](sonuclar/g2_lbp_panel.png)

### 2. HOG

ROI 64x64 pencereye ölçeklenir (`INTER_AREA`). Ayarlar: hücre 8x8, blok 2x2 hücre, adım 1 hücre, 9 yön selesi. Vektör boyutu 7 x 7 blok x 4 hücre x 9 sele = **1764**.

Kendi HOG'umuz `cv::HOGDescriptor`'ın yaptığı her adımı aynı şekilde uygular:

1. Gama: `sqrt(I)`.
2. `[-1 0 1]` gradyanı (kenarlarda REFLECT_101).
3. İşaretsiz yön, iki komşu seleye doğrusal oy.
4. Blok içinde Gauss ağırlığı, σ = (16+16)/8.
5. Hücreler arası uzamsal çift doğrusal ara değer.
6. L2-Hys normalizasyonu: `v/(|v|+0.1·36)`, 0.2'de kırpma, `v/(|v|+1e-3)`.
7. Sıralama: önce bloklar, sonra hücreler sütun sütun.

**Doğrulama, `cv::HOGDescriptor::compute`** (aynı ayarlarla):

| Pencere / hücre | Boyut | En büyük fark | Kosinüs | Kendi (ms) | OpenCV (ms) |
|---|---|---|---|---|---|
| 64x64 / 8 | 1764 | 1.0e-07 | 1.0000000000 | 0.39 | 0.07 |
| 64x64 / 16 | 324 | 1.2e-07 | 1.0000000000 | 0.33 | 0.07 |
| 128x128 / 8 | 8100 | 1.6e-07 | 1.0000000000 | 1.79 | 0.25 |
| 128x128 / 16 | 1764 | 1.6e-07 | 1.0000000000 | 1.57 | 0.25 |
| 64x128 / 8 | 3780 | 1.1e-07 | 1.0000000000 | 0.83 | 0.13 |

Fark sadece float yuvarlamasından geliyor. Yani kendi HOG'umuz OpenCV ile **birebir aynı**. Her bloğun L2 normu 0.9975–0.9987 (L2-Hys sonrası ≈ 1).

![HOG](sonuclar/g2_hog_panel.png)

### 3. Diğer öznitelikler

**Renk momentleri** (Stricker & Orengo 1995). Her kanalın ortalaması, standart sapması ve çarpıklığının küp kökü alınır: 9 boyut, /255 ile ölçeklenir.

| Kanal | Ortalama | Std | Çarpıklık^(1/3) |
|---|---|---|---|
| B | 82.72 | 75.39 | 69.56 |
| G | 121.76 | 75.44 | −28.02 |
| R | 185.24 | 59.13 | −58.05 |

Doğrulama `cv::meanStdDev` ile, çarpıklık için de `cv::pow` ve `cv::mean` ile yapıldı. En büyük fark 9.1e-12. B'nin çarpıklığı pozitif: piksellerin çoğu koyu, az sayıdaki beyaz piksel dağılımı sağa çekiyor.

**Hu momentleri** (Hu 1962). Öteleme, ölçek ve döndürmeye karşı değişmez 7 sayıdır. Önce gri seviye ağırlıklı hali yazılıp `cv::HuMoments` ile doğrulandı (bağıl fark 4e-11). Ama bu halinin iki sorunu var:

- **Parlaklığa bağlı:** `eta_pq = mu_pq / m00^(1+(p+q)/2)` ifadesinde I, c ile çarpılınca eta 1/c olur. 0.5·I ile h1 tam 2 katına çıkıyor.
- **h5..h7 kararsız:** bu değerler 1e-20 mertebesinde ve işaretleri gürültüyle değişiyor (−25 → +26). Analizde AUC 0.48 veriyor, yani yazı turadan kötü.

**Çözüm:**
- Şekil önce **Otsu eşiklemesiyle 0/1 maskeye** çevrilir. Hu'nun asıl kullanımı ikili şekillerdir.
- Vektör `-log10|h|` olarak alınır.
- Doğrulama `cv::moments(maske, binaryImage=true)` ile yapıldı, bağıl fark 6.3e-13.

| -log10\|h\| | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---|---|---|---|---|---|---|
| orijinal | 0.691 | 2.842 | 3.804 | 5.413 | 10.190 | 6.917 | 10.155 |
| 90° döndürme | 0.691 | 2.842 | 3.804 | 5.413 | 10.190 | 6.917 | 10.155 |
| 0.5 ölçek | 0.692 | 2.827 | 3.810 | 5.466 | 10.712 | 6.900 | 10.118 |
| parlaklık 0.6I+40 | 0.691 | 2.841 | 3.803 | 5.412 | 10.207 | 6.907 | 10.139 |

![Hu maskesi](sonuclar/g2_hu_maske.png)

### 4. Birleşik öznitelik vektörü

| Parça | İndeks | Boyut |
|---|---|---|
| renk H-S 8x8 | 0..63 | 64 |
| LBP riu2 P=8 R=1, Gauss σ=2, 4x4 ızgara | 64..223 | 160 |
| HOG 64x64 | 224..1987 | 1764 |
| renk momentleri | 1988..1996 | 9 |
| Hu (maske) | 1997..2003 | 7 |
| **toplam** | | **2004** |

Parçaların boyutu çok farklı (HOG 1764, Hu 7). Değer ölçekleri de farklı: Hu log değerleri 0..30, histogramlar 0..1. Ham haliyle uç uca eklenirse HOG ve Hu uzaklığa hâkim olur. Bu yüzden her parça önce **L2 ile birim uzunluğa** getirilir, sonra `sqrt(ağırlık)` ile çarpılır. Sonuçta |v|² = 1 olur ve her parçanın Öklid uzaklığına katkısı kendi ağırlığıyla sınırlanır.

Kayıt dosyaları:
- `g2_vektor_birlesik.csv`
- `g2_vektorler.yml`: bütün parçalar, `cv::FileStorage` ile okunabilir.
- Her parça için ayrı bir CSV.

![Birleşik vektör](sonuclar/g2_birlesik_vektor.png)

### 5. Parametre analizi

| Öznitelik | Boyut | Süre (ms) | Ölçüt | AUC | Ayırma payı |
|---|---|---|---|---|---|
| LBP temel 256 | 256 | 2.0 | Bhattacharyya | 0.753 | −0.631 |
| LBP riu2 P8 R1 | 10 | 5.0 | Bhattacharyya | 0.606 | −0.794 |
| LBP riu2 P16 R2 | 18 | 10.0 | Bhattacharyya | 0.741 | −0.770 |
| LBP riu2 P24 R3 | 26 | 15.6 | Bhattacharyya | 0.776 | −0.728 |
| LBP P8R1, Gauss σ=1 | 10 | 5.1 | Bhattacharyya | 0.948 | −0.221 |
| LBP P8R1, Gauss σ=2 | 10 | 5.2 | Bhattacharyya | 0.957 | −0.207 |
| LBP P8R1, 4x4 ızgara | 160 | 5.0 | Bhattacharyya | 0.744 | −0.710 |
| **LBP P8R1, 4x4 ızgara, σ=2** | 160 | 5.4 | Bhattacharyya | **1.000** | **0.216** |
| **HOG 64, hücre 8** | 1764 | 0.5 | 1 − kosinüs | **1.000** | **0.304** |
| HOG 64, hücre 16 | 324 | 0.4 | 1 − kosinüs | 1.000 | 0.226 |
| HOG 128, hücre 8 | 8100 | 2.0 | 1 − kosinüs | 1.000 | 0.231 |
| HOG 128, hücre 16 | 1764 | 1.9 | 1 − kosinüs | 1.000 | 0.238 |
| Renk momentleri | 9 | 0.3 | Öklid | 1.000 | 0.130 |
| Hu, gri seviye (log) | 7 | 0.6 | Öklid | 0.483 | −0.687 |
| **Hu, maske** | 7 | 0.6 | Öklid | **1.000** | 0.013 |
| Renk H-S 8x8 | 64 | 0.2 | Bhattacharyya | 0.937 | −0.334 |
| **Birleşik** | 2004 | 7.1 | Öklid | **1.000** | 0.103 |

![AUC](sonuclar/g2_auc.png)

Hangi öznitelik hangi bozulmaya dayanıklı? Tablodaki değer: pozitif uzaklık / medyan negatif uzaklık.

![Bozulma tablosu](sonuclar/g2_bozulma_tablosu.png)

- **LBP**, ham haliyle bulanıklık, gürültü ve JPEG'de (> 2) başka bir bölgeden de uzak kalıyor. Bu bozulmalar tam da LBP'nin ölçtüğü 3x3 mikro dokuyu değiştirir.
  - Gauss ön işlemesi bu gürültüyü bastırır.
  - 4x4 ızgara "hangi doku nerede" bilgisini ekler.
  - İkisi birlikte AUC'yi 0.61'den 1.00'e çıkarıyor.
- **HOG**'un zayıf noktası kaydırma ve döndürme (16 px kaydırmada 0.25, 20° döndürmede 0.28), ama ışık, bulanıklık, gürültü ve JPEG'e en dayanıklı olanı (~0.01): gradyan yönleri ve blok normalizasyonu. 128x128 pencere 4.6 kat uzun vektör ve 4 kat süre için ek kazanç sağlamıyor.
- **Renk H-S**, geometrik değişimlere dayanıklı (≤ 0.13), ama toplamsal ışıkta başka bir bölgeden de uzak.
- **Hu maske**, döndürme ve ışığa dayanıklı, ama 7 sayı az bilgi taşır: ayırma payı sadece 0.013.
- **Birleşik vektörde** hiçbir bozulma 0.8'i geçmiyor. Her parça başka bir bozulmaya dayanıklı ve zayıflıklar birbirini dengeliyor.

**Neden tek başına HOG yetmez?** Bu kümede en büyük payı HOG veriyor, ama HOG gri görüntüye bakar. R ve B kanalları takas edilmiş fincan (aynı şekil, mavi fincan) başka bir nesne sayılmalı:

| Öznitelik | Mavi fincan uzaklığı / medyan negatif |
|---|---|
| HOG | 0.003 (aynı sanıyor) |
| LBP 4x4 σ=2 | 0.239 (aynı sanıyor) |
| Renk H-S | 2.775 |
| **Birleşik** | **1.168** (bütün pozitiflerden uzak: ayırıyor) |

![Renk takası](sonuclar/g2_renk_takas.png)

---

## Görev 3 - İki öznitelik vektörünün yakınlığını ölçen ölçüt

`gorev_3/main.cpp`

### 1. Ölçütler

Hepsi `ortak/vektor_ortak.hpp` içinde aynı imzaya sahiptir ve fonksiyon pointer ile çağrılır:

```cpp
typedef double (*OlcutFonk)(const Vektor&, const Vektor&);
struct Olcut { std::string ad; OlcutFonk f; bool benzerlik; };
std::vector<Olcut> olcutler() {
    return {{"Oklid (L2)", &oklid, false}, {"Manhattan (L1)", &manhattan, false}, {"Kosinus", &kosinus, true},
            {"Ki-kare", &kiKare, false}, {"Ki-kare simetrik", &kiKareSimetrik, false}, {"Kesisim", &kesisim, true},
            {"Bhattacharyya", &bhattacharyya, false}, {"Korelasyon", &korelasyon, true}};
}
```

| Ölçüt | Formül | Tür |
|---|---|---|
| Öklid (L2) | √Σ(aᵢ − bᵢ)² | uzaklık |
| Manhattan (L1) | Σ\|aᵢ − bᵢ\| | uzaklık |
| Kosinüs | a·b / (\|a\|\|b\|) | benzerlik, yön |
| Ki-kare | Σ(aᵢ − bᵢ)² / aᵢ | uzaklık, **asimetrik** (OpenCV CHISQR) |
| Ki-kare simetrik | 2Σ(aᵢ − bᵢ)² / (aᵢ + bᵢ) | uzaklık (OpenCV CHISQR_ALT) |
| Kesişim | Σ min(aᵢ, bᵢ) | benzerlik, histogram için 0..1 |
| Bhattacharyya | √(1 − Σ√(aᵢbᵢ) / √(Σa·Σb)) | uzaklık, 0..1, dağılımların örtüşmesi |
| Korelasyon | Pearson r | benzerlik, −1..1 |

### 2. Doğrulama

123 vektör çifti kullanıldı: renk, LBP ve HOG vektörleri.

| Ölçüt | OpenCV karşılığı | En büyük bağıl fark |
|---|---|---|
| Öklid | `cv::norm(NORM_L2)` | 5.0e-07 |
| Manhattan | `cv::norm(NORM_L1)` | 4.8e-07 |
| Kosinüs | `Mat::dot / cv::norm` | 1.1e-07 |
| Ki-kare | `compareHist(CHISQR)` | 4.8e-07 |
| Ki-kare simetrik | `compareHist(CHISQR_ALT)` | 4.7e-07 |
| Kesişim | `compareHist(INTERSECT)` | 2.2e-08 |
| Bhattacharyya | `compareHist(BHATTACHARYYA)` | 2.2e-07 |
| Korelasyon | `compareHist(CORREL)` | 5.1e-08 |

Farklar float (OpenCV) ile double (bizim) hesap arasındaki yuvarlamadan geliyor.

Özellik kontrolü:
- Bütün ölçütlerde f(a, a) = 0 (uzaklık) veya 1 (benzerlik).
- Sadece ki-kare simetrik değil: f(a,b) = 12.34 iken f(b,a) = 0.86. Çünkü aᵢ'ye bölüyor, ve aᵢ = 0 olan selelerdeki farkları hiç cezalandırmıyor.

### 3. Önerilen ölçüt: birleşik uzaklık D

İki ROI'nin öznitelik setleri parça parça karşılaştırılır. Her parça kendine uygun ölçütle ölçülür ve 0..1 aralığına getirilir:

| Parça | Ölçüt | Neden |
|---|---|---|
| renk H-S | Bhattacharyya | histogram: dağılımların örtüşmesi |
| LBP | Bhattacharyya | histogram |
| HOG | 1 − kosinüs | HOG elemanları ≥ 0, yani 0..1. Bloklar zaten normalize, önemli olan yön. |
| renk momentleri | \|a−b\| / (\|a\|+\|b\|) | göreli Öklid; üçgen eşitsizliğine göre 0..1 |
| Hu (maske) | \|a−b\| / (\|a\|+\|b\|) | göreli Öklid |

**D = Σ wₖ dₖ / Σ wₖ** (wₖ = 1).

D'nin özellikleri:
- 0 ≤ D ≤ 1.
- D(a,a) = 0.
- D(a,b) = D(b,a).
- Hiçbir parça tek başına baskın olamaz.
- Sonuç parça parça okunabilir. Örnek, sorgu ile 4 px kaydırılmış hali: renk 0.012, LBP 0.029, HOG 0.015, moment 0.005, Hu 0.010 → **D = 0.014**. Başka bir bölgeyle: HOG 0.568, Hu 0.511 → **D = 0.356**.

### 4. Değerlendirme: hangi öznitelikte hangi ölçüt?

Kümeye bir de **zor negatifler** eklendi: rengi değiştirilmiş üç fincan (R↔B mavi, G↔R yeşil, ton +120°). Şekil ve doku aynı, renk farklı; başka nesne sayılmalılar.

![Ölçüt tablosu](sonuclar/g3_olcut_tablosu.png)
![Zor negatifler](sonuclar/g3_zor_negatifler.png)

| | AUC | Ayırma payı | Zor negatif |
|---|---|---|---|
| **Önerilen D** | **1.000** | **0.219** | **3 / 3** |
| Birleşik vektör + Manhattan | 1.000 | 0.424 | **0 / 3** |
| Birleşik vektör + Öklid | 1.000 | 0.103 | 3 / 3 |
| Birleşik vektör + korelasyon | 1.000 | 0.118 | 3 / 3 |
| Renk momentleri + Öklid | 1.000 | 0.130 | 3 / 3 |
| HOG + korelasyon | 1.000 | 0.417 | **0 / 3** |
| LBP + Bhattacharyya | 1.000 | 0.216 | **0 / 3** |
| Renk H-S + Bhattacharyya | 0.937 | −0.334 | 3 / 3 |

- **Manhattan ile kesişim** L1 normalize histogramlarda aynı sıralamayı verir: Σ\|a−b\| = 2 − 2Σmin(a,b). Tabloda renk ve LBP satırlarında bu iki sütun birebir aynı.
- **Asimetrik ki-kare** en kötüsü (renkte AUC 0.727): aᵢ = 0 olan seleleri atlıyor.
- **HOG'da** en büyük pay korelasyon (0.417) ve Manhattan'da (0.409). **LBP'de** Bhattacharyya'da (0.216).
- **Birleşik vektör + Manhattan** en büyük payı veriyor, ama rengi değişmiş fincanların hiçbirini ayıramıyor. L1 toplamında HOG'un 1764 boyutu baskın ve renk parçasının 64 boyutu eziliyor. HOG ve LBP de tek başlarına zor negatifleri aynı nesne sanıyor.
- **Önerilen D üç testi birden geçiyor**, ve üç testi geçen ölçütler arasında en büyük ayırma payı onda.

Sorguya en yakın 16 örnek, D ile sıralandı. İlk 12 sıranın hepsi aynı nesne (yeşil çerçeve), ilk negatif 13. sırada geliyor:

![Sıralama](sonuclar/g3_siralama.png)

### 5. Uygulama: dönüştürülmüş görüntüde ROI'yi bulma

kahve.png şu dönüşümlerden geçirildi: 8° döndürme, 0.95 ölçek, (18, 12) px öteleme, `0.75I+15` karartma ve σ=6 gürültü. Sorgu ROI'sinin öznitelikleriyle bu görüntü taranır: önce 10 px adımla 684 pencere, sonra en iyi konumun çevresinde 2 px adımla. ROI merkezinin gerçek yeni konumu (305.4, 156.2).

| Ölçüt | Bulunan merkez | Hata (px) |
|---|---|---|
| **Önerilen D** | (303, 157) | **2.5** |
| Sadece renk H-S | (359, 161) | **53.8** (yanlış bölge) |
| Sadece HOG | (305, 157) | 0.9 |
| Sadece LBP | (307, 155) | 2.0 |
| Birleşik vektör, Öklid | (305, 159) | 2.8 |

![Arama](sonuclar/g3_arama.png)

Karartma yüzünden renk tek başına fincanı kaçırıyor. Doku ve şekil parçaları sayesinde D, birkaç piksel hatayla doğru yeri buluyor. Sağ üstteki harita her pencerenin D değerini gösterir: parlak = yakın. Fincanın çevresinde tek ve belirgin bir tepe var.

---

## Sonuç

- **Renk histogramı:** en hızlı ve geometrik değişimlere dayanıklı. Ama ışığa hassas ve şekil bilgisi yok. 8 sele yeterli, H-S çarpımsal ışık değişimine dayanıklı.
- **LBP:** ışık sıralamasına değişmez doku tanımlayıcısı. Ham haliyle gürültüye çok hassas; Gauss ön işleme ve uzamsal ızgara bunu çözüyor.
- **HOG:** ışık, gürültü ve bulanıklığa en dayanıklı. Kaydırma ve döndürmeye hassas, renk görmüyor.
- **Renk momentleri ve Hu:** çok kısa (9 ve 7 boyut). Hu ancak ikili maskede anlamlı.
- **Birleşik vektör ve önerilen D ölçütü:** her parçanın zayıflığı diğerleriyle dengeleniyor. D, bütün pozitifleri bütün negatiflerden ve rengi değişmiş fincanlardan ayıran ölçütler arasında en büyük payı veriyor. Dönüştürülmüş görüntüde ROI'yi 2.5 px hatayla buluyor.

| Kendi gerçeklememiz | Karşılaştırılan | Sonuç |
|---|---|---|
| renk histogramları (3 tür) | `cv::calcHist` | fark **0** |
| LBP riu2 | scikit-image `local_binary_pattern` | P8R1 **%100** aynı |
| HOG | `cv::HOGDescriptor::compute` | fark < **2e-7** |
| renk momentleri | `cv::meanStdDev`, `cv::pow` | fark 9e-12 |
| Hu momentleri | `cv::HuMoments` | bağıl fark < 1e-10 |
| 8 yakınlık ölçütü | `cv::compareHist`, `cv::norm` | bağıl fark < 5e-7 |
