# Hafta 14 - Nesne Sınıflandırma

Geçen hafta (Hafta 13) yazdığımız renk histogramı, LBP ve HOG özniteliklerini ve birleşik yakınlık ölçütünü kullanarak Caltech-101'den 5 sınıfı sınıflandırdık:
- kendi k-en yakın komşu sınıflandırıcımızı yazdık ve `cv::ml::KNearest` ile karşılaştırdık,
- `cv::ml::SVM` (doğrusal ve RBF) ve `cv::ml::RTrees` modellerini eğittik.

Ödevdeki maddeler ve karşılayan yerler:

| Ödev maddesi | Nerede | Sonuç |
|---|---|---|
| 5 sınıf, sınıf başına en fazla 100 resim, tabakalı %70 / %30 bölme, sabit tohum, test eğitimde yok | `gorev_1`, `ortak/siniflandirma_ortak.hpp` (`veriSecVeBol`) | `sonuclar/bolunme.csv`, `g1_rapor.txt` |
| 128 x 128, renk + LBP + HOG, normalize edip uç uca ekleme, CV_32F matris ve CV_32S etiket | `gorev_1`, `oznitelikCikar`, `matrisYap`, `etiketYap` | 344 x 1988 CV_32F, 344 x 1 CV_32S |
| Geçen haftanın ölçütüyle kendi en yakın komşu sınıflandırıcımız ve `cv::ml::KNearest` ile karşılaştırma (k = 1, 3, 5) | `gorev_2`, `knnKarar`, `birlesikUzaklik` | `g2_rapor.txt` |
| SVM (doğrusal ve RBF, `trainAuto`) ve RTrees; modelleri dosyaya kaydetme, testte dosyadan yükleme | `gorev_3` (eğitim ve kayıt), `gorev_4` (yükleme ve test) | `modeller/*.yml.gz` |
| Her model için test doğruluğu ve karışıklık matrisi | `gorev_4` | `g4_rapor.txt`, `g4_karisiklik_*.png` |
| En iyi modeli yalnız renk / yalnız LBP / yalnız HOG / hepsi ile yeniden eğitip tablo | `gorev_4` | `g4_oznitelik_tablosu.csv` |
| Yanlış sınıflandırılan en az 5 resim ve olası nedenleri | `gorev_5` ve bu dosyanın sonu | `g5_hatalar.png`, 10 resim |

## Veri

Caltech-101 (https://data.caltech.edu/records/mzrjq-6wc02). Repoya konmadı, çünkü 137 MB. İndirip `veri/` klasörüne açmak gerekiyor:

```bash
cd Hafta14
mkdir -p veri && cd veri
unzip caltech-101.zip                       # caltech-101/101_ObjectCategories.tar.gz çıkar
cd caltech-101 && tar xzf 101_ObjectCategories.tar.gz
# sonuç: Hafta14/veri/caltech-101/101_ObjectCategories/<sinif>/image_XXXX.jpg
```

| Sınıf | Klasörde | Seçilen | Eğitim | Test |
|---|---|---|---|---|
| airplanes | 800 | 100 | 70 | 30 |
| Motorbikes | 798 | 100 | 70 | 30 |
| watch | 239 | 100 | 70 | 30 |
| bonsai | 128 | 100 | 70 | 30 |
| butterfly | 91 | 91 | 64 | 27 |
| **toplam** | | **491** | **344** | **147** |

- **Seçim ve bölme:** Her sınıfın dosyaları önce adına göre sıralanır, sonra `std::mt19937(42)` ile karıştırılır. Karıştırma Fisher-Yates ile elle yazıldı, çünkü `std::shuffle` derleyiciye göre farklı sıra verebilir; böylece her makinede aynı seçim çıkar. İlk 100 resim alınır, bunların ilk %70'i eğitime ayrılır. Bölme sınıf içinde yapıldığı için sınıf oranları korunur (tabakalı bölme).
- **Bölmenin kaydı:** Sonuç `sonuclar/bolunme.csv` dosyasında. Eğitim ve test kümelerinin kesişmediği programda `CV_Assert` ile kontrol ediliyor (ortak resim: 0).
- **Test kümesi eğitimde hiç kullanılmadı:**
  - Normalizasyon her resmin kendi vektörüyle yapılıyor; küme ortalaması ya da standart sapması kullanılmıyor.
  - `trainAuto`'nun çapraz doğrulaması sadece eğitim verisinde çalışıyor.
  - Görev 3 test dosyasını hiç okumuyor.
  - Test kümesi yalnızca Görev 2'deki k-NN tahmininde ve Görev 4'te kullanılıyor.

![Örnekler](sonuclar/g1_ornekler.png)

## Derleme ve Çalıştırma

C++17 ve OpenCV 4 (`opencv_ml` modülü dahil). OpenCV 4.6 ile denendi. Programlar `Hafta14` klasöründen ve sırayla çalıştırılmalı:

```bash
cd Hafta14
for g in gorev_1 gorev_2 gorev_3 gorev_4 gorev_5; do
  g++ -std=c++17 -O2 $g/main.cpp -o $g/$g $(pkg-config --cflags --libs opencv4)
done

./gorev_1/gorev_1   # veri seçimi, bölme, öznitelikler      (~3 s)
./gorev_2/gorev_2   # kendi k-NN ve cv::ml::KNearest         (<1 s)
./gorev_3/gorev_3   # SVM ve RTrees eğitimi, kayıt           (~2 dk, çoğu 5 katlı çapraz doğrulama)
./gorev_4/gorev_4   # modelleri dosyadan yükleyip test        (~5 s)
./gorev_5/gorev_5   # yanlış sınıflandırılan resimler         (<1 s)
```

Varsayılan veri klasörü `veri/caltech-101/101_ObjectCategories`. Başka bir yer için ilk argüman verilir: `./gorev_1/gorev_1 /yol/101_ObjectCategories`.

- Kök klasördeki `CMakeLists.txt` de bu programları `Hafta14_gorev_1` … `Hafta14_gorev_5` adıyla derler.
- Her programın çıktısı `sonuclar/gN_rapor.txt` dosyasına da yazılır.
- Bütün rastgelelik sabit tohumla yapıldığı için sonuçlar her çalıştırmada aynı çıkar: bölme, `trainAuto` katları ve RTrees için `cv::theRNG().state = 42`.

Ortak kod iki dosyada:
- `ortak/siniflandirma_ortak.hpp`: veri, öznitelik matrisi, kendi k-NN'imiz, karışıklık matrisi ve model eğitimi.
- `../Hafta13/ortak/vektor_ortak.hpp`: geçen haftanın öznitelik ve ölçüt fonksiyonları, olduğu gibi `#include` ediliyor.

---

## Görev 1 - Öznitelik matrisi

Her resim önce `cv::resize` (INTER_AREA) ile **128 x 128**'e getirilir. Sonra geçen haftanın fonksiyonlarıyla üç parça çıkarılır:

| Parça | Hafta 13 fonksiyonu | Ayar | Boyut |
|---|---|---|---|
| renk | `renkHistHS` | HSV H-S histogramı, 8 x 8. V kullanılmaz, ışık değişimine daha dayanıklı. | 64 |
| LBP | `lbpUniform` + `lbpIzgaraVektoru` | riu2, P = 8, R = 1, önce Gauss σ = 2, 4 x 4 ızgara x 10 kod | 160 |
| HOG | `hogHesapla` (cv::HOGDescriptor ile birebir aynı) | 128 x 128 pencere, 16 x 16 hücre, 2 x 2 blok, 9 sele | 1764 |

- HOG'da geçen haftaki yapı korundu: 64 x 64 pencere ve 8 x 8 hücre yerine 128 x 128 pencere ve 16 x 16 hücre. İkisi de 7 x 7 blok verir, yani aynı 1764 boyut.
- **Normalizasyon:** Her parça L2 ile birim uzunluğa getirilir. Sonra parçalar 1/√3 ile çarpılıp uç uca eklenir (Hafta 13 `birlestir`, ağırlıklar eşit). Böylece satırın uzunluğu 1 olur ve 1764 boyutlu HOG, 64 boyutlu renk histogramını sırf uzun olduğu için ezmez.
- **Sonuç:** Eğitim matrisi **344 x 1988 CV_32F**, etiket vektörü **344 x 1 CV_32S**. Test matrisi 147 x 1988. Türler programda `CV_Assert` ile kontrol ediliyor.
- Öznitelikler `sonuclar/oznitelikler.yml.gz` dosyasına yazılır; diğer görevler buradan okur. Bu dosya 5,5 MB olduğu için repoya konmadı, `gorev_1` 3 saniyede yeniden üretir.

![Bir resmin öznitelikleri](sonuclar/g1_oznitelikler.png)

## Görev 2 - Kendi k-NN'imiz ve cv::ml::KNearest

**Kendi sınıflandırıcımız** (`knnKarar`) şöyle çalışıyor:
1. Test resminin bütün eğitim resimlerine uzaklığı hesaplanır.
2. En yakın k tanesi `partial_sort` ile bulunur.
3. Çoğunluk oyu alınır. Oylar eşitse, en yakın komşusu daha yakın olan sınıf seçilir.

**Geçen haftanın ölçütü:** Hafta 13 Görev 3'teki birleşik uzaklık D'nin renk, LBP ve HOG parçaları kullanıldı. Hafta 13'teki renk momentleri ve Hu parçaları bu ödevin öznitelikleri arasında olmadığı için çıkarıldı.

```
D(a, b) = ( Bhattacharyya(renk) + Bhattacharyya(LBP) + (1 - kosinüs(HOG)) ) / 3     0 = aynı, 1 = tamamen farklı
```

`cv::ml::KNearest` Öklid uzaklığı kullanıyor. Bu yüzden kendi k-NN'imizi bir de Öklid'le çalıştırdık; böylece iki gerçekleme tahmin tahmin karşılaştırılabiliyor.

| Test doğruluğu | k = 1 | k = 3 | k = 5 |
|---|---|---|---|
| kendi k-NN, birleşik uzaklık D | **%74.8** | %71.4 | %74.1 |
| kendi k-NN, Öklid | %72.8 | %70.7 | %69.4 |
| `cv::ml::KNearest` (Öklid) | %72.8 | %66.7 | %72.8 |

- **Doğrulama:** k = 1'de kendi Öklid k-NN'imiz ile `KNearest` **147 / 147** resimde aynı tahmini veriyor.
- k = 3 ve k = 5'teki farkların hepsi oy eşitliği olan resimlerde çıkıyor; rapor her birinin komşularını listeliyor. `KNearest` eşitlikte etiket numarası küçük olan sınıfı seçiyor, bizim gerçeklememiz en yakın komşuyu. Örneğin üç komşu watch, Motorbikes ve bonsai ise `KNearest` Motorbikes (etiket 1) der, biz watch deriz.
- **Geçen haftanın ölçütü Öklid'den iyi** (k = 1'de %74.8'e karşı %72.8).
- D'nin parçaları tek başına denendiğinde: HOG **%88.4**, LBP %74.1, renk %46.3. Yani eşit ağırlıklı D'de zayıf renk parçası, güçlü HOG'u aşağı çekiyor. Görev 4'teki öznitelik tablosu da aynı sonucu verdi.

![Kendi k-NN karışıklık matrisi](sonuclar/g2_karisiklik_kendi_knn_D.png)

## Görev 3 - SVM ve RTrees eğitimi

Üç model de aynı 1988 boyutlu matrisle, **sadece eğitim kümesiyle** eğitildi ve `modeller/` klasörüne kaydedildi. Görev 3 test kümesini hiç okumuyor.

| Model | Seçilen parametreler | Destek vektörü | Eğitim süresi | Eğitim içi 5 katlı ÇD | Dosya |
|---|---|---|---|---|---|
| SVM doğrusal | `trainAuto` → C = 12.5 | 217 | 1.5 s | %91.6 | `modeller/svm_dogrusal.yml.gz` |
| SVM RBF | `trainAuto` → C = 312.5, γ = 0.03375 | 218 | 23 s | %91.0 | `modeller/svm_rbf.yml.gz` |
| RTrees | 300 ağaç, derinlik ≤ 25, bölmede √1988 ≈ 44 öznitelik | - | 1 s | %91.6 | `modeller/rtrees.yml.gz` |

- **SVM:** Tip `C_SVC`. `trainAuto` eğitim verisi üzerinde 10 katlı çapraz doğrulama yapıyor; `balanced = true` olduğu için katlar sınıf oranlarını koruyor. OpenCV'nin varsayılan ızgaraları kullanıldı: C 0.1..500 ve γ 1e-5..0.6, logaritmik adımlarla. Doğrusal çekirdekte γ kullanılmaz.
- **RTrees:** Rastgelelik `cv::theRNG().state = 42` ile sabitlendi; aynı veriyle her eğitim aynı modeli verir.
- **Kayıt kontrolü:** Dosyadan yüklenen her model, bellekteki modelle 344 / 344 eğitim resminde aynı tahmini veriyor.
- **Eğitim içi çapraz doğrulama:** Modelleri test kümesine bakmadan karşılaştırmak için yapıldı. Her katta model baştan eğitiliyor; SVM'de parametreler de o katta `trainAuto` ile seçiliyor. Üç model de %91-92 arasında; aralarındaki fark birkaç resim kadar.

## Görev 4 - Test: doğruluk ve karışıklık matrisleri

Modeller **dosyadan yüklenip** (`cv::Algorithm::load`) test kümesinde çalıştırıldı. k-NN tahminleri Görev 2'den alındı.

| Model | Test doğruluğu |
|---|---|
| **RTrees** | **%93.2** (137 / 147) |
| SVM doğrusal | %89.8 (132 / 147) |
| SVM RBF | %89.8 (132 / 147) |
| kendi k-NN (D), k = 1 | %74.8 (110 / 147) |
| kendi k-NN (D), k = 5 | %74.1 |
| `cv::ml::KNearest`, k = 1 | %72.8 |
| `cv::ml::KNearest`, k = 5 | %72.8 |
| kendi k-NN (D), k = 3 | %71.4 |
| `cv::ml::KNearest`, k = 3 | %66.7 |

Bütün modellerin karışıklık matrisleri ve sınıf başına duyarlılık değerleri `g4_rapor.txt` dosyasında. Her biri ayrıca `g4_karisiklik_<model>.png` olarak kaydedildi.

![Karışıklık matrisleri](sonuclar/g4_karisiklik_panel.png)

### En iyi model ve öznitelik karşılaştırması

Test doğruluğu en yüksek eğitilen model RTrees çıktı. RTrees; yalnız renk, yalnız LBP, yalnız HOG ve hepsi birlikte olmak üzere dört kez yeniden eğitildi. Her seferinde yine sadece eğitim kümesi kullanıldı, model `modeller/rtrees_<oznitelik>.yml.gz` olarak kaydedildi, dosyadan yüklenip test edildi.

| RTrees, öznitelikler | Boyut | Test doğruluğu |
|---|---|---|
| yalnız renk (H-S) | 64 | %59.9 |
| yalnız LBP | 160 | %74.8 |
| yalnız HOG | 1764 | **%93.2** |
| hepsi birlikte | 1988 | **%93.2** |

Yorum:
- Bu beş sınıfı en iyi **şekil (HOG)** ayırıyor: uçağın yatay gövdesi, motosikletin iki tekerleği, saatin yuvarlak kadranı, bonsainin gövdesi ve saksısı.
- Renk tek başına zayıf (%59.9). Aynı sınıfın resimleri çok farklı renklerde olabiliyor (kırmızı ya da gri uçak), farklı sınıfların arka planları ise aynı renkte olabiliyor (yeşil çimen, beyaz fon).
- Renk ve LBP eklemek HOG'a göre bir şey kazandırmadı: ikisi de %93.2. RTrees her bölmede en ayırt edici öznitelikleri seçtiği için zayıf parçalar sonucu bozmuyor, ama iyileştirmiyor da.
- Görev 2'de durum farklıydı: eşit ağırlıklı D'de HOG tek başına %88.4 verirken üç parça birlikte %74.8 verdi. k-NN zayıf parçayı ayıklayamıyor, RTrees ayıklayabiliyor.

Not: En iyi model, ödevin istediği gibi test doğruluğuna göre seçildi. Görev 3'teki eğitim içi çapraz doğrulamada RTrees ile doğrusal SVM eşit (%91.6), RBF SVM iki resim geride (%91.0). Yani test kümesindeki üstünlük (5 resim) küçük bir fark.

## Görev 5 - Yanlış sınıflandırılan resimler

En iyi model (RTrees, bütün öznitelikler) 147 test resminden **10'unu** yanlış sınıflandırdı. `g5_hatalar.png` dosyasında her hata için üç resim yan yana duruyor:
- yanlış sınıflandırılan test resmi,
- **T:** tahmin edilen sınıftaki en yakın eğitim resmi,
- **G:** gerçek sınıftaki en yakın eğitim resmi.

En yakın resimler birleşik uzaklık D ile bulundu. `g5_rapor.txt` her hata için T'ye ve G'ye olan renk, LBP ve HOG uzaklıklarını yazıyor. T'ye daha yakın olan parça, modeli yanlış sınıfa çeken parça olabilir.

![Hatalar](sonuclar/g5_hatalar.png)

| # | Resim | Gerçek → tahmin | T'ye daha yakın parçalar | Olası neden |
|---|---|---|---|---|
| 1 | airplanes/image_0002 | airplanes → butterfly | renk, HOG | Parlak kırmızı-turuncu küçük bir uçak, açık renkli düz bir arka plan üzerinde. Eğitimdeki uçaklar çoğunlukla gri-beyaz ve gökyüzü ya da pist üzerinde. Turuncu renk ve küçük nesne, turuncu kanatlı kelebek resmine yaklaştırıyor. |
| 2 | airplanes/image_0262 | airplanes → bonsai | renk, HOG | Uçak dik tırmanırken çekilmiş, gövde neredeyse dikey. Caltech uçaklarının hemen hepsi yandan ve yatay. HOG'un baskın dikey kenarları bonsai gövdesine benziyor. |
| 3 | airplanes/image_0377 | airplanes → butterfly | yok | En yakın komşusu bir uçak (D = 0.223); k-NN bu resmi doğru buluyor. Uçak mavi gökyüzünde küçük kalıyor ve resim 128 x 128'e sıkıştırılınca gövde inceliyor. Hata RTrees'in kendi karar sınırından kaynaklanıyor, belirgin bir parça yok. |
| 4 | airplanes/image_0210 | airplanes → bonsai | renk | Eski çift kanatlı uçak, yeşil çimen ve ağaç arka planı önünde. Eğitim uçaklarının çoğu modern jet. Yeşil-kahverengi tonlar bonsai sınıfına yakın; D'de iki sınıfa uzaklık neredeyse eşit (0.215'e karşı 0.214). |
| 5 | Motorbikes/image_0315 | Motorbikes → bonsai | renk | Motosiklet yemyeşil bitkilerin önünde. Caltech motosikletlerinin çoğu beyaz ya da düz arka planlı. Resmin büyük kısmını kaplayan yeşil, renk histogramını bonsaiye yaklaştırıyor. |
| 6 | Motorbikes/image_0258 | Motorbikes → bonsai | renk, HOG | Motosiklet bahçede, arkada ağaçlar ve çalılar var. Arka plan dokusu ve yeşil renk resmin çoğunu kaplıyor. |
| 7 | Motorbikes/image_0153 | Motorbikes → butterfly | yok | Parlak kırmızı-siyah spor motosiklet. Hiçbir parçada kelebek resmi daha yakın değil; RTrees'in karar sınırında kalan bir hata. Kırmızı-siyah renk dağılımı, turuncu-siyah kelebek kanatlarına benzeyen bir bölgeye düşmüş olabilir. |
| 8 | watch/image_0041 | watch → butterfly | LBP | Mavi kadranlı saat, sarı kumaşın üzerinde. Altın çerçeveli yuvarlak kadran, en yakın kelebekteki göz desenine (iç içe halkalar) benziyor. Kumaşın dokusu LBP'yi de kelebeğe yaklaştırıyor. |
| 9 | watch/image_0020 | watch → butterfly | LBP, HOG | Saat çapraz durmuş, arka plan bej kumaş. Kumaş dokusu ve çapraz kenarlar, kahverengi dokulu kâğıt üzerindeki kelebek resmine (T) benziyor. |
| 10 | bonsai/image_0064 | bonsai → watch | LBP, HOG | Karanlık, gölgede çekilmiş bir bonsai; saksı görünmüyor ve ağaç küçük. Koyu arka plan üzerindeki parlak lekeler, siyah kadranlı saatlere benziyor. |

**Ortak nedenler:**
1. **Öznitelikler bütün resimden çıkarılıyor.** Nesne resmin küçük bir kısmıysa arka plan (çimen, yaprak, kumaş) vektöre hâkim oluyor. 10 hatanın 4'ü bonsai yönünde (yeşil ve bitki dokusu "bonsai" gibi görünüyor), 5'i butterfly yönünde (renkli ve desenli yüzeyler).
2. **Sınıfların resimlerinde yerleşik kalıplar var.** Uçaklar yatay ve yandan, motosikletler düz fonlu. Bu kalıbın dışındaki resimler (dikey uçak, eski uçak, bahçedeki motosiklet) yanlış sınıflandırılıyor.
3. **En-boy oranı bozuluyor.** Geniş resimler 128 x 128'e sıkıştırılınca uçak ve motosiklet gövdeleri inceliyor.
4. **Veri az.** Sınıf başına 64-70 eğitim resmi, 1988 boyutlu bir vektör için az.

Hataları azaltabilecek adımlar:
- Nesneyi kırpmak: Caltech'in `Annotations` dosyalarındaki nesne kutuları kullanılabilir.
- Renk parçasının ağırlığını düşürmek.
- Veri çoğaltmak: yatay çevirme gibi.

## Çıktılar

| Dosya | İçerik |
|---|---|
| `sonuclar/bolunme.csv` | 491 resmin sınıfı ve kümesi (eğitim / test) |
| `sonuclar/g1_rapor.txt`, `g1_ornekler.png`, `g1_oznitelikler.png` | Görev 1 |
| `sonuclar/g2_rapor.txt`, `g2_karisiklik_*.png`, `g2_tahminler.yml` | Görev 2 |
| `sonuclar/g3_rapor.txt` | Görev 3: parametreler, kayıt kontrolü, çapraz doğrulama |
| `sonuclar/g4_rapor.txt`, `g4_karisiklik_*.png`, `g4_oznitelik_tablosu.csv` | Görev 4 |
| `sonuclar/g5_rapor.txt`, `g5_hatalar.png`, `g5_hatalar.csv` | Görev 5 |
| `modeller/svm_dogrusal.yml.gz`, `svm_rbf.yml.gz`, `rtrees.yml.gz` | Görev 3'ün kaydettiği modeller |
| `modeller/rtrees_{renk,lbp,hog,hepsi}.yml.gz` | Görev 4'ün öznitelik karşılaştırması modelleri |
