# Hafta 11 - Öznitelik Çıkarma (Histogram Modu, LBP, HOG, SIFT, ORB)

Hoca belirli bir resim vermediği için scikit-image'ın test görüntüleri kullanıldı. Hepsi serbest lisanslıdır (CC0).

| Dosya | Kaynak | Kullanım |
|---|---|---|
| `veri/kahve.png` | `skimage.data.coffee()`, 600 x 400 | Bütün görevlerin ana görüntüsü |
| `veri/tugla.png` | `skimage.data.brick()`, 512 x 512 | LBP doku örneği |
| `veri/kedi.png` | `skimage.data.chelsea()`, 451 x 300 | Görev 6'da "farklı görüntü" tabanı |

## Çalıştırma

```bash
pip install opencv-contrib-python numpy matplotlib scikit-image
cd Hafta11
python gorev_1/main.py      # her betik veri/ okur, sonuclar/ klasörüne yazar
...
python gorev_6/main.py
```

BRIEF `cv2.xfeatures2d` içindedir ve sadece Görev 6'da kullanılır. Bu yüzden `opencv-python` yerine `opencv-contrib-python` kurulmalıdır.

Ortak kod `ortak/oz_ortak.py` içindedir:
- **Bilinen dönüşümler:** döndürme, ölçek, parlaklık, bulanıklık, gürültü.
- **Eşleşme doğrulaması:** eşleşen noktanın orijinal konumu bilinen afin matrisle taşınır. Karşı noktaya 4 pikselden yakınsa eşleşme doğru sayılır.

Süreler 2 çekirdekli bir makinede ölçüldü.

---

## Görev 1 - n x n komşulukta 8 selelik histogramın en yüksek selesi

`gorev_1/main.py`

Her piksel için şu adımlar uygulandı:
1. n x n komşuluktaki parlaklıklar 8 seleye ayrılır: `sele = I // 32` (0–31 → 0, …, 224–255 → 7).
2. Her selede kaç piksel olduğu sayılır.
3. Çıktı piksel, en çok piksel içeren selenin id'sidir (0..7).
4. Çıktı **32 ile çarpılarak** kaydedildi: `sonuclar/g1_kahve_n{3,7,15,31}_x32.png`.

İki gerçekleme yazıldı:
- **`sele_modu_dongu`:** tanımın birebir hali. Her piksel için `np.bincount` ile histogram çıkarır. Yavaştır: tüm görüntü yaklaşık 0,6 s sürer.
- **`sele_modu`:** her sele için 0/1 maske çıkarır. Bunu `cv2.boxFilter(normalize=False)` ile toplar, böylece her pikselde o selenin komşuluktaki sayısı elde edilir. 8 sayım haritasına `argmax` uygulanır. Döngü yoktur ve süre n'den bağımsızdır (~10 ms).
- Küçük bir kesitte iki sürüm n = 3 ve n = 7 için **birebir aynı** sonucu verdi.

| n | Süre | Girişin kendi selesinden farklı piksel |
|---|---|---|
| 3 | ~15 ms | 10.6 % |
| 7 | ~10 ms | 17.2 % |
| 15 | ~10 ms | 21.8 % |
| 31 | ~9 ms | 26.8 % |

![Görev 1](sonuclar/g1_panel.png)
![Ortalama filtre ile karşılaştırma](sonuclar/g1_ortalama_ile_karsilastirma.png)

### İnceleme

- **Çıktı 8 gri seviyeli bir "poster" görüntüsüdür:** 0, 32, …, 224. Ham sele id'leri 0..7 aralığındadır ve ekranda neredeyse siyah görünür. 32 ile çarpınca seviyeler 0..224 aralığına yayılır ve görünür hale gelir. En parlak seviye 224'tür, hiçbir zaman 255 olmaz.
- **İşlem, nicemlenmiş görüntüye uygulanan bir mod (çoğunluk) filtresidir.**
  - Sadece nicemleme (n = 1) ahşap ve fincan yüzeyinde sele sınırına yakın pikselleri kumlu bir gürültüye çevirir.
  - Mod filtresi her pikseli komşuluğun çoğunluğuna çeker. Bu yüzden küçük lekeler, ahşap damarları ve gürültü kaybolur, büyük bölgeler düz renkli alanlara dönüşür.
  - n büyüdükçe bölgeler büyür, ince ayrıntılar silinir. n = 31'de kaşık ve kulp neredeyse tamamen kayboluyor.
- **Kenarlar korunur.** Ortalama filtre 15x15'te kenarları bulanıklaştırır. Mod filtresi ise yeni bir gri ara değer üretmez, sadece komşulukta zaten var olan bir seleyi seçer. Fincanın ağzı ve tabağın kenarı keskin kalır. Kenar, komşuluğun çoğunluğunun değiştiği yere kaymıştır.
- **Köşeler yuvarlanır.** Sivri bir köşe, komşuluğun azınlığında kaldığı için çevredeki çoğunluğa yenilir. Bu yüzden n = 31'de fincan ağzı daha yuvarlak ve kalın görünüyor.
- Sele dağılımı n'den neredeyse bağımsız. Mod filtresi az sayıdaki seleleri (6, 7) biraz azaltıyor, baskın seleleri biraz büyütüyor.
- **Kullanım alanı:** segmentasyon öncesi bölge düzleştirme ve gürültü temizleme. Görüntüyü "baskın parlaklık" haritasına çevirir.

---

## Görev 2 - LBP (Local Binary Patterns)

`gorev_2/main.py`

Kendi gerçeklememiz `lbp_3x3` şu şekilde çalışır:
- Her pikselin 8 komşusu merkezle karşılaştırılır. `komşu >= merkez` ise o bit 1 olur.
- Bitler sol üst komşudan başlayıp saat yönünde dizilir.
- Sonuç 0..255 arası bir koddur.

Örnek, bir kenar pikseli (y=244, x=6):

```
210 173 136       1 1 1        bit sırası:  0 1 2
146 101  71   ->  1 . 0                     7 . 3
 61  60  79       0 0 0                     6 5 4
bitler (0..7) = [1,1,1,0,0,0,0,1]  ->  1+2+4+128 = 135
```

Öznitelik vektörü, LBP kodlarının histogramıdır. Temel LBP'de 256 boyutludur.

Uniform LBP (`skimage`, `method="uniform"`) 0↔1 geçişi en fazla 2 olan desenleri ayrı tutar. Bunlar düz bölge, kenar, köşe ve nokta desenleridir. Diğer bütün desenler tek bir koda toplanır. P = 8 için 10 boyutlu ve döndürmeye karşı değişmez bir vektör elde edilir.

![Görev 2](sonuclar/g2_lbp_panel.png)

| Test | Sonuç |
|---|---|
| Uniform desenlerin oranı | kahve %84.2, tuğla %87.9 (Ojala'nın raporladığı ~%90 ile uyumlu) |
| Tuğla vs 90° döndürülmüş tuğla, **temel LBP** histogramı (ki-kare) | 0.146, değişiyor |
| Tuğla vs 90° döndürülmüş tuğla, **uniform LBP** (ki-kare) | **0.000**, değişmez |
| Tuğla vs kahve, uniform LBP (ki-kare) | 0.028 (farklı doku) |
| Tuğla vs `I + 40` | LBP kodları **birebir aynı** |
| Tuğla vs `0.6·I + 50` | kodların %77.9'u aynı (*) |

(*) Kontrast azalınca tamsayıya yuvarlama yüzünden bazı farklı gri seviyeler aynı değere düşer. Bu eşitlikler `>=` karşılaştırmasının sonucunu değiştirir.

### Görselleştirme

- **Kendi LBP görüntümüz** kabartma gibi görünür. 255 (her komşu ≥ merkez, yani yerel minimum ya da düz bölge) en sık koddur ve parlak görünür.
- **Uniform LBP renk haritası:**
  - Kod 4 (yeşil): kenar desenidir. Fincan ağzında, tabak kenarında ve tuğla derzlerinde yoğunlaşır.
  - Kod 8: düz bölge ya da yerel minimum.
  - Kod 0: yerel maksimum (parlak nokta).
  - Tuğla yüzeyinin içi dokulu ve kırmızı (uniform olmayan / gürültülü desenler) görünür.
- **P = 24, R = 3:** daha geniş bir halkaya baktığı için daha kaba yapıları yakalar.

---

## Görev 3 - HOG (Histogram of Oriented Gradients)

`gorev_3/main.py`

Adımlar (Dalal & Triggs, 2005):
1. **Gradyan:** `[-1, 0, 1]` çekirdeğiyle gx ve gy hesaplanır, sonra büyüklük ve yön.
2. **Hücre histogramı:** görüntü 8x8 hücrelere bölünür. Her hücrede yön 0–180° aralığında 9 seleye ayrılır. Her piksel kendi selesine büyüklüğü kadar oy verir. Oy iki komşu seleye doğrusal olarak paylaştırılır.
3. **Blok normalizasyonu:** 2x2 hücrelik bloklar kayarak L2-Hys ile normalize edilir.
4. Bütün bloklar uç uca eklenir.

1 ve 2. adımlar NumPy ile kendimiz yazdık. Tam HOG için `skimage.feature.hog`, 64x128 pencere için `cv2.HOGDescriptor` kullanıldı.

| | Değer |
|---|---|
| 600 x 400 görüntü, hücre 8x8, 9 sele, blok 2x2 | 75 x 50 hücre, 74 x 49 blok |
| skimage HOG vektörü | **130 536** boyut (= 49 · 74 · 4 · 9) |
| cv2.HOGDescriptor, 64 x 128 pencere | **3 780** boyut (= 7 · 15 · 4 · 9) |
| Benzerlik: orijinal vs `0.5·I + 20` | 0.970 |
| Benzerlik: orijinal vs 4 piksel kaydırma | 0.917 |
| Benzerlik: orijinal vs 30° döndürme | 0.589 |

Benzerlik ölçüsü kosinüs benzerliğidir.

![Görev 3](sonuclar/g3_hog_panel.png)
![HOG yakın plan](sonuclar/g3_hog_hucre_yakin.png)

### Görselleştirme

- Her hücrede 9 çizgi çizilir. Çizgi gradyana **dik** olduğu için kenar yönünü gösterir. Uzunluğu o yöndeki oy miktarıdır.
- Fincan ağzı ve tabak kenarı boyunca çizgiler kenarı takip eder.
- Düz bölgelerde (kahvenin yüzeyi, fincanın içi) neredeyse hiç çizgi yoktur.
- Ahşap masada damar yönünde paralel çizgiler görülür.
- Kaşıkta yansımalar yüzünden her yönde kısa çizgiler (yıldız şekli) vardır.
- Blok normalizasyonu sayesinde karanlık görüntüde vektör neredeyse aynı kalır (0.970). HOG döndürmeye karşı ise değişmez değildir (0.589).

---

## Görev 4 - SIFT

`gorev_4/main.py`

`cv2.SIFT_create()` şu adımları uygular:
1. **Anahtar nokta tespiti:** DoG ölçek uzayında ekstremumlar aranır.
2. **Eleme:** düşük kontrastlı ve kenar üstündeki noktalar atılır.
3. **Yön atama:** noktanın çevresindeki yön histogramının tepesi alınır.
4. **Tanımlayıcı:** 4x4 bölge × 8 yön = **128 boyutlu float** vektör.

| | Değer |
|---|---|
| Anahtar nokta | 632 (çap 1.8 – 55.7 px, medyan 2.6) |
| Tanımlayıcı | 632 x 128 float32 (nokta başına 512 bayt) |
| Süre | ~35–60 ms |

![Görev 4](sonuclar/g4_sift_panel.png)

Panelin içeriği:
- **`DRAW_RICH_KEYPOINTS`:** dairenin büyüklüğü noktanın ölçeğidir, içindeki çizgi baskın yönüdür.
- Noktalar en çok ahşap dokuda, kaşıkta ve fincan kenarlarında toplanır.
- Alt satırda bir noktanın çevresi, 4x4 hücre × 8 yön okları ve 128 boyutlu vektör gösterilir.

**45° döndürme + 1.4 ölçek** sonrası eşleşmelerin en iyi 80 tanesi (`sonuclar/g4_sift_eslesme.png`):

![SIFT eşleşme](sonuclar/g4_sift_eslesme.png)

| Bozulma | Nokta | Eşleşme (oran testi) | Doğru | Doğru % |
|---|---|---|---|---|
| döndürme 30° | 628 | 320 | 310 | 96.9 |
| ölçek 0.6 | 279 | 154 | 139 | 90.3 |
| döndürme 45° + ölçek 1.4 | 459 | 129 | 117 | 90.7 |
| parlaklık/kontrast 0.5·I + 20 | 207 | 205 | 197 | 96.1 |
| Gauss bulanıklık σ=2 | 136 | 79 | 57 | 72.2 |
| Gauss gürültü σ=15 | 957 | 190 | 184 | 96.8 |

---

## Görev 5 - ORB

`gorev_5/main.py`

`cv2.ORB_create(nfeatures=1000)` şu adımları uygular:
1. **Tespit:** 8 seviyeli piramitte (1.2 kat) FAST köşeleri bulunur.
2. **Seçim:** Harris yanıtına göre en iyi noktalar alınır.
3. **Yön:** yoğunluk ağırlık merkezinin (intensity centroid) açısı.
4. **Tanımlayıcı:** döndürülmüş BRIEF (rBRIEF), **256 bit = 32 bayt**.
5. **Eşleştirme:** Hamming uzaklığı.

| | Değer |
|---|---|
| Anahtar nokta | 976 (piramit seviyelerine göre: 217, 181, 151, 126, 105, 87, 66, 43) |
| Tanımlayıcı | 976 x 32 uint8 (nokta başına 32 bayt, SIFT'in 1/16'sı) |
| Süre | ~5 ms (SIFT'ten ~10 kat hızlı) |
| Hamming uzaklığı medyanı | doğru eşleşmeler **19** / 256, rastgele çiftler **124** / 256 |

![Görev 5](sonuclar/g5_orb_panel.png)
![ORB eşleşme](sonuclar/g5_orb_eslesme.png)

| Bozulma | Nokta | Eşleşme | Doğru | Doğru % |
|---|---|---|---|---|
| döndürme 30° | 970 | 578 | 562 | 97.2 |
| ölçek 0.6 | 995 | 339 | 330 | 97.3 |
| döndürme 45° + ölçek 1.4 | 971 | 367 | 354 | 96.5 |
| parlaklık/kontrast 0.5·I + 20 | 749 | 678 | 665 | 98.1 |
| Gauss bulanıklık σ=2 | 376 | 347 | 318 | 91.6 |
| Gauss gürültü σ=15 | 989 | 673 | 662 | 98.4 |

Bu görüntüde ve bu bozulmalarda ORB, SIFT'ten daha çok doğru eşleşme buldu. Bunun nedenleri:
- **Nokta sayısı.** ORB 1000 noktaya kadar en güçlü köşeleri tutar. SIFT'in varsayılan kontrast eşiği ise 632 nokta bıraktı.
- **SIFT'in noktalarının çoğu çok küçük ölçekli.** Medyan çapı 2.6 piksel. Bunlar bulanıklıkta ve kontrast azalınca kayboluyor.
  - Kontrast yarıya inince SIFT'in nokta sayısı 632'den 207'ye düşüyor. Bunun nedeni kontrast eşiğinin mutlak olması.
- **Testler basit.** Bütün bozulmalar düzlemsel ve afin. SIFT'in asıl üstünlüğü daha zor durumlarda öne çıkar: büyük ölçek farkları, perspektif, 3B nesneler ve farklı kameralar. Literatürde bu durumlar raporlanıyor.

---

## Görev 6 - FAST, BRIEF, ORB, HOG, SIFT, LBP ve renk histogramı: avantaj / dezavantaj

`gorev_6/main.py` aşağıdaki iddiaları aynı görüntü üzerinde ölçer.

### Ölçüm 1 - Yerel (anahtar nokta) yöntemler

Hücrelerdeki sayı, oran testinden sonra **doğru eşleşme** sayısıdır. FAST'ın tanımlayıcısı olmadığı için onun satırında tekrar bulunabilirlik verilmiştir: orijinal noktaların yüzde kaçı bozulmuş görüntüde 4 piksel içinde yeniden bulunuyor.

| Yöntem | Süre | Nokta | Tanımlayıcı | döndürme 30° | ölçek 0.6 | 45° + 1.4 | parlaklık | bulanıklık | gürültü |
|---|---|---|---|---|---|---|---|---|---|
| FAST | **0.9 ms** | 2368 | yok | %78 | %87 | %64 | %45 | %4 | %99 |
| FAST + BRIEF | 3.4 ms | 769 | 32 bayt | **2** | 17 | **0** | 535 | 76 | 485 |
| ORB | 4.7 ms | 976 | 32 bayt | 562 | 330 | 354 | 665 | 318 | 662 |
| SIFT | 35 ms | 632 | 512 bayt | 310 | 139 | 117 | 197 | 57 | 184 |

### Ölçüm 2 - Global yöntemler

Değerler, orijinal ile bozulmuş görüntünün vektörleri arasındaki kosinüs benzerliğidir. Son sütun **tamamen farklı bir görüntüyle** (kedi) benzerliği verir. Bir yöntem bir bozulmaya dayanıklıysa değeri bu tabandan belirgin yüksek olmalıdır.

Global tanımlayıcılar bütün görüntüye baktığı için `warpAffine`'in eklediği siyah kenarlar sonucu bozar. Bu yüzden burada siyah dolgu eklemeyen dönüşümler kullanıldı:
- 90° döndürme
- yansıtmalı kenarla 30° döndürme
- yeniden boyutlandırma
- kırpma

| Yöntem | Boyut | 90° | 30° | ölçek 0.5 | kırpma | parlaklık | bulanıklık | gürültü | R↔B takas | **kedi** |
|---|---|---|---|---|---|---|---|---|---|---|
| HOG | 8100 | 0.550 | 0.695 | 0.975 | 0.677 | 0.995 | 0.926 | 0.941 | 0.993 | **0.633** |
| LBP (uniform hist.) | 10 | 1.000 | 0.975 | 0.996 | 0.999 | 0.979 | 0.786 | 0.887 | 0.998 | **0.826** |
| Renk hist. HSV (H-S) | 960 | 1.000 | 0.985 | 0.991 | 0.920 | 0.347 | 0.973 | 0.642 | 0.000 | **0.334** |
| Renk hist. BGR 8x8x8 | 512 | 1.000 | 0.985 | 0.999 | 0.902 | 0.233 | 0.988 | 0.931 | 0.064 | **0.123** |

![Görev 6](sonuclar/g6_grafik.png)

### Yöntemlerin avantaj ve dezavantajları

**FAST** (Rosten & Drummond, 2006). Köşe dedektörüdür. Merkezin çevresindeki 16 pikselden en az 9 ardışık olanı merkezden belirgin parlak ya da koyuysa nokta köşedir.

| Avantajlar | Dezavantajlar |
|---|---|
| Çok hızlıdır. Ölçümde 0.9 ms sürdü, SIFT'ten yaklaşık 40 kat hızlı. Gerçek zamanlı SLAM ve takip için uygundur. | Sadece nokta bulur, tanımlayıcı üretmez. Eşleştirme için BRIEF ya da ORB gibi ayrı bir tanımlayıcı gerekir. |
| Basittir, birkaç karşılaştırmayla karar verir. | Ölçek bilgisi yoktur. Tek ölçekte çalışır, piramit gerekir. Yön bilgisi de yoktur. |
| Döndürmede ve gürültüde tekrar bulunabilirliği yüksektir (%78, %99). | Bulanıklıkta köşeler kaybolur: tekrar oranı %4. |
| | Sabit eşik kullandığı için kontrast azalınca noktaların yarısından fazlası kaybolur (%45). |
| | Kenarlarda ve gürültülü dokuda çok sayıda zayıf nokta üretir. Non-max suppression ve Harris sıralaması gerekir. |

**BRIEF** (Calonder ve ark., 2010). Yumuşatılmış yamada önceden seçilmiş rastgele 256 piksel çifti karşılaştırılır. Sonuç bir bit dizisidir.

| Avantajlar | Dezavantajlar |
|---|---|
| Tanımlayıcı çok küçüktür (32 bayt) ve çok hızlı hesaplanır. | **Döndürmeye karşı değişmez değildir.** 30° döndürmede 769 noktadan sadece 2 doğru eşleşme kaldı. |
| Hamming uzaklığıyla (XOR + popcount) eşleştirme L2'den çok daha hızlıdır. | Ölçeğe karşı değişmez değildir (ölçek 0.6'da 17 eşleşme). |
| Karşılaştırmalara dayandığı için parlaklık ve kontrast değişimine dayanıklıdır (535 doğru eşleşme). | Kendi dedektörü yoktur. Bit testleri yama yönüne bağlıdır. Bunu ORB'deki rBRIEF çözer. |
| | Bulanıklıkta piksel çiftlerinin farkı küçülür ve bitler kararsızlaşır. |

**ORB** (Rublee ve ark., 2011). Piramitte FAST, Harris sıralaması, ağırlık merkezi ile yön ve döndürülmüş BRIEF'in birleşimidir.

| Avantajlar | Dezavantajlar |
|---|---|
| Hızlıdır (~5 ms) ve tanımlayıcısı küçüktür (32 bayt). Mobil cihazlar, gömülü sistemler ve ORB-SLAM gibi gerçek zamanlı sistemler için uygundur. | Ölçek değişmezliği piramit seviyeleriyle (1.2 kat adım) sınırlıdır. Çok büyük ölçek farklarında SIFT daha iyidir. |
| BRIEF'in eksiklerini giderir: döndürmeye (yön) ve ölçeğe (piramit) dayanıklıdır. Bu testlerde en çok doğru eşleşmeyi buldu. | İkili tanımlayıcı float tanımlayıcıdan daha az ayırt edicidir. Çok büyük veri tabanlarında yanlış eşleşme olasılığı artar. |
| Patentsizdir. OpenCV ana modülünde yer alır. | Noktalar dokulu bölgelerde kümelenir ve görüntüye eşit dağılmaz (kaşık ve ahşap). |
| | Bulanıklıktan FAST kadar olmasa da etkilenir: noktaların 976'dan 376'ya düşmesi. |

**SIFT** (Lowe, 2004). DoG ölçek uzayı ekstremumları, yön atama ve 128 boyutlu gradyan yön histogramından oluşur.

| Avantajlar | Dezavantajlar |
|---|---|
| Ölçeğe ve döndürmeye karşı değişmezdir. Işık değişimine ve küçük bakış açısı değişimine dayanıklıdır. | Yavaştır: ~35–60 ms. ORB'den yaklaşık 10 kat yavaş. Gerçek zamanlı uygulamalar için ağırdır. |
| 128 boyutlu float tanımlayıcı çok ayırt edicidir. Eşleşmelerin %90'dan fazlası doğruydu. | Tanımlayıcı büyüktür (512 bayt). L2 eşleştirmesi Hamming'den yavaştır ve çok bellek ister. |
| Panorama birleştirme, nesne tanıma ve 3B yeniden yapılandırmada (SfM) uzun süre standart olmuştur. | Kontrast eşiği mutlaktır. Düşük kontrastta noktaların büyük kısmı kaybolur (632'den 207'ye). |
| | Çok küçük ölçekli noktalar bulanıklıkta kaybolur. |
| | 2020'ye kadar patentliydi. Patent bitince OpenCV ana modülüne taşındı. |

**HOG** (Dalal & Triggs, 2005). Hücre bazında gradyan yön histogramları ve blok normalizasyonundan oluşur.

| Avantajlar | Dezavantajlar |
|---|---|
| Şekil ve siluet bilgisini çok iyi özetler. Yaya tespitinde (HOG + doğrusal SVM) klasik yöntemdir. | **Döndürmeye karşı değişmez değildir.** 90° döndürmede benzerlik 0.550'ye düştü, bu kedi görüntüsünün tabanından (0.633) bile düşük. |
| Blok normalizasyonu sayesinde ışık ve kontrast değişimine çok dayanıklıdır (0.995). | Konuma bağlıdır. Kırpma ve kaydırma vektörü değiştirir (kırpmada 0.677). Bu yüzden kayan pencere ile birlikte kullanılır. |
| Küçük kaymalara ve deformasyona hücre içi histogram sayesinde tolerans gösterir (4 px kaymada 0.917). | Ölçek için sabit bir pencere boyutu gerekir. Farklı boyutlar için görüntü piramidi gerekir. |
| Hesaplaması basit ve paralelleştirilebilirdir. | Vektör çok büyüktür: 600 x 400 görüntüde 130 536 boyut. |
| | Renk ve doku bilgisini kullanmaz. Farklı görüntülere bile 0.63 benzerlik verir, yani global benzerlik ölçüsü olarak ayırt ediciliği düşüktür. |

**LBP** (Ojala ve ark., 2002). Komşuları merkezle karşılaştıran ikili desen kodlarının histogramıdır.

| Avantajlar | Dezavantajlar |
|---|---|
| Hesaplaması çok basittir: sadece karşılaştırma yapar, tamsayı aritmetiği yeterlidir. | Gürültüye duyarlıdır. Düz bölgelerde küçük gürültü bitleri değiştirir: gürültüde 0.887, tabanın 0.826 olduğu düşünülürse fark küçük. |
| Monoton parlaklık değişimine karşı değişmezdir (`I + 40` ile kodlar birebir aynı). | Bulanıklıkta benzerlik kedi tabanının altına iner (0.786). |
| Uniform + döndürmeye karşı değişmez sürümü 90° döndürmede tamamen aynı histogramı verir (ki-kare 0.000). | Histogram uzamsal bilgiyi kaybeder. Bu yüzden yüz tanımada görüntü bloklara bölünüp blok histogramları birleştirilir. |
| Vektör çok kısadır (10 boyut). | Kontrast bilgisi kaybolur: zayıf ve güçlü kenar aynı kodu alır. |
| Doku sınıflandırma ve yüz tanımada (LBPH) çok başarılıdır. | Çok kısa vektör, farklı görüntüleri ayırt etmeyi zorlaştırır (kedi tabanı 0.826, en yüksek taban). |

**Renk histogramı** (Swain & Ballard, 1991). Piksellerin renk uzayındaki dağılımıdır.

| Avantajlar | Dezavantajlar |
|---|---|
| En hızlı yöntemdir (<1 ms) ve çok basittir. | Uzamsal bilgi yoktur. Aynı renklerin farklı dizilişi aynı histogramı verir. |
| Döndürmeye, aynalamaya, ölçeğe ve kısmen kırpmaya karşı **tamamen değişmezdir** (90° döndürmede 1.000, ölçekte 0.99). | **Işığa çok duyarlıdır.** Parlaklık değişiminde 0.23–0.35, yani farklı görüntü seviyesine düşer. |
| Bulanıklığa dayanıklıdır (0.97–0.99). | **Renk değişiminde tamamen başarısızdır:** R↔B takasında 0.00–0.06. |
| Farklı görüntüleri iyi ayırır (kedi tabanı 0.12–0.33, en düşük taban). | HSV'nin H-S kanalları parlaklığı (V) dışarıda bırakır. Ancak kontrast düşünce doygunluk (S) da değiştiği için tam dayanıklılık sağlamaz. |
| İçerik tabanlı görüntü arama ve takip için (CamShift, mean-shift) kullanılır. | Gürültü renk dağılımını genişletir. |

### Özet

| Yöntem | Tür | Hız | Boyut | Döndürme | Ölçek | Işık | Bulanıklık | Tipik kullanım |
|---|---|---|---|---|---|---|---|---|
| FAST | dedektör | çok hızlı | - | iyi | yok | orta | kötü | SLAM, takip |
| BRIEF | tanımlayıcı | çok hızlı | 32 B | **yok** | yok | iyi | orta | sabit kamera, hızlı eşleştirme |
| ORB | dedektör + tanımlayıcı | hızlı | 32 B | iyi | orta | iyi | orta | gerçek zamanlı eşleştirme, mobil |
| SIFT | dedektör + tanımlayıcı | yavaş | 512 B | iyi | **en iyi** | iyi | orta | panorama, nesne tanıma, SfM |
| HOG | yoğun / global | orta | büyük | **yok** | pencere | **en iyi** | iyi | nesne tespiti (yaya) |
| LBP | doku / global | hızlı | 10–256 | iyi (uniform) | iyi | iyi | kötü | doku, yüz tanıma |
| Renk hist. | global | **en hızlı** | 100–1000 | **tam** | **tam** | **kötü** | iyi | görüntü arama, renk takibi |

Genel olarak doğru tanımlayıcı, değişmesi beklenen şeye göre seçilir:
- Kamera dönüyor ya da ölçek değişiyorsa: SIFT veya ORB.
- Hız kritikse: ORB veya FAST + BRIEF.
- Işık değişiyorsa: HOG, LBP veya gradyan tabanlı tanımlayıcılar. Renk histogramı uygun değil.
- Nesne şekli önemliyse: HOG.
- Doku önemliyse: LBP.
- Renk ayırt ediciyse ve ışık sabitse: renk histogramı.

### Kaynaklar

- E. Rosten, T. Drummond, "Machine learning for high-speed corner detection", ECCV 2006.
- M. Calonder, V. Lepetit, C. Strecha, P. Fua, "BRIEF: Binary Robust Independent Elementary Features", ECCV 2010.
- E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011.
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004.
- N. Dalal, B. Triggs, "Histograms of Oriented Gradients for Human Detection", CVPR 2005.
- T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns", IEEE TPAMI 24(7), 2002.
- M. J. Swain, D. H. Ballard, "Color Indexing", IJCV 7(1), 1991.
