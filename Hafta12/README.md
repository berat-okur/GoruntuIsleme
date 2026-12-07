# Hafta 12 - Template Matching

Veri: ders için hazırlanmış sentetik veri seti (`template_matching_veri_seti.zip`, `veri/` klasörü).
Doğru cevaplar bilindiği için bütün sonuçlar `*_dogru_cevap.json` dosyalarıyla sayısal olarak karşılaştırıldı.

| Dosya | İçerik |
|---|---|
| `veri/fikstur_A.png` | Temiz ışık, 4 x 6 = 24 cep. 3 boş cep, 1 ters (90°) takılmış parça |
| `veri/fikstur_B.png` | Eğimli ışık, vinyet, gürültü, bulanıklık. 4 boş cep, 6° ve 35° eğik parçalar, 1 kusurlu parça (merkez deliği yok) |
| `veri/sablon_parca.png` | Fikstür şablonu (68 x 68) |
| `veri/konveyor_kolay.mp4`, `veri/konveyor_zor.mp4` | 960 x 540, 600 kare. Zor videoda kare pul, altıgen somun, ±10° dönme, ışık titremesi |
| `veri/sablon_konveyor.png` | Video şablonu (66 x 66), banttan kırpılmış |

## Çalıştırma

```bash
pip install opencv-python numpy matplotlib
cd Hafta12
python gorev_1/main.py      # her betik veri/ okur, sonuclar/ klasörüne yazar
python gorev_2/main.py
python gorev_3/main.py
python gorev_4/main.py      # ffmpeg kuruluysa çıktı videoları H.264'e çevrilir
python gorev_5/main.py      # eşik taraması: yaklaşık 2 dakika
```

Ortak kod `ortak/tm_ortak.py` içindedir:
- eşik ve `cv2.dnn.NMSBoxes` ile çoklu tespit,
- cep sınıflandırma ve açı ölçümü,
- videoda iz takibi ile x = 480 çizgi sayacı,
- doğru cevapla eşleştirme.

Bütün betiklerin metin çıktıları `sonuclar/g*_rapor.txt` dosyalarına da yazılır.
Süreler 2 çekirdekli bir makinede ölçüldü. Çalıştırmadan çalıştırmaya değişebilirler.

---

## Görev 1 - Fikstürde tek parça bulma (6 yöntem)

`gorev_1/main.py`

`sablon_parca.png`, `fikstur_A.png` üzerinde altı yöntemle arandı. En iyi konum `cv2.minMaxLoc` ile bulundu.
`TM_SQDIFF` ve `TM_SQDIFF_NORMED` iki görüntünün farkını ölçer. Bu yüzden bu ikisinde en iyi eşleşme **en küçük** değerdir.
Diğer dört yöntem benzerlik ölçer. Onlarda en iyi eşleşme **en büyük** değerdir.

Tek en iyi konuma bakmak yöntemler arasındaki farkı göstermediği için ikinci bir ölçü eklendi. **Pay**, doğru cepteki en iyi skor ile doğru cepler dışındaki en iyi skor arasındaki farktır. Haritanın değer aralığının yüzdesi olarak verilir. Pay küçükse ya da negatifse yöntem kolay yanılır.
Aynı deney eğimli ışıklı `fikstur_B` üzerinde de tekrarlandı.

| Yöntem | fikstur_A konum | A sonuç | A pay | fikstur_B konum | B sonuç | B pay |
|---|---|---|---|---|---|---|
| TM_SQDIFF | (66, 286) | doğru | +41.7 % | (506, 286) | doğru | +9.0 % |
| TM_SQDIFF_NORMED | (66, 286) | doğru | +32.8 % | (506, 286) | doğru | +5.6 % |
| **TM_CCORR** | (396, 176) | doğru | **+5.8 %** | (546, 247) | **YANLIŞ** (cep dışı) | **−0.3 %** |
| TM_CCORR_NORMED | (66, 286) | doğru | +43.0 % | (506, 286) | doğru | +6.3 % |
| TM_CCOEFF | (176, 176) | doğru | +39.5 % | (506, 176) | doğru | +16.3 % |
| TM_CCOEFF_NORMED | (66, 396) | doğru | +38.7 % | (506, 286) | doğru | +6.4 % |

![Görev 1 - fikstur_A](sonuclar/g1_alti_yontem.png)
![Görev 1 - fikstur_B](sonuclar/g1_alti_yontem_B.png)

### Yorum

- **fikstur_A'da altı yöntem de doğru bir parçayı buluyor.**
  - Işık düzgün ve gürültü yok. Şablon da bu sahneden kırpıldığı için doğru parçalarda SQDIFF neredeyse 0, NORMED yöntemler neredeyse 1 veriyor.
  - Birden fazla özdeş parça olduğu için yöntemler farklı (ama hepsi doğru) cepleri seçebiliyor.
- **`TM_CCORR` (normalize edilmemiş çapraz korelasyon) yanılan yöntemdir.**
  - Skor `Σ I·T` olduğundan parlak bölgeler, şablona benzemese de yüksek skor alır.
  - A'da doğru cebi şans eseri buluyor: payı yalnızca %5.8. Skor haritasında cepler değil, genel bir parlaklık lekesi görülüyor.
  - B'de sağ taraf daha aydınlık. Bu yüzden en yüksek skor iki cep arasındaki parlak plakaya düşüyor (546, 247).
- **`TM_SQDIFF` doğru bulsa da eğimli ışıkta zayıflar.**
  - Ham piksel farkı ölçtüğü için karanlık soldaki parçalar, sağdaki parçalardan çok daha kötü skor alıyor.
  - B'de payı %41.7'den %9'a düşüyor. Ayrıntılı ölçüm Görev 3'te.
- **Normalize yöntemler ışıktan daha az etkilenir.** `TM_CCOEFF` ve `TM_CCOEFF_NORMED` ortalamayı da çıkardığı için en dayanıklı olanlardır.
  - B'de `TM_CCOEFF_NORMED` payının %6.4 görünmesinin nedeni ışık değil. En iyi "yanlış" konum 6° eğik parçadır (0.879). Bu parça şablona çok benzer (bkz. Görev 2).

---

## Görev 2 - Fikstür doluluk kontrolü

`gorev_2/main.py`

Her cep şu adımlarla etiketlendi:

1. `TM_CCOEFF_NORMED` skor haritasına eşik uygulandı.
2. Eşiği geçen noktalar kutuya çevrildi ve `cv2.dnn.NMSBoxes` (IoU 0.3) ile tekilleştirildi.
3. Merkezi bir cebe 15 pikselden yakın olan tespit o cebe atandı.
4. Cep etiketi şu kurallarla verildi:
   - **Tespit var:** parça doğru yöndedir. İki ek kontrol yapılır:
     - Merkez deliği yoksa etiket **kusurlu** olur. Kontrol: cebin ortası, çevresindeki gövdeden en az 30 gri seviye koyu mu?
     - Açı ölçülür. |açı| ≥ 3° ise etiket **ters/eğik** olur. Ölçüm için cep çevresi −45°…+45° arasında 1° adımla döndürülür, şablonla eşleştirilir ve en iyi açı alınır.
   - **Tespit yok:** cebin ortası, hemen dışındaki plakadan parlak değilse **boş**. Parça varsa ama deliği yoksa **kusurlu**. Aksi halde **ters/eğik**.

Boş cep testi mutlak parlaklık yerine cep ile **hemen yanındaki plakanın farkını** kullanır. Böylece B'deki eğimli ışıktan etkilenmez.

Cep merkezleri fikstürün geometrisinden hesaplandı: ilk cep (100, 100), adım 110 piksel. JSON'daki `durum` alanı sadece karşılaştırmada kullanıldı.

| Görüntü | Eşik | NMS sonrası tespit | Saf TM (açı kontrolü yok) | TM + açı kontrolü |
|---|---|---|---|---|
| fikstur_A | 0.8 | 20 | 24/24 | **24/24** |
| fikstur_B | 0.6 | 19 | 23/24, (0,3) doğru sanıldı | **24/24** |
| fikstur_B | 0.8 | 18 | 23/24, (0,3) doğru sanıldı | **24/24** |

Bulunan durumlar JSON ile birebir aynı:
- **A:** 20 doğru, 3 boş: (0,4) (2,1) (3,5). 1 ters: (1,2), açı 90°. Açı tarayıcısı ±45° ile sınırlı olduğu için bu parça tespit edilmiyor. Ters etiketi "dolu ama şablona benzemiyor" kuralından geliyor.
- **B:** 17 doğru, 4 boş: (0,0) (1,3) (2,5) (3,2). 2 eğik: (0,3) 6°, (2,2) 34°. 1 kusurlu: (3,4).

![fikstur_A](sonuclar/g2_fikstur_A.png)
![fikstur_B eşik 0.6](sonuclar/g2_fikstur_B_esik06.png)

### 0.6 ve 0.8 eşiklerinin fikstur_B üzerindeki farkı

fikstur_B'deki cep skorları:

| Cep | Durum | TM_CCOEFF_NORMED |
|---|---|---|
| 17 doğru parça | doğru | 0.931 – 0.960 |
| (0,3) | 6° eğik | 0.879 |
| (3,4) | kusurlu (delik yok) | 0.683 |
| (2,2) | 34° eğik | 0.492 |
| boş cepler | boş | ~0.05 |

- **0.6 eşiği 19 tespit veriyor.** 17 doğru parçanın yanında **kusurlu parça (0.683)** ve **6° eğik parça** da "parça var" diye geçiyor.
  - Sadece eşiğe bakan bir sistem kusurlu parçayı sağlam kabul eder.
  - Delik kontrolü bunu yakalıyor.
- **0.8 eşiği 18 tespit veriyor.** Kusurlu parça eleniyor. Ancak **6° eğik parça hâlâ geçiyor (0.879)**.
  - Template matching küçük dönmelere toleranslıdır.
  - Eşiği 0.9'a çıkarınca tam 17 tespit kalıyor. Ama doğru parçalar ile eğik parça arasında sadece 0.05'lik pay kalıyor. Işık biraz daha kötüleşirse doğru parçalar da kaçar.
  - Bu yüzden yön kontrolü eşikle değil, **açı ölçümüyle** yapıldı.
- **Eşiği düşürmenin bedeli yanlış kabul, yükseltmenin bedeli kaçırmadır.**
  - B'de 0.95'te tespit sayısı 9'a iniyor. Karanlık sol taraftaki doğru parçalar kaçıyor.
  - Eğimli ışık bütün skorları düşürdüğü için güvenli aralık daralıyor: A'da doğru parçalar 0.999, B'de 0.93–0.96.

| Eşik | 0.5 | 0.6 | 0.7 | 0.8 | 0.85 | 0.9 | 0.93 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| fikstur_B tespit | 19 | 19 | 18 | 18 | 18 | 17 | 17 | 9 |

---

## Görev 3 - Kendi eşleştirme fonksiyonlarımız

`gorev_3/main.py`

```
my_ssd(I, T) = Σ (I − T)²                                  ≡ cv2.TM_SQDIFF
my_ncc(I, T) = Σ (I−Ī)(T−T̄) / sqrt( Σ(I−Ī)² · Σ(T−T̄)² )   ≡ cv2.TM_CCOEFF_NORMED
```

Python döngüsü olmadan, sadece NumPy ile yazıldı:
- Pencere toplamları `Σ I` ve `Σ I²` **integral görüntü** (`cumsum`) ile her konum için O(1) zamanda hesaplanır.
- Çapraz terim `Σ I·T` **FFT** ile hesaplanır. Korelasyon teoremi kullanılır: `IFFT(FFT(I) · conj(FFT(T)))`.
- SSD şu açılımdan gelir: `Σ I² − 2 Σ I·T + Σ T²`.
- NCC'de şablon sıfır ortalamalı yapılır (`T' = T − T̄`). Böylece `Σ Ī·T' = 0` olur ve pay doğrudan `Σ I·T'` olur.
- Tanımdaki çift `for` döngülü sürüm (`my_ssd_dongu`) de yazıldı. Küçük bir kesitte vektörel sürümle karşılaştırıldı.

| Karşılaştırma (fikstur_A, 683 x 463 konum) | Süre | En büyük fark | Ortalama fark | Göreli fark | En iyi konum aynı |
|---|---|---|---|---|---|
| `my_ssd` | 16 ms | 86 | 14.9 | 3.7e-06 | evet |
| `cv2.TM_SQDIFF` | 6 ms | - | - | - | - |
| `my_ncc` | 20 ms | 4.6e-05 | 1.8e-06 | 4.6e-05 | evet |
| `cv2.TM_CCOEFF_NORMED` | 7 ms | - | - | - | - |
| `my_ssd_dongu` (çift for) | ~2.1 s (tahmin) | vektörel sürümle 3e-08 | | | |

- **Piksel farkı:** sonuçlar aynı. SSD'deki 86'lık fark mutlak olarak büyük görünür, ama değerler 10⁷ mertebesindedir. Göreli fark 4·10⁻⁶ olur. Bu fark OpenCV'nin `float32` ile toplama yapmasından gelir. NCC'de en büyük fark 5·10⁻⁵'tir.
- **Süre:**
  - OpenCV yaklaşık 3 kat daha hızlı. Optimize C++ kodu, SIMD ve çok çekirdek kullanıyor.
  - Tanımdaki çift döngü, FFT'li sürümden yaklaşık 100 kat daha yavaş.
  - Doğrudan hesap 316 bin konum × 4624 çarpım ≈ 1.5 milyar işlem tutar.

![Görev 3 karşılaştırma](sonuclar/g3_karsilastirma.png)

### fikstur_B (eğimli ışık): hangisi daha dayanıklı?

| | Doğru parçalardaki skor aralığı | En iyi "doğru olmayan" cep | Tek eşikle ayrılabilir mi? | En iyi 17 tespitten doğru olan |
|---|---|---|---|---|
| `my_ssd` (küçük iyi) | 1.24·10⁶ – 21.1·10⁶ (**17 kat**) | 4.9·10⁶ (6° eğik) | **hayır** | 12 / 17 |
| `my_ncc` (büyük iyi) | 0.931 – 0.960 | 0.879 (6° eğik) | **evet** | **17 / 17** |

![Görev 3 fikstur_B](sonuclar/g3_fikstur_B.png)

**NCC çok daha dayanıklıdır.**
- SSD ham piksel farkını toplar. Işık soldan sağa değiştiği için soldaki doğru parçalar daha karanlıktır. Bu parçaların SSD'si, sağdaki **eğik ve kusurlu** parçaların SSD'sinden bile büyüktür.
  - x = 100 sütunundaki doğru parçalar: 16–21·10⁶.
  - x = 430'daki 6° eğik parça: 4.9·10⁶.
  - Bu yüzden SSD'de doğruyu yanlıştan ayıracak tek bir eşik yoktur.
- NCC her pencereden kendi ortalamasını çıkarır. Bu, **parlaklık kaymasını** (I + b) yok eder. Sonra pencerenin standart sapmasına böler. Bu da **kontrast / kazanç değişimini** (a·I) yok eder.
  - Yani NCC, `a·I + b` türü doğrusal ışık değişimlerine karşı değişmezdir.
  - Bir pencere içinde ışık yaklaşık sabit kabul edilebildiği için eğimli ışıkta da doğru parçalar 0.93–0.96 aralığında kalır.

---

## Görev 4 - Videoda parça sayımı

`gorev_4/main.py`

Her karede şu adımlar uygulandı:
1. `TM_CCOEFF_NORMED` + eşik 0.8 + `NMSBoxes` ile parçalar bulunur.
2. Tespitler basit bir **en yakın komşu izleyicisi** ile kareden kareye bağlanır. Her iz bir sonraki karede `x + 6` piksel civarında beklenir, çünkü bant hızı 6 piksel/kare.
3. Bir izin merkezi önceki karede `x < 480`, bu karede `x ≥ 480` olursa sayaç bir artar.
4. İz başına `sayildi` bayrağı tutulur. Böylece her parça **bir kez** sayılır.

Sadece "bu karede çizginin üstünde bir tespit var mı" bakmak yetmez. Parça çizgiyi birkaç karede geçtiği için aynı parça defalarca sayılır. Bu yüzden iz takibi gerekir.

Bulunan geçiş kareleri JSON'daki geçiş kareleriyle ±3 kare toleransla eşleştirildi.

| Video | Bulunan | Doğru cevap | Doğru hedef | Kaçan | Yanlış sayım |
|---|---|---|---|---|---|
| konveyor_kolay.mp4 | **19** | 19 | 19 | 0 | 0 |
| konveyor_zor.mp4 | **14** | 14 (+7 pul/somun sayılmamalı) | 14 | 0 | 0 |

Geçiş kareleri doğru cevapla en fazla 1 kare farkla aynı. Örnek: zor videoda 124'e karşı 125. Fark, merkezin tam hangi karede 480'i geçtiğinin yuvarlanmasından gelir.

Çıktı videoları: [`sonuclar/g4_konveyor_kolay_sayim.mp4`](sonuclar/g4_konveyor_kolay_sayim.mp4),
[`sonuclar/g4_konveyor_zor_sayim.mp4`](sonuclar/g4_konveyor_zor_sayim.mp4)
- Sol üstte sayaç görünür.
- Kırmızı dikey çizgi x = 480 sayım çizgisidir.
- Yeşil kutular tespitlerdir ve üstlerinde skor yazar.

---

## Görev 5 - Eşik ve şablon analizi

`gorev_5/main.py`

### Zor videoda eşik taraması

| Eşik | Sayım | Doğru hedef | Kaçan hedef | Yanlış: kare pul | Yanlış: somun | Toplam hata |
|---|---|---|---|---|---|---|
| 0.50 | 21 | 14 | 0 | 4 | 3 | 7 |
| 0.55 | 21 | 14 | 0 | 4 | 3 | 7 |
| 0.60 | 18 | 14 | 0 | 4 | 0 | 4 |
| 0.65 | 18 | 14 | 0 | 4 | 0 | 4 |
| 0.70 | 18 | 14 | 0 | 4 | 0 | 4 |
| **0.75** | **14** | 14 | 0 | 0 | 0 | **0** |
| **0.80** | **14** | 14 | 0 | 0 | 0 | **0** |
| **0.85** | **14** | 14 | 0 | 0 | 0 | **0** |
| 0.90 | 10 | 10 | 4 | 0 | 0 | 4 |

Neden bu eşiklerde değiştiğini görmek için `konveyor_zor_kare_kutulari.json` kullanıldı. Her karede her nesnenin gerçek merkezindeki skor okundu:

| Nesne | Kare sayısı | min | medyan | max |
|---|---|---|---|---|
| hedef parça | 2097 | **0.874** | 0.953 | 0.980 |
| kare pul | 587 | 0.700 | 0.707 | **0.714** |
| altıgen somun | 457 | 0.578 | 0.587 | **0.596** |

![Skor dağılımı](sonuclar/g5_skor_dagilimi.png)

- **Somunlar eşik ≤ 0.596 iken sayılıyor.** Tarama adımında 0.55'te sayılıyor, 0.60'ta artık sayılmıyor.
  - Somunun ortasında koyu bir delik ve parlak bir gövdesi var. Bu, şablonun ana yapısına (parlak disk + koyu merkez) kısmen benzer.
- **Kare pullar eşik ≤ 0.714 iken sayılıyor.** Tarama adımında 0.70'te sayılıyor, 0.75'te artık sayılmıyor.
  - Pul da parlak bir yüzey ve ortada koyu bir delik. Somundan daha büyük ve dolgun olduğu için şablona daha çok benziyor.
- **Hedef parçalar eşik > 0.874 iken kaçmaya başlıyor.** Tarama adımında 0.85'te hepsi sayılıyor, 0.90'da 4 parça kaçıyor.
  - ±10° dönme ve ışık titremesi bazı karelerde skoru 0.87–0.89'a düşürüyor.
  - Bir parça çizgiyi geçtiği karelerde eşiğin altında kalırsa iz kopuyor ve sayılmıyor.
- **Güvenli aralık 0.72 – 0.87'dir.** Görev 4'te bu aralığın ortasına yakın olan **0.8** seçildi.

### Fikstür şablonunu videoda kullanmak

| Şablon | Kolay videoda hedef parça skoru (medyan) | Zor videoda hedef parça skoru |
|---|---|---|
| `sablon_konveyor.png` (banttan kırpılmış) | **0.997** | min 0.874, medyan 0.953 |
| `sablon_parca.png` (fikstürden kırpılmış) | 0.787 | min **0.613**, medyan 0.706 |

| Video | Eşik | Fikstür şablonuyla sayım | Doğru cevap |
|---|---|---|---|
| kolay | 0.7 | 19 | 19 |
| kolay | **0.8** | **0** | 19 |
| zor | 0.6 | 14 | 14 |
| zor | 0.7 | 8 (6 kaçan) | 14 |
| zor | **0.8** | **0** | 14 |

![Fikstür şablonu videoda](sonuclar/g5_fikstur_sablonu_videoda.png)

Fikstür şablonuyla parça hâlâ "bulunabiliyor", ama skorun tavanı 1.0'dan 0.79'a iniyor. Konveyör şablonuyla ayarlanmış 0.8 eşiğinde **hiçbir parça sayılmıyor**.

Şablon, arandığı sahneden kırpılmalıdır, çünkü şablon sadece parçayı değil **parçanın çevresini de** taşır:
- **Arka plan farklı.**
  - Fikstür şablonunun köşelerinde fırçalanmış gri metal plaka ve cebin koyu halkası var.
  - Videoda parçanın etrafı koyu bant.
  - Parçanın dairesi dışında kalan köşeler (68x68 şablonun yaklaşık üçte biri) arka plandır ve sahneyle uyuşmaz.
- **Ölçek ve kenar farklı.** Fikstür şablonu 68x68, videodaki parça 66x66. Fikstürde parça bir cebe oturur ve dış halkası farklı görünür.
- **Işık ve kontrast farklı.** NCC doğrusal ışık değişimine dayanıklıdır, ama arka planın yapısı değişince bu yetmez.

Sonuç olarak skor tavanı düşer ve hedef parça ile pul/somun arasındaki güvenli eşik aralığı daralır:
- Banttan kırpılmış şablonda hedef ile en benzer pul arasındaki pay 0.874 − 0.714 = **0.16**.
- Fikstür şablonunda hedefin en düşük skoru 0.61. Zor videoda 0.7'de bile 6 parça kaçıyor.

Gerçek bir hatta ışık ya da arka plan biraz daha değişirse bu sistem çalışmaz. Doğru yol, şablonu sistemin çalışacağı kameradan, aynı ışık ve arka plan altında kırpmaktır.
