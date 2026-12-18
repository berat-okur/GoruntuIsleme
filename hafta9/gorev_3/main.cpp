// Hafta 9 - Görev 3: 8K çözünürlükte 3 kanallı BMP oluşturma, OpenCV ile açma,
// her piksel değerini 2'ye bölüp BMP olarak kaydetme ve düzenleme süresini
// (açma ve kaydetme hariç) hassas ölçme.
//
// Yapılanlar:
//   1. 7680x4320 (8K UHD) 3 kanallı görüntü oluşturulur (kahve.png'nin 16:9 kesiti
//      büyütülür, böylece her piksel farklıdır) ve BMP olarak yazılır.
//   2. BMP cv::imread ile açılır. Açma ve kaydetme süreleri ayrıca raporlanır ama
//      düzenleme süresine katılmaz.
//   3. "Her piksel değerini 2'ye bölme" altı farklı yolla yapılır ve süreleri
//      ölçülür. Ölçüm std::chrono::steady_clock ile nanosaniye çözünürlükte yapılır.
//      Her yöntem önce bir kez ısınma için çalıştırılır, sonra 10 kez ölçülür ve
//      en kısa, medyan ve en uzun süre verilir. Girdi her ölçümden önce
//      kopyalanır; kopyalama ölçüme dahil değildir.
//   4. Doğrulama: her yöntemin çıktısı referansla (tamsayı bölmesi v/2) piksel
//      piksel karşılaştırılır. OpenCV'nin img/2 işleminin yuvarlama farkı gösterilir.
//   5. Sonuç BMP olarak kaydedilir, tekrar okunup kaydedilenle karşılaştırılır.
//
// Çalıştırma (hafta9 klasöründen): ./gorev_3/gorev_3 [veri] [sonuclar]
// Çıktılar: sonuclar/g3_8k_*.bmp (~100 MB, git'e eklenmez), g3_*.png, g3_rapor.txt
#include <thread>

#include "../ortak/h9_ortak.hpp"

using namespace h9;

namespace {

using Saat = std::chrono::steady_clock;

// 1) cv::Mat::at ile: her erişimde indeks hesabı (ve Debug derlemede sınır kontrolü)
void bolAt(cv::Mat& m) {
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x) {
            cv::Vec3b& p = m.at<cv::Vec3b>(y, x);
            p[0] /= 2;
            p[1] /= 2;
            p[2] /= 2;
        }
}

// 2) Satır işaretçisi: her satırın başlangıcı bir kez alınır, satır içinde düz dizi gibi gezilir
void bolSatir(cv::Mat& m) {
    const int n = m.cols * m.channels();
    for (int y = 0; y < m.rows; ++y) {
        uchar* p = m.ptr<uchar>(y);
        for (int i = 0; i < n; ++i) p[i] = static_cast<uchar>(p[i] >> 1);   // v/2 (işaretsiz, aşağı yuvarlar)
    }
}

// 3) Sürekli bellek: Mat satır arası boşluksuzsa bütün görüntü tek bir dizidir
void bolSurekli(cv::Mat& m) {
    CV_Assert(m.isContinuous());
    uchar* p = m.data;
    const size_t n = m.total() * m.channels();
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uchar>(p[i] >> 1);
}

// 4) Arama tablosu (LUT): 256 olası değerin sonucu bir kez hesaplanır
void bolLut(cv::Mat& m) {
    static const cv::Mat tablo = [] {
        cv::Mat t(1, 256, CV_8U);
        for (int i = 0; i < 256; ++i) t.at<uchar>(i) = static_cast<uchar>(i / 2);
        return t;
    }();
    cv::LUT(m, tablo, m);
}

// 5) Çok iş parçacığı: satırlar cv::parallel_for_ ile çekirdeklere dağıtılır
void bolParalel(cv::Mat& m) {
    const int n = m.cols * m.channels();
    cv::parallel_for_(cv::Range(0, m.rows), [&](const cv::Range& aralik) {
        for (int y = aralik.start; y < aralik.end; ++y) {
            uchar* p = m.ptr<uchar>(y);
            for (int i = 0; i < n; ++i) p[i] = static_cast<uchar>(p[i] >> 1);
        }
    });
}

// 6) OpenCV aritmetiği: m / 2. Sonucu en yakın tamsayıya yuvarlar (cvRound, eşitlikte çifte)
void bolOpenCV(cv::Mat& m) { m = m / 2; }

struct Olcum {
    double enKisa, medyan, enUzun;
};

Olcum olc(const cv::Mat& girdi, cv::Mat& cikti, void (*f)(cv::Mat&), int tekrar = 10) {
    cv::Mat calisma = girdi.clone();
    f(calisma);   // ısınma: önbellek, sayfa hataları, iş parçacığı havuzu
    std::vector<double> sureler;
    for (int t = 0; t < tekrar; ++t) {
        girdi.copyTo(calisma);   // kopyalama ölçüme dahil değil
        auto bas = Saat::now();
        f(calisma);
        auto bit = Saat::now();
        sureler.push_back(std::chrono::duration<double, std::milli>(bit - bas).count());
    }
    cikti = calisma;
    return {*std::min_element(sureler.begin(), sureler.end()), medyan(sureler),
            *std::max_element(sureler.begin(), sureler.end())};
}

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    const int W = 7680, H = 4320;
    const std::string girdiYol = cikti + "/g3_8k_orijinal.bmp", ciktiYol = cikti + "/g3_8k_duzenlenmis.bmp";
    r.satir("=== Hafta 9 Gorev 3: 8K BMP, her pikseli 2'ye bolme, hassas sure olcumu ===");

    // ---------------------------------------------------------------------
    // 1. 8K görüntü oluştur ve BMP olarak yaz
    // ---------------------------------------------------------------------
    {
        cv::Mat kaynak = oku(veri + "/kahve.png");
        int kh = kaynak.cols * 9 / 16;   // 16:9 kesit: 600x337
        cv::Mat kesit = kaynak(cv::Rect(0, (kaynak.rows - kh) / 2, kaynak.cols, kh)), sekizK;
        cv::resize(kesit, sekizK, {W, H}, 0, 0, cv::INTER_CUBIC);
        Sure t;
        cv::imwrite(girdiYol, sekizK);
        r.satir(fmt("Olusturuldu: %dx%d, 3 kanal (kahve.png 16:9 kesiti buyutuldu), BMP yazma %.0f ms", W, H, t.ms()));
    }

    // ---------------------------------------------------------------------
    // 2. OpenCV ile aç
    // ---------------------------------------------------------------------
    Sure tAc;
    cv::Mat img = cv::imread(girdiYol, cv::IMREAD_COLOR);
    double msAc = tAc.ms();
    if (img.empty()) {
        std::cerr << "8K BMP acilamadi\n";
        return 1;
    }
    size_t bayt = img.total() * img.channels();
    r.satir(fmt("Acildi: %dx%d, %d kanal, %s, %.1f MB veri, dosya %zu bayt (= 54 + %zu), acma %.0f ms", img.cols,
                img.rows, img.channels(), img.isContinuous() ? "surekli bellek" : "surekli degil", bayt / 1e6,
                static_cast<size_t>(std::filesystem::file_size(girdiYol)), bayt, msAc));
    r.satir("Acma ve kaydetme sureleri asagidaki duzenleme suresine DAHIL DEGILDIR.");

    // ---------------------------------------------------------------------
    // 3. Düzenleme: altı yöntem
    // ---------------------------------------------------------------------
    r.satir(fmt("\nSaat: std::chrono::steady_clock, cozunurluk %.0f ns. Her yontem: 1 isinma + 10 olcum.",
                1e9 * Saat::period::num / Saat::period::den));
    r.satir(fmt("Makine: %u donanim is parcacigi, OpenCV %d is parcacigi kullaniyor.", std::thread::hardware_concurrency(),
                cv::getNumThreads()));
    struct Yontem {
        std::string ad;
        void (*f)(cv::Mat&);
    };
    std::vector<Yontem> yontemler = {{"1) at<Vec3b>(y,x) dongusu", bolAt},
                                     {"2) satir isaretcisi, v >> 1", bolSatir},
                                     {"3) surekli bellek, tek dongu", bolSurekli},
                                     {"4) cv::LUT (arama tablosu)", bolLut},
                                     {"5) cv::parallel_for_ satirlar", bolParalel},
                                     {"6) OpenCV aritmetigi img / 2", bolOpenCV}};
    cv::Mat referans = img.clone();
    bolSatir(referans);   // tanım: tamsayı bölmesi, v / 2 = floor(v / 2)
    r.satir(fmt("%-32s %10s %10s %10s %11s   %s", "yontem", "en kisa", "medyan", "en uzun", "Mpiksel/s",
                "referansla (v/2 tamsayi) fark"));
    std::vector<std::string> kat;
    Vektor seriMin;
    cv::Mat opencvSonuc, duzenlenmis;
    for (auto& y : yontemler) {
        cv::Mat sonuc;
        Olcum o = olc(img, sonuc, y.f);
        cv::Mat fark = sonuc != referans;
        int farkli = cv::countNonZero(fark.reshape(1));
        r.satir(fmt("%-32s %8.2fms %8.2fms %8.2fms %11.0f   %s", y.ad.c_str(), o.enKisa, o.medyan, o.enUzun,
                    img.total() / 1e6 / (o.medyan / 1000), farkli == 0 ? "birebir ayni" : fmt("%d deger farkli (%.1f%%)", farkli, 100.0 * farkli / bayt).c_str()));
        kat.push_back(y.ad.substr(3, 18));
        seriMin.push_back(o.medyan);
        if (y.f == bolOpenCV) opencvSonuc = sonuc;
        if (y.f == bolSatir) duzenlenmis = sonuc;
    }
    // Ölçümün kendisinin kontrolü: aynı işlem cv::getTickCount ile
    {
        cv::Mat c = img.clone();
        int64 t0 = cv::getTickCount();
        bolSatir(c);
        int64 t1 = cv::getTickCount();
        r.satir(fmt("Kontrol: yontem 2 bir kez cv::getTickCount ile: %.2f ms (chrono ile ayni duzeyde olmali).",
                    (t1 - t0) * 1000.0 / cv::getTickFrequency()));
    }
    cv::imwrite(cikti + "/g3_sure_grafigi.png",
                cubukGrafik(kat, {seriMin}, {}, "8K (33.2 Mpiksel, 99.5 MB) her degeri 2'ye bolme: medyan sure (ms)", 0,
                            *std::max_element(seriMin.begin(), seriMin.end()) * 1.1, {900, 440}, true));

    // OpenCV yuvarlama farkı
    {
        r.satir("\nimg / 2 neden farkli? OpenCV aritmetigi sonucu en yakin tamsayiya yuvarlar (saturate_cast,");
        r.satir("esitlikte cift sayiya: banker's rounding); C++ tamsayi bolmesi ise asagi yuvarlar:");
        std::string s1 = "  v        :", s2 = "  v / 2 (C++):", s3 = "  img / 2   :";
        for (int v : {0, 1, 2, 3, 4, 5, 6, 7, 254, 255}) {
            cv::Mat m(1, 1, CV_8U, cv::Scalar(v));
            cv::Mat d = m / 2;
            s1 += fmt(" %4d", v);
            s2 += fmt(" %4d", v / 2);
            s3 += fmt(" %4d", d.at<uchar>(0));
        }
        r.satir(s1);
        r.satir(s2);
        r.satir(s3);
        r.satir("  1.5 -> 2, 2.5 -> 2, 3.5 -> 4: tek sayilarin yarisi 1 fazla. Gorev 'her piksel degerini 2'ye bol'");
        r.satir("  dedigi icin referans olarak tamsayi bolmesi alindi; iki tanim da gecerlidir, fark en fazla 1.");
        Fark f = karsilastir(opencvSonuc, referans);
        r.satir("  8K goruntude img/2 vs v/2: " + farkYazi(f));
    }

    // Sonucun mantıklılık kontrolü
    {
        cv::Scalar a = cv::mean(img), b = cv::mean(duzenlenmis);
        r.satir(fmt("\nKontrol: kanal ortalamalari once (%.2f, %.2f, %.2f), sonra (%.2f, %.2f, %.2f); oran %.4f",
                    a[0], a[1], a[2], b[0], b[1], b[2], (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2])));
        r.satir("  Oran 0.5'ten biraz kucuk: tek degerlerde 0.5 asagi yuvarlanir (ortalama -0.25).");
        double mx;
        cv::minMaxLoc(duzenlenmis.reshape(1), nullptr, &mx);
        r.satir(fmt("  Sonucun en buyuk degeri %.0f (255 / 2 = 127): goruntu yaklasik yarisi kadar karardi.", mx));
    }

    // ---------------------------------------------------------------------
    // 4. Kaydet ve tekrar okuyup kontrol et
    // ---------------------------------------------------------------------
    Sure tKay;
    cv::imwrite(ciktiYol, duzenlenmis);
    double msKay = tKay.ms();
    cv::Mat geri = cv::imread(ciktiYol, cv::IMREAD_COLOR);
    r.satir(fmt("\nKaydedildi: %s (%zu bayt), kaydetme %.0f ms. Tekrar okununca duzenlenmis goruntuyle %s.",
                ciktiYol.c_str(), static_cast<size_t>(std::filesystem::file_size(ciktiYol)), msKay,
                cv::norm(geri, duzenlenmis, cv::NORM_INF) == 0 ? "birebir ayni" : "FARKLI"));
    r.satir(fmt("Toplam akista: acma %.0f ms + duzenleme ~%.0f ms (yontem 2) + kaydetme %.0f ms. Disk G/C islemi", msAc,
                seriMin[1], msKay));
    r.satir("duzenlemenin kendisinden uzun surebilir; bu yuzden olcum sadece duzenleme kismini kapsar.");

    r.satir("\nYorum:");
    r.satir("- at<Vec3b>(y,x) her erisimde satir*adim + sutun*3 hesaplar; derleyici bunu kismen optimize eder,");
    r.satir("  ama satir isaretcisi her satirda adresi bir kez alir ve ic dongu duz bir dizi olur.");
    r.satir("- Satir isaretcisi (2) ve tek dongu (3) ayni isi yapar; aralarindaki fark olcum gurultusu duzeyinde");
    r.satir("  (bu 2 cekirdekli sanal makinede sureler calistirmadan calistirmaya +-%20 oynuyor). Asil maliyet");
    r.satir("  99.5 MB'yi okuyup yazmak: islem cok basit oldugu icin hesaptan cok bellek erisimi belirleyici.");
    r.satir("- cv::LUT bu islemde basit donguden hizli degil: her deger icin tablodan okuma, tek bir kaydirma");
    r.satir("  (>> 1) isleminden pahali. LUT'un avantaji karmasik fonksiyonlarda (gama, log) ortaya cikar.");
    r.satir("- cv::parallel_for_ 2 cekirdekle hizlaniyor ama 2 kat degil: bellek bant genisligi iki cekirdek");
    r.satir("  arasinda paylasiliyor.");
    r.satir("- OpenCV'nin img / 2 islemi ve parallel_for_ en hizli ikili (siralari olcumden olcume degisir).");
    r.satir("  img / 2 SIMD vektor komutlariyla tek komutta 16-32 bayt isler ve paraleldir; ama yuvarlamasi");
    r.satir("  tamsayi bolmesinden farkli (asagida).");
    r.satir("- Olcumde en kisa sure gercek maliyete en yakin olandir (isletim sistemi kesintisi en az); medyan");
    r.satir("  tipik durumu gosterir. Tek olcum yaniltici olabilir (en uzun sutun).");

    // Görsel kanıt (PNG, depoda tutulur): küçültülmüş önce/sonra ve 1:1 kesit
    {
        cv::Mat kOnce, kSonra;
        cv::resize(img, kOnce, {960, 540}, 0, 0, cv::INTER_AREA);
        cv::resize(duzenlenmis, kSonra, {960, 540}, 0, 0, cv::INTER_AREA);
        cv::Rect kesit(3600, 1500, 480, 270);
        cv::Mat p = panel({baslikEkle(kOnce, "8K orijinal (kucultulmus)"), baslikEkle(kSonra, "Her deger / 2 (kucultulmus)"),
                           baslikEkle(img(kesit), "Orijinal, 1:1 kesit"), baslikEkle(duzenlenmis(kesit), "Duzenlenmis, 1:1 kesit")},
                          2, 980, 580);
        cv::imwrite(cikti + "/g3_once_sonra.png", p);
    }
    r.kaydet(cikti + "/g3_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g3_*\n";
    return 0;
}
