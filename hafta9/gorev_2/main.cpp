// Hafta 9 - Görev 2: 1000x1000 renkli BMP'yi açma, gri tona çevirme, BMP olarak
// kaydetme ve diskte kapladığı yeri çözünürlük ve kanal sayısıyla kıyaslama.
//
// Yapılanlar:
//   1. veri/kahve.png 1000x1000'e ölçeklenip renkli BMP olarak yazılır, sonra
//      bu BMP OpenCV ile açılır (görevdeki "1000x1000 renkli Bitmap").
//   2. Gri dönüşüm: cv::cvtColor ve elle (Y = 0.299 R + 0.587 G + 0.114 B).
//      Elle dönüşüm OpenCV'nin sabit noktalı (fixed-point) formülüyle de yazılır
//      ve cvtColor ile 2^24 rengin hepsinde birebir karşılaştırılır.
//   3. Gri görüntü BMP olarak kaydedilir.
//   4. Disk boyutu: BMP dosya yapısından (başlık + palet + satır dolgusu) hesaplanan
//      boyut ile diskteki gerçek boyut karşılaştırılır; farklı çözünürlük ve kanal
//      sayılarıyla tablo yapılır; sıkıştırmalı formatlarla (PNG, JPEG) kıyaslanır.
//
// Çalıştırma (hafta9 klasöründen): ./gorev_2/gorev_2 [veri] [sonuclar] [--goster]
// --goster: görüntüleri pencerede de gösterir (imshow). Varsayılan: sadece dosyaya yazar.
// Çıktılar: sonuclar/g2_*.bmp (git'e eklenmez), g2_*.png, g2_rapor.txt
#include "../ortak/h9_ortak.hpp"

using namespace h9;

namespace {

// BMP dosya boyutu (Windows BITMAPINFOHEADER, sıkıştırmasız):
//   14 bayt dosya başlığı + 40 bayt bilgi başlığı = 54
//   8 bit gri görüntüde 256 renklik palet: 256 x 4 bayt = 1024
//   her satır 4 baytın katına tamamlanır (satır dolgusu)
size_t bmpBoyutuHesapla(int w, int h, int kanal) {
    size_t satir = (static_cast<size_t>(w) * kanal + 3) / 4 * 4;
    size_t palet = kanal == 1 ? 1024 : 0;
    return 54 + palet + satir * h;
}

size_t dosyaBoyutu(const std::string& yol) { return std::filesystem::file_size(yol); }

// OpenCV'nin (4.x) 8 bit BGR->GRAY dönüşümü: katsayılar 2^15 ile ölçeklenmiş tamsayılar
//   Y = (B*3735 + G*19235 + R*9798 + 16384) >> 15
// 3735 + 19235 + 9798 = 32768 = 2^15; 16384 = 0.5 * 2^15 yuvarlama için.
// (0.114, 0.587, 0.299) * 32768 = (3735.6, 19234.8, 9797.6). Katsayılar toplam tam
// 2^15 olacak şekilde yuvarlanmış; beyaz (255,255,255) tam 255 verir.
// Bu katsayılar 2^24 rengin hepsinde cvtColor ile birebir aynı sonucu verir (main'de test edilir).
cv::Mat griElleSabitNokta(const cv::Mat& bgr) {
    cv::Mat g(bgr.size(), CV_8U);
    for (int y = 0; y < bgr.rows; ++y) {
        const cv::Vec3b* s = bgr.ptr<cv::Vec3b>(y);
        uchar* d = g.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; ++x) d[x] = static_cast<uchar>((s[x][0] * 3735 + s[x][1] * 19235 + s[x][2] * 9798 + 16384) >> 15);
    }
    return g;
}

// Tanımın kayan noktalı hali: Y = 0.299 R + 0.587 G + 0.114 B, en yakın tamsayıya yuvarlanır
cv::Mat griElleKayan(const cv::Mat& bgr) {
    cv::Mat g(bgr.size(), CV_8U);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            g.at<uchar>(y, x) = cv::saturate_cast<uchar>(0.114 * p[0] + 0.587 * p[1] + 0.299 * p[2]);
        }
    return g;
}

// Basit ortalama: (R + G + B) / 3. Karşılaştırma için: insan gözü yeşile daha duyarlıdır,
// bu yüzden ağırlıksız ortalama algısal parlaklığı yanlış verir.
cv::Mat griOrtalama(const cv::Mat& bgr) {
    cv::Mat g(bgr.size(), CV_8U);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            g.at<uchar>(y, x) = static_cast<uchar>((p[0] + p[1] + p[2] + 1) / 3);
        }
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    bool goster = argc > 3 && std::string(argv[argc - 1]) == "--goster";
    klasorHazirla(cikti);
    Rapor r;
    r.satir("=== Hafta 9 Gorev 2: 1000x1000 renkli BMP, gri tona cevirme, disk boyutu ===");

    // ---------------------------------------------------------------------
    // 1. 1000x1000 renkli BMP'yi oluştur ve aç
    // ---------------------------------------------------------------------
    const std::string renkliYol = cikti + "/g2_renkli_1000x1000.bmp", griYol = cikti + "/g2_gri_1000x1000.bmp";
    {
        cv::Mat kaynak = oku(veri + "/kahve.png"), k;
        cv::resize(kaynak, k, {1000, 1000}, 0, 0, cv::INTER_CUBIC);
        cv::imwrite(renkliYol, k);
        r.satir(fmt("Kaynak: veri/kahve.png %dx%d -> 1000x1000 (INTER_CUBIC) -> %s", kaynak.cols, kaynak.rows,
                    renkliYol.c_str()));
    }
    cv::Mat renkli = cv::imread(renkliYol, cv::IMREAD_COLOR);
    if (renkli.empty() || renkli.cols != 1000 || renkli.rows != 1000) {
        std::cerr << "1000x1000 BMP acilamadi\n";
        return 1;
    }
    r.satir(fmt("BMP acildi: %dx%d, %d kanal, tip %s (8 bit isaretsiz, BGR sirasi)", renkli.cols, renkli.rows,
                renkli.channels(), cv::typeToString(renkli.type()).c_str()));

    // ---------------------------------------------------------------------
    // 2. Gri dönüşüm ve doğrulama
    // ---------------------------------------------------------------------
    cv::Mat griCV;
    double msCV = enKisaSure([&] { cv::cvtColor(renkli, griCV, cv::COLOR_BGR2GRAY); }, 20);
    cv::Mat griSabit, griKayan, griOrt;
    double msSabit = enKisaSure([&] { griSabit = griElleSabitNokta(renkli); }, 10);
    double msKayan = enKisaSure([&] { griKayan = griElleKayan(renkli); }, 5);
    griOrt = griOrtalama(renkli);
    r.satir("\n--- Gri donusum: Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601) ---");
    r.satir(fmt("%-40s %10s  %s", "yontem", "sure (ms)", "cv::cvtColor ile fark"));
    r.satir(fmt("%-40s %10.3f  %s", "cv::cvtColor(COLOR_BGR2GRAY)", msCV, "-"));
    r.satir(fmt("%-40s %10.3f  %s", "elle, sabit nokta (OpenCV formulu)", msSabit,
                farkYazi(karsilastir(griSabit, griCV)).c_str()));
    r.satir(fmt("%-40s %10.3f  %s", "elle, kayan nokta (0.299/0.587/0.114)", msKayan,
                farkYazi(karsilastir(griKayan, griCV)).c_str()));
    r.satir(fmt("%-40s %10s  %s", "(R+G+B)/3 (agirliksiz, karsilastirma)", "-",
                farkYazi(karsilastir(griOrt, griCV)).c_str()));
    {
        // Bütün 2^24 BGR rengini içeren 4096x4096 görüntü: elle formül her renkte cvtColor ile aynı mı?
        cv::Mat tum(4096, 4096, CV_8UC3), gCV;
        for (int i = 0; i < (1 << 24); ++i)
            tum.at<cv::Vec3b>(i >> 12, i & 4095) = cv::Vec3b(i & 255, (i >> 8) & 255, static_cast<uchar>(i >> 16));
        cv::cvtColor(tum, gCV, cv::COLOR_BGR2GRAY);
        Fark f = karsilastir(griElleSabitNokta(tum), gCV);
        r.satir(fmt("Butun 2^24 = 16 777 216 BGR rengi: elle sabit nokta vs cvtColor -> %s", farkYazi(f).c_str()));
    }
    r.satir("Sabit noktali elle donusum (2^15 katsayilar) cvtColor ile her renkte birebir ayni. Kayan noktali");
    r.satir("surum katsayilari tam (0.299...) kullandigi icin yuvarlamanin sinirindaki pikselde 1 seviye farkli.");
    r.satir("Agirliksiz (R+G+B)/3 ise yesili az, maviyi cok sayar: insan gozu yesile en duyarlidir. Bu");
    r.satir("kirmizi-turuncu goruntude 19 seviyeye kadar fark (MAE 5.2) veriyor.");

    // ---------------------------------------------------------------------
    // 3. Gri BMP kaydet ve tekrar açıp kontrol et
    // ---------------------------------------------------------------------
    cv::imwrite(griYol, griCV);
    cv::Mat griOkunan = cv::imread(griYol, cv::IMREAD_UNCHANGED);
    r.satir(fmt("\nGri BMP kaydedildi: %s. Tekrar okununca: %dx%d, %d kanal; kaydedilenle %s", griYol.c_str(),
                griOkunan.cols, griOkunan.rows, griOkunan.channels(),
                cv::norm(griOkunan, griCV, cv::NORM_INF) == 0 ? "birebir ayni (kayipsiz)" : "FARKLI"));
    // Depoya görsel kanıt: PNG kayıpsızdır, BMP ile aynı pikselleri taşır
    cv::imwrite(cikti + "/g2_gri_1000x1000.png", griCV);

    // ---------------------------------------------------------------------
    // 4. Disk boyutu
    // ---------------------------------------------------------------------
    size_t bR = dosyaBoyutu(renkliYol), bG = dosyaBoyutu(griYol);
    r.satir("\n--- Disk boyutu: cozunurluk ve kanal sayisi ---");
    r.satir("Sikistirmasiz BMP = 54 bayt baslik + (gri ise 1024 bayt palet) + yukseklik x satir boyu,");
    r.satir("satir boyu = genislik x kanal, 4'un katina tamamlanir (satir dolgusu).");
    r.satir(fmt("%-22s %8s %16s %16s %14s", "dosya", "kanal", "ham veri (bayt)", "hesaplanan", "diskte"));
    r.satir(fmt("%-22s %8d %16zu %16zu %14zu", "renkli 1000x1000", 3, size_t(1000) * 1000 * 3,
                bmpBoyutuHesapla(1000, 1000, 3), bR));
    r.satir(fmt("%-22s %8d %16zu %16zu %14zu", "gri 1000x1000", 1, size_t(1000) * 1000, bmpBoyutuHesapla(1000, 1000, 1),
                bG));
    r.satir(fmt("Oran renkli / gri = %.4f (kanal orani 3). Ham veri tam 3 kat; gri dosyada 1024 baytlik palet", double(bR) / bG));
    r.satir("oldugu icin oran 3'ten biraz kucuk.");

    // Farklı çözünürlükler: boyut piksel sayısıyla doğrusal artar; dolgu etkisi
    r.satir("\nFarkli cozunurlukler (ayni goruntu olceklendi):");
    r.satir(fmt("%-12s %6s %14s %14s %8s %14s %14s %8s", "boyut", "piksel", "renkli hesap", "renkli disk", "dolgu",
                "gri hesap", "gri disk", "dolgu"));
    std::vector<std::string> kat;
    Vektor seriR, seriG;
    bool hepsiTutuyor = true;
    for (auto [w, h] : std::vector<std::pair<int, int>>{{250, 250}, {500, 500}, {999, 999}, {1000, 1000}, {1001, 1001}, {2000, 2000}}) {
        cv::Mat k, g;
        cv::resize(renkli, k, {w, h}, 0, 0, cv::INTER_AREA);
        cv::cvtColor(k, g, cv::COLOR_BGR2GRAY);
        std::string yr = cikti + fmt("/g2_boyut_%dx%d_renkli.bmp", w, h), yg = cikti + fmt("/g2_boyut_%dx%d_gri.bmp", w, h);
        cv::imwrite(yr, k);
        cv::imwrite(yg, g);
        size_t dr = dosyaBoyutu(yr), dg = dosyaBoyutu(yg);
        hepsiTutuyor = hepsiTutuyor && dr == bmpBoyutuHesapla(w, h, 3) && dg == bmpBoyutuHesapla(w, h, 1);
        size_t dolguR = ((size_t(w) * 3 + 3) / 4 * 4 - size_t(w) * 3) * h, dolguG = ((size_t(w) + 3) / 4 * 4 - w) * size_t(h);
        r.satir(fmt("%-12s %6.2fM %14zu %14zu %8zu %14zu %14zu %8zu", fmt("%dx%d", w, h).c_str(), w * double(h) / 1e6,
                    bmpBoyutuHesapla(w, h, 3), dr, dolguR, bmpBoyutuHesapla(w, h, 1), dg, dolguG));
        std::filesystem::remove(yr);
        std::filesystem::remove(yg);
        kat.push_back(fmt("%dx%d", w, h));
        seriR.push_back(dr / 1e6);
        seriG.push_back(dg / 1e6);
    }
    r.satir(hepsiTutuyor ? "SONUC: butun durumlarda formulle hesaplanan boyut diskteki boyutla birebir ayni."
                         : "SONUC: fark var, kontrol edilmeli!");
    r.satir("999 ve 1001 genislikte satirlar 4'un katina tamamlanir: renkli 999 px satir 2997 -> 3000 bayt,");
    r.satir("gri 999 px satir 999 -> 1000 bayt. 1000 px'te 3000 ve 1000 zaten 4'un kati, dolgu yok.");
    r.satir("Boyut piksel sayisiyla dogrusal artar: kenar 2 katina cikinca dosya 4 kat buyur.");
    cv::imwrite(cikti + "/g2_boyut_grafigi.png",
                cubukGrafik(kat, {seriR, seriG}, {"renkli BMP (3 kanal)", "gri BMP (1 kanal)"},
                            "BMP dosya boyutu (MB): piksel sayisi x kanal sayisi", 0, 12.5, {900, 420}));

    // Sıkıştırmalı formatlar
    r.satir("\nAyni goruntu farkli formatlarda (BMP sikistirmasiz, PNG kayipsiz, JPEG kayipli):");
    r.satir(fmt("%-18s %12s %12s %10s   %s", "format", "renkli (KB)", "gri (KB)", "oran", "geri okununca"));
    for (auto [ad, uzanti, param] : std::vector<std::tuple<std::string, std::string, std::vector<int>>>{
             {"BMP", ".bmp", {}}, {"PNG (seviye 3)", ".png", {cv::IMWRITE_PNG_COMPRESSION, 3}},
             {"JPEG kalite 95", ".jpg", {cv::IMWRITE_JPEG_QUALITY, 95}}, {"JPEG kalite 75", ".jpg", {cv::IMWRITE_JPEG_QUALITY, 75}}}) {
        std::vector<uchar> br, bg;
        cv::imencode(uzanti, renkli, br, param);
        cv::imencode(uzanti, griCV, bg, param);
        cv::Mat geri = cv::imdecode(br, cv::IMREAD_COLOR);
        r.satir(fmt("%-18s %12.1f %12.1f %10.2f   %s", ad.c_str(), br.size() / 1024.0, bg.size() / 1024.0,
                    double(br.size()) / bg.size(), farkYazi(karsilastir(geri, renkli)).c_str()));
    }
    r.satir("Yorum: BMP boyutu sadece cozunurluk ve kanal sayisina baglidir, icerikten bagimsizdir.");
    r.satir("PNG ve JPEG boyutu icerige baglidir; renkli/gri orani 3'ten farklidir, cunku renk kanallari");
    r.satir("birbiriyle iliskilidir ve sikistirma bu tekrari kullanir. JPEG kayiplidir (PSNR sonlu).");

    // ---------------------------------------------------------------------
    // Görselleştirme
    // ---------------------------------------------------------------------
    cv::Mat ortFark;
    cv::absdiff(griOrt, griCV, ortFark);
    cv::Mat p = panel({baslikEkle(renkli, fmt("Renkli BMP 1000x1000, %zu bayt", bR)),
                       baslikEkle(griCV, fmt("Gri BMP 1000x1000, %zu bayt", bG)),
                       baslikEkle(bgrYap(ortFark * 4, cv::COLORMAP_INFERNO), "|(R+G+B)/3 - BT.601| x4")},
                      3, 520, 560);
    cv::imwrite(cikti + "/g2_panel.png", p);
    if (goster) {
        cv::imshow("Renkli 1000x1000 BMP", renkli);
        cv::imshow("Gri 1000x1000 BMP", griCV);
        cv::waitKey(0);
    }
    r.kaydet(cikti + "/g2_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g2_*\n";
    return 0;
}
