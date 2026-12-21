// Hafta 9 Ödev - Görev 1: Hareketli bölgede (ROI) ten tespiti
//
// 1. Web kamerası (veya video dosyası) OpenCV ile açılır.
// 2. Ardışık karelerin farkı alınır; yeterince piksel hareket ettiyse (MIN_HAREKETLI_PIKSEL)
//    hareketli bölgelerin kutuları ROI olur. Geri kalan kısım arka plandır (soluk gri gösterilir).
// 3. İnsan teni sadece ROI içinde, YCrCb ve HSV kurallarıyla tespit edilip yeşile boyanır.
//
// Kullanım:
//   ./gorev_1/gorev_1                    web kamerası (0)
//   ./gorev_1/gorev_1 1                  başka kamera
//   ./gorev_1/gorev_1 video.mp4          video dosyası
//   Pencereli çalışmada: q / ESC çıkış, s sonucu kaydet.
//
// Pencere açmadan çalıştırıp sonuçları kaydetmek ve ölçmek için:
//   ./gorev_1/gorev_1 veri/test_videosu.avi --kaydet sonuclar --gercek veri/test_videosu
//   --kaydet <klasor>  : örnek kareler, sonuç videosu ve rapor bu klasöre yazılır
//   --gercek <onek>    : <onek>_gercek.csv (gerçek hareket) ve <onek>_ten.yml.gz (gerçek ten maskeleri)
//                        varsa hareket tespiti ve ten tespiti ölçülür (veri/test_videosu_uret.py üretir)
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <filesystem>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

const int FARK_ESIGI = 25;
const int MIN_HAREKETLI_PIKSEL = 1500;
const double MIN_KONTUR_ALANI = 500.0;
const int ROI_PAYI = 20;

const cv::Scalar YCRCB_ALT(0, 133, 77);
const cv::Scalar YCRCB_UST(255, 173, 127);
const cv::Scalar HSV_ALT(0, 30, 60);
const cv::Scalar HSV_UST(25, 180, 255);
const cv::Vec3b TEN_RENGI(0, 255, 0);

cv::Mat onIsle(const cv::Mat& kare) {
    cv::Mat gri;
    cv::cvtColor(kare, gri, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gri, gri, cv::Size(21, 21), 0);
    return gri;
}

cv::Mat hareketMaskesi(const cv::Mat& oncekiGri, const cv::Mat& simdikiGri) {
    cv::Mat fark, maske;
    cv::absdiff(oncekiGri, simdikiGri, fark);
    cv::threshold(fark, maske, FARK_ESIGI, 255, cv::THRESH_BINARY);
    cv::Mat cekirdek = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(maske, maske, cv::MORPH_OPEN, cekirdek, cv::Point(-1, -1), 1);
    cv::dilate(maske, maske, cekirdek, cv::Point(-1, -1), 3);
    return maske;
}

std::vector<cv::Rect> roiKutulari(const cv::Mat& maske) {
    std::vector<std::vector<cv::Point>> konturlar;
    cv::findContours(maske.clone(), konturlar, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> kutular;
    cv::Rect sinir(0, 0, maske.cols, maske.rows);
    for (const auto& c : konturlar) {
        if (cv::contourArea(c) < MIN_KONTUR_ALANI) continue;
        cv::Rect r = cv::boundingRect(c);
        r.x -= ROI_PAYI;
        r.y -= ROI_PAYI;
        r.width += 2 * ROI_PAYI;
        r.height += 2 * ROI_PAYI;
        r &= sinir;
        if (r.area() > 0) kutular.push_back(r);
    }
    return kutular;
}

cv::Mat tenMaskesi(const cv::Mat& bolge) {
    cv::Mat ycrcb, hsv, m1, m2, maske;
    cv::cvtColor(bolge, ycrcb, cv::COLOR_BGR2YCrCb);
    cv::cvtColor(bolge, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(ycrcb, YCRCB_ALT, YCRCB_UST, m1);
    cv::inRange(hsv, HSV_ALT, HSV_UST, m2);
    cv::bitwise_and(m1, m2, maske);
    cv::Mat cekirdek = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(maske, maske, cv::MORPH_OPEN, cekirdek, cv::Point(-1, -1), 2);
    cv::morphologyEx(maske, maske, cv::MORPH_CLOSE, cekirdek, cv::Point(-1, -1), 2);
    cv::GaussianBlur(maske, maske, cv::Size(3, 3), 0);
    return maske;
}

bool kareyiIsle(const cv::Mat& kare, cv::Mat& oncekiGri, cv::Mat& cikti, cv::Mat& hMaske, cv::Mat& genelTen) {
    cv::Mat simdikiGri = onIsle(kare);
    hMaske = hareketMaskesi(oncekiGri, simdikiGri);
    int hareketliPiksel = cv::countNonZero(hMaske);
    bool hareketVar = hareketliPiksel >= MIN_HAREKETLI_PIKSEL;

    cv::Mat gri, arkaPlan;
    cv::cvtColor(kare, gri, cv::COLOR_BGR2GRAY);
    cv::cvtColor(gri, arkaPlan, cv::COLOR_GRAY2BGR);
    arkaPlan.convertTo(cikti, -1, 0.3, 0);
    genelTen = cv::Mat::zeros(kare.size(), CV_8UC1);

    if (hareketVar) {
        for (const cv::Rect& r : roiKutulari(hMaske)) {
            cv::Mat roi = kare(r);
            roi.copyTo(cikti(r));
            cv::Mat tMaske = tenMaskesi(roi);
            cv::Mat genelRoi = genelTen(r);
            cv::bitwise_or(genelRoi, tMaske, genelRoi);

            cv::Mat renkli = cikti(r).clone();
            renkli.setTo(TEN_RENGI, tMaske > 0);
            cv::Mat hedef = cikti(r);
            cv::addWeighted(hedef, 0.4, renkli, 0.6, 0, hedef);
            cv::rectangle(cikti, r, cv::Scalar(0, 0, 255), 2);
            cv::putText(cikti, "ROI", cv::Point(r.x, std::max(15, r.y - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
        }
    }

    std::string durum = "Hareketli piksel: " + std::to_string(hareketliPiksel) +
                        (hareketVar ? "  HAREKET VAR" : "  hareket yok");
    cv::putText(cikti, durum, cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                hareketVar ? cv::Scalar(0, 255, 255) : cv::Scalar(200, 200, 200), 2);
    oncekiGri = simdikiGri;
    return hareketVar;
}

// ---------------------------------------------------------------------------
// Kaydetme ve ölçme (pencere açmadan)
// ---------------------------------------------------------------------------
static std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0, double e = 0) {
    char t[512];
    std::snprintf(t, sizeof(t), f, a, b, c, d, e);
    return t;
}

static cv::Mat etiketli(const cv::Mat& m, const std::string& yazi) {
    cv::Mat b, r;
    if (m.channels() == 1)
        cv::cvtColor(m, b, cv::COLOR_GRAY2BGR);
    else
        b = m.clone();
    cv::resize(b, r, {320, 240});
    cv::copyMakeBorder(r, r, 24, 4, 2, 2, cv::BORDER_CONSTANT, {255, 255, 255});
    cv::putText(r, yazi, {4, 17}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
    return r;
}

static int kaydetVeOlc(cv::VideoCapture& kaynak, const std::string& klasor, const std::string& gercekOnek) {
    std::filesystem::create_directories(klasor);
    // Gerçek değerler (varsa)
    std::map<int, int> gercekHareket;
    cv::FileStorage tenFs;
    if (!gercekOnek.empty()) {
        std::ifstream f(gercekOnek + "_gercek.csv");
        std::string satir;
        std::getline(f, satir);
        while (std::getline(f, satir)) {
            std::stringstream ss(satir);
            std::vector<int> v;
            std::string p;
            while (std::getline(ss, p, ',')) v.push_back(std::stoi(p));
            gercekHareket[v[0]] = v.back();
        }
        tenFs.open(gercekOnek + "_ten.yml.gz", cv::FileStorage::READ);
    }
    const bool olc = !gercekHareket.empty() && tenFs.isOpened();

    cv::Mat kare;
    if (!kaynak.read(kare)) return -1;
    cv::Mat oncekiGri = onIsle(kare);
    cv::VideoWriter yazar(klasor + "/g1_sonuc_video.avi", cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 20,
                          {kare.cols * 2, kare.rows});
    std::vector<int> ornekKareler = {10, 40, 70, 100, 130, 150};
    std::vector<cv::Mat> paneller;

    // Ölçümler
    int k = 0, dogruHareket = 0, hareketliKare = 0, tp = 0, fp = 0, fn = 0;
    long tenGercek = 0, tenDogru = 0, tenTespit = 0, tamKareYanlis = 0, roiYanlis = 0, roiDisiTen = 0;
    int olculenKare = 0;
    cv::Mat cikti, hMaske, tMaske;
    while (kaynak.read(kare)) {
        ++k;
        bool hareket = kareyiIsle(kare, oncekiGri, cikti, hMaske, tMaske);
        cv::Mat yan;
        cv::hconcat(kare, cikti, yan);
        yazar.write(yan);

        // Karşılaştırma: aynı ten kuralı bütün karede uygulansaydı
        cv::Mat tamKare = tenMaskesi(kare);
        if (std::find(ornekKareler.begin(), ornekKareler.end(), k) != ornekKareler.end()) {
            cv::Mat tamGorsel = kare.clone();
            tamGorsel.setTo(cv::Scalar(0, 255, 0), tamKare > 127);
            std::vector<cv::Mat> s = {etiketli(kare, "kare " + std::to_string(k)),
                                      etiketli(hMaske, "hareket maskesi"),
                                      etiketli(tMaske, "ten maskesi (sadece ROI)"),
                                      etiketli(cikti, std::string("sonuc: ") + (hareket ? "hareket var" : "hareket yok")),
                                      etiketli(tamGorsel, "karsilastirma: tum karede ten")};
            cv::Mat h;
            cv::hconcat(s, h);
            paneller.push_back(h);
        }
        if (!olc) continue;
        int g = gercekHareket.count(k) ? gercekHareket[k] : 0;
        dogruHareket += (hareket ? 1 : 0) == g;
        tp += hareket && g;
        fp += hareket && !g;
        fn += !hareket && g;
        cv::Mat gt;
        tenFs["m" + std::to_string(k)] >> gt;
        if (gt.empty()) continue;
        cv::Mat tespit = tMaske > 127, tam = tamKare > 127, gtB = gt > 0;
        // ROI dışında ten olmamalı: ten maskesi sadece ROI'lerde doldurulur
        if (hareket) {
            cv::Mat roiMaske = cv::Mat::zeros(kare.size(), CV_8U);
            for (const cv::Rect& r : roiKutulari(hMaske)) roiMaske(r).setTo(255);
            roiDisiTen += cv::countNonZero(tespit & ~roiMaske);
        }
        if (g) {
            ++hareketliKare;
            ++olculenKare;
            tenGercek += cv::countNonZero(gtB);
            tenTespit += cv::countNonZero(tespit);
            tenDogru += cv::countNonZero(tespit & gtB);
            roiYanlis += cv::countNonZero(tespit & ~gtB);
            tamKareYanlis += cv::countNonZero(tam & ~gtB);
        }
    }
    yazar.release();
    cv::Mat panel;
    cv::vconcat(paneller, panel);
    cv::imwrite(klasor + "/g1_ornek_kareler.png", panel);

    std::ofstream rapor(klasor + "/g1_rapor.txt");
    auto yaz = [&](const std::string& t) {
        std::cout << t << "\n";
        rapor << t << "\n";
    };
    yaz("Hafta 9 Odev - Gorev 1: hareketli ROI icinde ten tespiti");
    yaz("============================================================");
    yaz(fmt("Islenen kare: %.0f (ilk kare sadece onceki kare olarak kullanilir)", k));
    yaz(fmt("Parametreler: fark esigi %.0f, en az hareketli piksel %.0f, en kucuk kontur alani %.0f, ROI payi %.0f px",
            FARK_ESIGI, MIN_HAREKETLI_PIKSEL, MIN_KONTUR_ALANI, ROI_PAYI));
    yaz("Ten kurali: YCrCb (Cr 133-173, Cb 77-127) VE HSV (H 0-25, S 30-180, V 60-255)");
    if (olc) {
        double p = tenTespit ? double(tenDogru) / tenTespit : 0, r = tenGercek ? double(tenDogru) / tenGercek : 0;
        yaz("");
        yaz("Hareket tespiti (gercek: figur kare 21-139 arasinda hareket ediyor):");
        yaz(fmt("  dogru karar: %.0f / %.0f kare (%%%.1f)", dogruHareket, k, 100.0 * dogruHareket / k));
        yaz(fmt("  hareketli kare dogru bulundu: %.0f, yanlis alarm: %.0f, kacirilan: %.0f", tp, fp, fn));
        yaz("");
        yaz(fmt("Ten tespiti (hareketli %.0f karede, gercek ten maskesiyle piksel piksel):", olculenKare));
        yaz(fmt("  kesinlik (tespit edilenin ne kadari gercekten ten): %%%.1f", 100 * p));
        yaz(fmt("  duyarlilik (gercek tenin ne kadari bulundu)      : %%%.1f", 100 * r));
        yaz(fmt("  F1                                                : %%%.1f", p + r > 0 ? 200 * p * r / (p + r) : 0));
        yaz(fmt("  ROI disinda ten olarak isaretlenen piksel         : %.0f (tasarim geregi 0 olmali)", roiDisiTen));
        yaz("");
        yaz("Neden sadece ROI? Ayni ten kurali butun karede uygulansaydi:");
        yaz(fmt("  arka planda (ahsap masa, kahve) yanlis ten pikseli: kare basina %.0f (ROI ile: %.0f)",
                double(tamKareYanlis) / std::max(1, olculenKare), double(roiYanlis) / std::max(1, olculenKare)));
        yaz("  Ahsap ve kahvenin tonlari ten kuralina uyuyor. Hareketli bolgeyle sinirlamak bu yanlislari");
        yaz("  ortadan kaldiriyor: sabit nesneler ROI'ye hic girmiyor.");
    }
    yaz("");
    yaz("Ciktilar: g1_ornek_kareler.png (6 ornek kare: kare, hareket maskesi, ten maskesi, sonuc,");
    yaz("          tum karede ten karsilastirmasi), g1_sonuc_video.avi (sol: kare, sag: sonuc; depoda MP4 kopyasi), g1_rapor.txt");
    return 0;
}

int main(int argc, char** argv) {
    cv::VideoCapture kamera;
    bool videoMu = false;
    std::string kaydetKlasoru, gercekOnek;
    for (int i = 2; i + 1 < argc; ++i) {
        std::string a = argv[i];
        if (a == "--kaydet") kaydetKlasoru = argv[++i];
        else if (a == "--gercek") gercekOnek = argv[++i];
    }
    if (argc > 1) {
        std::string arg = argv[1];
        bool sayiMi = !arg.empty() && arg.find_first_not_of("0123456789") == std::string::npos;
        if (sayiMi) {
            kamera.open(std::stoi(arg));
        } else {
            kamera.open(arg);
            videoMu = true;
        }
    } else {
        kamera.open(0);
    }

    if (!kamera.isOpened()) {
        std::cerr << "Kamera/video acilamadi!" << std::endl;
        return -1;
    }

    if (!kaydetKlasoru.empty()) return kaydetVeOlc(kamera, kaydetKlasoru, gercekOnek);

    cv::Mat kare;
    if (!kamera.read(kare)) {
        std::cerr << "Ilk kare okunamadi!" << std::endl;
        return -1;
    }
    if (!videoMu) cv::flip(kare, kare, 1);
    cv::Mat oncekiGri = onIsle(kare);

    cv::Mat cikti, hMaske, tMaske;
    while (kamera.read(kare)) {
        if (!videoMu) cv::flip(kare, kare, 1);
        kareyiIsle(kare, oncekiGri, cikti, hMaske, tMaske);

        cv::imshow("Orijinal", kare);
        cv::imshow("Hareket Maskesi", hMaske);
        cv::imshow("Ten Maskesi (sadece ROI)", tMaske);
        cv::imshow("Sonuc", cikti);

        int tus = cv::waitKey(1) & 0xFF;
        if (tus == 'q' || tus == 27) break;
        if (tus == 's') {
            std::string ad = "sonuc_" + std::to_string(std::time(nullptr)) + ".png";
            cv::imwrite(ad, cikti);
            std::cout << "Kaydedildi: " << ad << std::endl;
        }
    }

    kamera.release();
    cv::destroyAllWindows();
    return 0;
}
