// Hafta 9 Ödev - Görev 2: Kırmızı çember içeren trafik işaretlerinin tespiti
//
// Veri: https://www.kaggle.com/datasets/tabishalam0/traffic-signs-dataset-germany-uk-usa
//       (16 sınıf x 3 ülke, 2613 resim, CC BY 4.0)
// Yöntem:
//   1. Farklı renk uzaylarıyla kırmızı maske: HSV (iki ton aralığı), CIE Lab (a*), YCrCb (Cr).
//      Bir piksel en az iki uzayda kırmızıysa kırmızıdır (çoğunluk oyu).
//   2. Hough çember dönüşümü (cv::HoughCircles) hem gri görüntüde hem kırmızı maskede.
//   3. Aday çember doğrulama: çeperde kırmızı oranı, açısal kapsama, dışarıda kırmızı olmaması.
//
// Kullanım:
//   ./gorev_2/gorev_2 <goruntu|klasor> [cikti_klasoru] [--goster] [--etiket etiketler.csv] [--gorsel-yok]
//   --etiket     : "dosya,kirmizi_cember" CSV'si (dosya yolu klasöre göre); kesinlik/duyarlılık ölçülür
//   --gorsel-yok : her resim için işaretli çıktı yazılmaz (sadece özet, rapor ve örnek paneller)
// Örnek (Hafta9_Odev klasöründen):
//   ./gorev_2/gorev_2 veri/trafik/dataset sonuclar --etiket veri/elle_etiketler.csv --gorsel-yok
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <map>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

const double KIRMIZI_HALKA_ORANI = 0.35;
const double HALKA_KALINLIK_ORANI = 0.25;
const double MIN_ACISAL_KAPSAMA = 0.80;
const double MAX_DIS_KIRMIZI = 0.30;
const int ISLEM_BOYUTU = 400;
const double MIN_ELIPS_ORANI = 0.45;   // elipsin kısa/uzun ekseni bundan küçükse levha sayılmaz
const double SEKIZGEN_ESIGI = 0.012;   // r(teta) 8. harmonik orani bundan buyukse sekizgen (STOP)

struct Cember {
    int x, y, r;
    double oran;
    cv::RotatedRect elips;   // genişliği 0 değilse levha elips olarak bulundu (perspektif / sıkıştırılmış resim)
};

cv::Mat kirmiziMaske(const cv::Mat& bgr) {
    cv::Mat hsv, lab, ycrcb;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(bgr, ycrcb, cv::COLOR_BGR2YCrCb);

    cv::Mat mHsv1, mHsv2, mHsv, mLab, mYcc;
    cv::inRange(hsv, cv::Scalar(0, 70, 50), cv::Scalar(10, 255, 255), mHsv1);
    cv::inRange(hsv, cv::Scalar(160, 70, 50), cv::Scalar(180, 255, 255), mHsv2);
    cv::bitwise_or(mHsv1, mHsv2, mHsv);

    std::vector<cv::Mat> labKanal, yccKanal;
    cv::split(lab, labKanal);
    cv::split(ycrcb, yccKanal);
    cv::inRange(labKanal[1], 150, 255, mLab);
    cv::inRange(yccKanal[1], 155, 255, mYcc);

    cv::Mat oy = (mHsv / 255) + (mLab / 255) + (mYcc / 255);
    cv::Mat maske = (oy >= 2);

    cv::Mat cekirdek = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(maske, maske, cv::MORPH_OPEN, cekirdek);
    cv::morphologyEx(maske, maske, cv::MORPH_CLOSE, cekirdek, cv::Point(-1, -1), 2);
    return maske;
}

std::vector<cv::Vec3i> houghAdaylari(const cv::Mat& gri, const cv::Mat& kirmizi, int minR, int maxR) {
    std::vector<cv::Vec3i> adaylar;
    cv::Mat griBulanik, kirmiziBulanik;
    cv::medianBlur(gri, griBulanik, 5);
    cv::GaussianBlur(kirmizi, kirmiziBulanik, cv::Size(9, 9), 2);

    struct Girdi { cv::Mat goruntu; double p1, p2; };
    std::vector<Girdi> girdiler = {{griBulanik, 100, 30}, {kirmiziBulanik, 100, 20}};

    for (const auto& g : girdiler) {
        std::vector<cv::Vec3f> c;
        cv::HoughCircles(g.goruntu, c, cv::HOUGH_GRADIENT, 1.2,
                         std::max(10, minR * 2), g.p1, g.p2, minR, maxR);
        for (const auto& v : c)
            adaylar.emplace_back(cvRound(v[0]), cvRound(v[1]), cvRound(v[2]));
    }
    return adaylar;
}

double halkaKirmiziOrani(const cv::Mat& kirmizi, int x, int y, int r) {
    cv::Mat halka = cv::Mat::zeros(kirmizi.size(), CV_8UC1);
    int kalinlik = std::max(2, static_cast<int>(r * HALKA_KALINLIK_ORANI));
    cv::circle(halka, cv::Point(x, y), r, 255, kalinlik);
    int toplam = cv::countNonZero(halka);
    if (toplam == 0) return 0.0;
    cv::Mat kesisim;
    cv::bitwise_and(halka, kirmizi, kesisim);
    return static_cast<double>(cv::countNonZero(kesisim)) / toplam;
}

double acisalKapsama(const cv::Mat& kirmizi, int x, int y, int r, int dilim = 36) {
    int dolu = 0;
    for (int i = 0; i < dilim; ++i) {
        double aci = 2.0 * CV_PI * i / dilim;
        for (double oran : {0.8, 0.9, 1.0}) {
            int px = static_cast<int>(x + r * oran * std::cos(aci));
            int py = static_cast<int>(y + r * oran * std::sin(aci));
            if (px >= 0 && px < kirmizi.cols && py >= 0 && py < kirmizi.rows &&
                kirmizi.at<uchar>(py, px)) {
                ++dolu;
                break;
            }
        }
    }
    return static_cast<double>(dolu) / dilim;
}

double disHalkaOrani(const cv::Mat& kirmizi, int x, int y, int r) {
    cv::Mat halka = cv::Mat::zeros(kirmizi.size(), CV_8UC1);
    cv::circle(halka, cv::Point(x, y), static_cast<int>(r * 1.25), 255, -1);
    cv::circle(halka, cv::Point(x, y), static_cast<int>(r * 1.1), 0, -1);
    int toplam = cv::countNonZero(halka);
    if (toplam == 0) return 0.0;
    cv::Mat kesisim;
    cv::bitwise_and(halka, kirmizi, kesisim);
    return static_cast<double>(cv::countNonZero(kesisim)) / toplam;
}

std::vector<Cember> cakisanlariEle(std::vector<Cember> cemberler) {
    std::sort(cemberler.begin(), cemberler.end(),
              [](const Cember& a, const Cember& b) { return a.r > b.r; });
    std::vector<Cember> secilen;
    for (const auto& c : cemberler) {
        bool ayri = true;
        for (const auto& s : secilen) {
            if (std::hypot(c.x - s.x, c.y - s.y) + c.r <= s.r * 1.1) {
                ayri = false;
                break;
            }
        }
        if (ayri) secilen.push_back(c);
    }
    return secilen;
}

// Sekizgen (STOP levhası) mi? Konturun merkezden uzaklığı açının fonksiyonu olarak r(θ) 128 açıda
// örneklenir. Çemberde r(θ) sabittir. Sekizgende her 45 derecede bir köşe olduğu için r(θ)
// periyodiktir: 0.924 R ile R arasında 8 kez salınır. Bu salınım r(θ)'nın Fourier dönüşümünde
// 8. harmonikte bir tepe verir. Skor = |F[8]| / F[0] (sekizgende ~0.02-0.03, çemberde ~0).
static double sekizgenSkoru(const std::vector<cv::Point>& kontur) {
    if (kontur.size() < 40) return 0;
    cv::Moments mo = cv::moments(kontur);
    if (mo.m00 <= 0) return 0;
    cv::Point2d m(mo.m10 / mo.m00, mo.m01 / mo.m00);
    const int N = 128;
    std::vector<double> r(N, 0.0);
    for (const auto& p : kontur) {   // her açı dilimindeki en uzak nokta
        double a = std::atan2(p.y - m.y, p.x - m.x);
        int k = static_cast<int>((a + CV_PI) / (2 * CV_PI) * N) % N;
        r[k] = std::max(r[k], std::hypot(p.x - m.x, p.y - m.y));
    }
    for (int k = 0; k < N; ++k)   // boş dilimleri komşuyla doldur
        if (r[k] == 0) r[k] = r[(k + N - 1) % N];
    double re = 0, im = 0, f0 = 0;
    for (int k = 0; k < N; ++k) {
        f0 += r[k];
        re += r[k] * std::cos(2 * CV_PI * 8 * k / N);
        im -= r[k] * std::sin(2 * CV_PI * 8 * k / N);
    }
    return f0 > 0 ? std::hypot(re, im) / f0 : 0;
}

static bool sekizgenMi(const std::vector<cv::Point>& kontur) { return sekizgenSkoru(kontur) > SEKIZGEN_ESIGI; }

// Elips adayları: perspektif ya da en-boy oranı bozulmuş resimlerde levha elips görünür ve
// Hough çember bulamaz. Her kırmızı bölgeye elips uydurulur (cv::fitEllipse), bölge bu elips
// daire olacak şekilde döndürülüp ölçeklenir ve Hough çember dönüşümü bu düzeltilmiş parçada
// çalıştırılır. Doğrulama da (halka oranı, açısal kapsama, dış halka) düzeltilmiş parçada yapılır.
static std::vector<Cember> elipsAdaylari(const cv::Mat& kirmizi, int minR) {
    std::vector<Cember> sonuc;
    std::vector<std::vector<cv::Point>> konturlar;
    cv::findContours(kirmizi.clone(), konturlar, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    const int PR = 56, PB = 160;   // düzeltilmiş parçada yarıçap ve parça boyutu
    for (const auto& c : konturlar) {
        if (c.size() < 20 || cv::contourArea(c) < 0.25 * CV_PI * minR * minR) continue;
        cv::RotatedRect e = cv::fitEllipse(c);
        double buyuk = std::max(e.size.width, e.size.height) / 2, kucuk = std::min(e.size.width, e.size.height) / 2;
        if (buyuk < minR || kucuk / buyuk < MIN_ELIPS_ORANI) continue;
        // Elips eksenlerini daireye çeviren afin dönüşüm: döndür, kısa ekseni uzat, PR yarıçapa ölçekle
        double aci = e.angle * CV_PI / 180;
        cv::Matx22d R(std::cos(aci), std::sin(aci), -std::sin(aci), std::cos(aci));   // elips eksenlerine döndür
        cv::Matx22d S(PR / (e.size.width / 2), 0, 0, PR / (e.size.height / 2));
        cv::Matx22d A = S * R;
        cv::Matx23d M(A(0, 0), A(0, 1), 0, A(1, 0), A(1, 1), 0);
        cv::Vec2d m = A * cv::Vec2d(e.center.x, e.center.y);
        M(0, 2) = PB / 2.0 - m[0];
        M(1, 2) = PB / 2.0 - m[1];
        cv::Mat parca;
        cv::warpAffine(kirmizi, parca, cv::Mat(M), {PB, PB}, cv::INTER_NEAREST);
        // Düzeltilmiş parçada Hough çember dönüşümü
        cv::Mat bulanik;
        cv::GaussianBlur(parca, bulanik, {9, 9}, 2);
        std::vector<cv::Vec3f> hc;
        cv::HoughCircles(bulanik, hc, cv::HOUGH_GRADIENT, 1, PB, 100, 15, cvRound(PR * 0.6), cvRound(PR * 1.15));
        if (hc.empty()) continue;
        cv::Vec3f h = hc[0];
        if (std::hypot(h[0] - PB / 2.0, h[1] - PB / 2.0) > 0.25 * PR) continue;
        // Yarıçap: halkadaki kırmızı oranı en yüksek olan (çember iç ya da dış kenara oturmuş olabilir)
        int x = cvRound(h[0]), y = cvRound(h[1]), r = cvRound(h[2]);
        double oran = halkaKirmiziOrani(parca, x, y, r);
        for (double k = 0.75; k <= 1.151; k += 0.05) {
            int rr = cvRound(h[2] * k);
            double o = halkaKirmiziOrani(parca, x, y, rr);
            if (o > oran) oran = o, r = rr;
        }
        // Dış kontrol, uydurulan elipsin kendisine göre (düzeltilmiş parçada yarıçap PR) yapılır:
        // Hough çemberi halkanın iç kenarına oturmuş olsa bile levhanın dışı kırmızı olmamalıdır.
        if (oran < KIRMIZI_HALKA_ORANI || acisalKapsama(parca, x, y, r) < MIN_ACISAL_KAPSAMA ||
            disHalkaOrani(parca, PB / 2, PB / 2, PR) > MAX_DIS_KIRMIZI)
            continue;
        // Sekizgen (STOP) kontrolü düzeltilmiş parçadaki dış konturda
        std::vector<std::vector<cv::Point>> pk;
        cv::findContours(parca.clone(), pk, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
        if (!pk.empty()) {
            auto en = std::max_element(pk.begin(), pk.end(), [](const auto& a, const auto& b) {
                return cv::contourArea(a) < cv::contourArea(b);
            });
            if (sekizgenMi(*en)) continue;
        }
        sonuc.push_back({cvRound(e.center.x), cvRound(e.center.y), cvRound(buyuk), oran, e});
    }
    return sonuc;
}

// Hough adayı için: adayın merkezini içeren kırmızı konturu bulup sekizgen mi diye bakar
static bool adaySekizgenMi(const cv::Mat& kirmizi, int x, int y, int r) {
    std::vector<std::vector<cv::Point>> konturlar;
    cv::findContours(kirmizi.clone(), konturlar, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    for (const auto& c : konturlar) {
        cv::Rect b = cv::boundingRect(c);
        if (b.contains({x, y}) && std::abs(std::max(b.width, b.height) / 2.0 - r) < 0.35 * r) return sekizgenMi(c);
    }
    return false;
}

std::vector<Cember> tespitEt(const cv::Mat& bgr, cv::Mat& kirmiziBuyuk) {
    double olcek = static_cast<double>(ISLEM_BOYUTU) / std::max(bgr.rows, bgr.cols);
    cv::Mat kucuk;
    cv::resize(bgr, kucuk, cv::Size(), olcek, olcek);

    cv::Mat gri;
    cv::cvtColor(kucuk, gri, cv::COLOR_BGR2GRAY);
    cv::Mat kirmizi = kirmiziMaske(kucuk);

    int kisa = std::min(kucuk.rows, kucuk.cols);
    int minR = std::max(8, static_cast<int>(kisa * 0.05));
    int maxR = static_cast<int>(kisa * 0.55);

    std::vector<Cember> sonuc;
    for (const auto& a : houghAdaylari(gri, kirmizi, minR, maxR)) {
        int x = a[0], y = a[1], r = a[2];
        double oran = halkaKirmiziOrani(kirmizi, x, y, r);
        if (oran >= KIRMIZI_HALKA_ORANI &&
            acisalKapsama(kirmizi, x, y, r) >= MIN_ACISAL_KAPSAMA &&
            disHalkaOrani(kirmizi, x, y, r) <= MAX_DIS_KIRMIZI && !adaySekizgenMi(kirmizi, x, y, r)) {
            sonuc.push_back({x, y, r, oran, {}});
        }
    }
    for (const auto& e : elipsAdaylari(kirmizi, minR)) sonuc.push_back(e);
    sonuc = cakisanlariEle(sonuc);

    for (auto& c : sonuc) {
        c.x = static_cast<int>(c.x / olcek);
        c.y = static_cast<int>(c.y / olcek);
        c.r = static_cast<int>(c.r / olcek);
        if (c.elips.size.width > 0) {
            c.elips.center /= olcek;
            c.elips.size.width /= olcek;
            c.elips.size.height /= olcek;
        }
    }
    cv::resize(kirmizi, kirmiziBuyuk, bgr.size(), 0, 0, cv::INTER_NEAREST);
    return sonuc;
}

cv::Mat ciz(const cv::Mat& bgr, const std::vector<Cember>& cemberler) {
    cv::Mat cikti = bgr.clone();
    int kalin = std::max(2, std::max(bgr.rows, bgr.cols) / 200);
    for (const auto& c : cemberler) {
        if (c.elips.size.width > 0)
            cv::ellipse(cikti, c.elips, cv::Scalar(0, 255, 0), kalin);
        else
            cv::circle(cikti, cv::Point(c.x, c.y), c.r, cv::Scalar(0, 255, 0), kalin);
        cv::circle(cikti, cv::Point(c.x, c.y), 2, cv::Scalar(255, 0, 0), kalin);
        char yazi[64];
        std::snprintf(yazi, sizeof(yazi), "kirmizi cember %.2f", c.oran);
        cv::putText(cikti, yazi, cv::Point(std::max(0, c.x - c.r), std::max(15, c.y - c.r - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
    }
    bool var = !cemberler.empty();
    cv::putText(cikti, var ? "KIRMIZI CEMBERLI ISARET" : "kirmizi cember yok", cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, var ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 2);
    return cikti;
}

std::vector<fs::path> goruntuleriBul(const fs::path& yol) {
    static const std::set<std::string> uzantilar = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp"};
    std::vector<fs::path> dosyalar;
    if (fs::is_regular_file(yol)) {
        dosyalar.push_back(yol);
        return dosyalar;
    }
    if (!fs::is_directory(yol)) return dosyalar;
    for (const auto& e : fs::recursive_directory_iterator(yol)) {
        if (!e.is_regular_file()) continue;
        std::string uz = e.path().extension().string();
        std::transform(uz.begin(), uz.end(), uz.begin(), ::tolower);
        if (uzantilar.count(uz)) dosyalar.push_back(e.path());
    }
    std::sort(dosyalar.begin(), dosyalar.end());
    return dosyalar;
}

// Örnek paneli: en fazla 'adet' resim, her biri 200 px kutuda, tespit çizilmiş
static cv::Mat ornekPaneli(const std::vector<std::pair<fs::path, std::vector<Cember>>>& v, const std::string& baslik,
                           size_t adet = 12) {
    std::vector<cv::Mat> kutular;
    for (size_t i = 0; i < v.size() && i < adet; ++i) {
        cv::Mat img = cv::imread(v[i].first.string());
        cv::Mat c = ciz(img, v[i].second), k;
        double o = 200.0 / std::max(c.rows, c.cols);
        cv::resize(c, k, {}, o, o, cv::INTER_AREA);
        cv::Mat h(226, 206, CV_8UC3, cv::Scalar(255, 255, 255));
        k.copyTo(h(cv::Rect((206 - k.cols) / 2, 24, k.cols, k.rows)));
        std::string ad = v[i].first.parent_path().parent_path().filename().string() + "/" +
                         v[i].first.parent_path().filename().string().substr(0, 7);
        cv::putText(h, ad, {3, 16}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {0, 0, 0}, 1, cv::LINE_AA);
        kutular.push_back(h);
    }
    if (kutular.empty()) return {};
    while (kutular.size() % 6) kutular.push_back(cv::Mat(226, 206, CV_8UC3, cv::Scalar(255, 255, 255)));
    std::vector<cv::Mat> satirlar;
    for (size_t i = 0; i < kutular.size(); i += 6) {
        cv::Mat h;
        cv::hconcat(std::vector<cv::Mat>(kutular.begin() + i, kutular.begin() + i + 6), h);
        satirlar.push_back(h);
    }
    cv::Mat p;
    cv::vconcat(satirlar, p);
    cv::copyMakeBorder(p, p, 30, 0, 0, 0, cv::BORDER_CONSTANT, {255, 255, 255});
    cv::putText(p, baslik, {6, 21}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 0}, 1, cv::LINE_AA);
    return p;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Kullanim: " << argv[0]
                  << " <goruntu|klasor> [cikti_klasoru] [--goster] [--etiket etiketler.csv] [--gorsel-yok]" << std::endl;
        return -1;
    }

    fs::path girdi = argv[1];
    std::string ciktiKlasor, etiketDosyasi;
    bool goster = false, gorselYok = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--goster") goster = true;
        else if (a == "--gorsel-yok") gorselYok = true;
        else if (a == "--etiket" && i + 1 < argc) etiketDosyasi = argv[++i];
        else ciktiKlasor = a;
    }
    // Elle etiketler: göreli yol -> 0/1
    std::map<std::string, int> etiket;
    if (!etiketDosyasi.empty()) {
        std::ifstream f(etiketDosyasi);
        std::string satir;
        std::getline(f, satir);
        while (std::getline(f, satir)) {
            auto v = satir.rfind(',');
            if (v != std::string::npos) etiket[satir.substr(0, v)] = std::stoi(satir.substr(v + 1));
        }
    }

    auto dosyalar = goruntuleriBul(girdi);
    if (dosyalar.empty()) {
        std::cerr << "Goruntu bulunamadi: " << girdi << std::endl;
        return -1;
    }
    if (!ciktiKlasor.empty()) fs::create_directories(ciktiKlasor);

    std::ofstream csv;
    if (!ciktiKlasor.empty()) {
        csv.open(fs::path(ciktiKlasor) / "g2_ozet.csv");
        csv << "dosya,cember_sayisi,kirmizi_cemberli_mi\n";
    }

    int toplam = 0, pozitif = 0;
    std::map<std::string, std::pair<int, int>> grup;   // "sinif/ulke" -> (tespit, toplam)
    std::vector<std::pair<fs::path, std::vector<Cember>>> dp, yp, kac;
    int TP = 0, FP = 0, FN = 0, TN = 0;
    double toplamMs = 0;
    for (size_t i = 0; i < dosyalar.size(); ++i) {
        cv::Mat bgr = cv::imread(dosyalar[i].string());
        if (bgr.empty()) continue;

        cv::Mat maske;
        auto t0 = std::chrono::steady_clock::now();
        auto cemberler = tespitEt(bgr, maske);
        toplamMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::string goreli = dosyalar[i].lexically_relative(fs::is_directory(girdi) ? girdi : girdi.parent_path()).generic_string();
        std::string g = dosyalar[i].parent_path().parent_path().filename().string() + "/" +
                        dosyalar[i].parent_path().filename().string();
        grup[g].first += !cemberler.empty();
        grup[g].second += 1;
        if (etiket.count(goreli)) {
            bool e = etiket[goreli], t = !cemberler.empty();
            if (e && t) ++TP, dp.push_back({dosyalar[i], cemberler});
            if (!e && t) ++FP, yp.push_back({dosyalar[i], cemberler});
            if (e && !t) ++FN, kac.push_back({dosyalar[i], cemberler});
            if (!e && !t) ++TN;
        }
        ++toplam;
        if (!cemberler.empty()) ++pozitif;
        std::cout << "[" << i + 1 << "/" << dosyalar.size() << "] " << dosyalar[i].filename().string()
                  << ": " << cemberler.size() << " kirmizi cember" << std::endl;

        cv::Mat cikti = ciz(bgr, cemberler);
        if (!ciktiKlasor.empty() && !gorselYok) {
            std::string ad = dosyalar[i].parent_path().filename().string() + "_" +
                             dosyalar[i].stem().string() + ".jpg";
            cv::imwrite((fs::path(ciktiKlasor) / ad).string(), cikti);
        }
        if (csv.is_open()) csv << goreli << "," << cemberler.size() << "," << (cemberler.empty() ? 0 : 1) << "\n";
        if (goster) {
            cv::imshow("Sonuc", cikti);
            cv::imshow("Kirmizi Maske", maske);
            int tus = cv::waitKey(0) & 0xFF;
            if (tus == 'q' || tus == 27) break;
        }
    }

    std::cout << "\nToplam " << toplam << " goruntu, " << pozitif
              << " tanesinde kirmizi cember bulundu." << std::endl;
    cv::destroyAllWindows();
    if (ciktiKlasor.empty()) return 0;

    // ---------------- Rapor ----------------
    std::ofstream r(fs::path(ciktiKlasor) / "g2_rapor.txt");
    auto yaz = [&](const std::string& t) {
        std::cout << t << "\n";
        r << t << "\n";
    };
    char b[512];
    yaz("Hafta 9 Odev - Gorev 2: kirmizi cember iceren trafik isaretleri");
    yaz("============================================================");
    std::snprintf(b, sizeof(b), "Islenen resim: %d, kirmizi cember bulunan: %d (%%%.1f), resim basina %.1f ms", toplam,
                  pozitif, 100.0 * pozitif / std::max(1, toplam), toplamMs / std::max(1, toplam));
    yaz(b);
    if (TP + FP + FN + TN > 0) {
        double p = TP + FP ? double(TP) / (TP + FP) : 0, rc = TP + FN ? double(TP) / (TP + FN) : 0;
        yaz("");
        std::snprintf(b, sizeof(b), "Elle etiketlenmis %d resim (rastgele secildi; %d tanesinde kirmizi cemberli isaret var):",
                      TP + FP + FN + TN, TP + FN);
        yaz(b);
        std::snprintf(b, sizeof(b), "  dogru pozitif %d, yanlis pozitif %d, kacirilan %d, dogru negatif %d", TP, FP, FN, TN);
        yaz(b);
        std::snprintf(b, sizeof(b), "  kesinlik %%%.1f, duyarlilik %%%.1f, F1 %%%.1f, dogruluk %%%.1f", 100 * p, 100 * rc,
                      p + rc > 0 ? 200 * p * rc / (p + rc) : 0, 100.0 * (TP + TN) / (TP + FP + FN + TN));
        yaz(b);
    }
    yaz("");
    yaz("Sinif ve ulke bazinda kirmizi cember bulunan resimlerin orani (veri seti internetten toplanmis;");
    yaz("klasor etiketi her zaman resmin icerigiyle ortusmuyor, oranlar bu yuzden yaklasiktir):");
    std::map<std::string, std::map<std::string, std::pair<int, int>>> tablo;
    for (const auto& [k, v] : grup) {
        auto s = k.find('/');
        tablo[k.substr(0, s)][k.substr(s + 1)] = v;
    }
    std::snprintf(b, sizeof(b), "  %-22s %12s %16s %15s", "sinif", "Germany", "United_Kingdom", "United_States");
    yaz(b);
    for (const auto& [sinif, ulkeler] : tablo) {
        std::string satir = std::string("  ") + sinif;
        satir.resize(24, ' ');
        for (const std::string u : {"Germany", "United_Kingdom", "United_States"}) {
            auto it = ulkeler.find(u);
            if (it == ulkeler.end()) {
                std::snprintf(b, sizeof(b), " %15s", "-");
            } else {
                std::snprintf(b, sizeof(b), " %8.0f%% (%3d)", 100.0 * it->second.first / it->second.second, it->second.second);
            }
            satir += b;
        }
        yaz(satir);
    }
    if (!dp.empty()) cv::imwrite((fs::path(ciktiKlasor) / "g2_dogru_tespitler.png").string(),
                                 ornekPaneli(dp, "Dogru tespitler (elle etiket: kirmizi cember var, program buldu)"));
    if (!yp.empty()) cv::imwrite((fs::path(ciktiKlasor) / "g2_yanlis_alarmlar.png").string(),
                                 ornekPaneli(yp, "Yanlis alarmlar (kirmizi cember yok, program buldu)"));
    if (!kac.empty()) cv::imwrite((fs::path(ciktiKlasor) / "g2_kacirilanlar.png").string(),
                                  ornekPaneli(kac, "Kacirilanlar (kirmizi cember var, program bulamadi)"));
    yaz("");
    yaz("Ciktilar: g2_rapor.txt, g2_ozet.csv (her resim icin sonuc), g2_dogru_tespitler.png, g2_yanlis_alarmlar.png,");
    yaz("          g2_kacirilanlar.png");
    return 0;
}
