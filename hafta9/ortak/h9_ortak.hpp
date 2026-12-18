#pragma once
// Hafta 9 - Renkli görüntüler: ortak yardımcılar.
//   - argüman, okuma, rapor (ekran + dosya), süre ölçümü
//   - doğrulama ölçütleri: ortalama mutlak hata (MAE), en büyük fark, PSNR
//   - görselleştirme: başlık, panel, çubuk grafik
// Hafta 13'teki ortak koddan alınıp sadeleştirildi.

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace h9 {

using Vektor = std::vector<double>;
const double PI = 3.14159265358979323846;

// ===========================================================================
// 1. Genel yardımcılar
// ===========================================================================
inline std::string argVeya(int argc, char** argv, int i, const std::string& varsayilan) {
    return argc > i ? std::string(argv[i]) : varsayilan;
}

inline std::string fmt(const char* bicim, ...) {
    char tampon[4096];
    va_list a;
    va_start(a, bicim);
    std::vsnprintf(tampon, sizeof(tampon), bicim, a);
    va_end(a);
    return tampon;
}

inline cv::Mat oku(const std::string& yol) {
    cv::Mat m = cv::imread(yol, cv::IMREAD_COLOR);
    if (m.empty()) {
        std::cerr << "Okunamadi: " << yol << "\n"
                  << "Program hafta9 klasorunden calistirilmali (ornek: ./gorev_2/gorev_2).\n";
        std::exit(1);
    }
    return m;
}

inline cv::Mat griYap(const cv::Mat& bgr) {
    if (bgr.channels() == 1) return bgr;
    cv::Mat g;
    cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
    return g;
}

inline void klasorHazirla(const std::string& klasor) { std::filesystem::create_directories(klasor); }

// Hem ekrana hem dosyaya yazılan rapor
class Rapor {
public:
    void satir(const std::string& s = "") {
        std::cout << s << "\n";
        ss_ << s << "\n";
    }
    void kaydet(const std::string& yol) const {
        std::ofstream f(yol);
        f << ss_.str();
    }

private:
    std::ostringstream ss_;
};

class Sure {
public:
    Sure() : t0_(std::chrono::steady_clock::now()) {}
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
    }

private:
    std::chrono::steady_clock::time_point t0_;
};

// Bir işlemi tekrar tekrar çalıştırıp en kısa süreyi (ms) döndürür.
// Tek ölçüm işletim sistemi gürültüsünden etkilendiği için en küçük değer alınır.
template <class F>
double enKisaSure(F f, int tekrar = 20) {
    double en = 1e18;
    for (int i = 0; i < tekrar; ++i) {
        Sure t;
        f();
        en = std::min(en, t.ms());
    }
    return en;
}

// Vektörü tek satır CSV olarak yazar (başlık satırı: indeksler veya verilen adlar)
inline void csvYaz(const std::string& yol, const Vektor& v, const std::vector<std::string>& adlar = {}) {
    std::ofstream f(yol);
    for (size_t i = 0; i < v.size(); ++i) f << (i ? "," : "") << (adlar.size() == v.size() ? adlar[i] : fmt("v%zu", i));
    f << "\n";
    f.precision(9);
    for (size_t i = 0; i < v.size(); ++i) f << (i ? "," : "") << v[i];
    f << "\n";
}

inline double toplam(const Vektor& v) { return std::accumulate(v.begin(), v.end(), 0.0); }

inline double enBuyukFark(const Vektor& a, const Vektor& b) {
    if (a.size() != b.size()) return 1e18;
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

inline Vektor matVektor(const cv::Mat& m) {
    cv::Mat d;
    m.reshape(1, 1).convertTo(d, CV_64F);
    return Vektor(d.begin<double>(), d.end<double>());
}

inline cv::Mat vektorMat(const Vektor& v) {
    cv::Mat m(1, static_cast<int>(v.size()), CV_32F);
    for (size_t i = 0; i < v.size(); ++i) m.at<float>(0, static_cast<int>(i)) = static_cast<float>(v[i]);
    return m;
}

// ===========================================================================
// 2. Görselleştirme
// ===========================================================================
inline cv::Mat bgrYap(const cv::Mat& m, int renkHaritasi = -1) {
    cv::Mat u8;
    if (m.depth() == CV_8U)
        u8 = m;
    else
        cv::normalize(m, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::Mat bgr;
    if (u8.channels() == 3)
        bgr = u8.clone();
    else if (renkHaritasi >= 0)
        cv::applyColorMap(u8, bgr, renkHaritasi);
    else
        cv::cvtColor(u8, bgr, cv::COLOR_GRAY2BGR);
    return bgr;
}

// Görüntünün üstüne başlık şeridi ekler. OpenCV yazı tipi Türkçe karakter
// çizemediği için görsellerdeki başlıklar ASCII yazılır.
inline cv::Mat baslikEkle(const cv::Mat& img, const std::string& yazi, double olcek = 0.55) {
    cv::Mat bgr = bgrYap(img);
    if (bgr.cols < 360) {
        int k = (360 + bgr.cols - 1) / bgr.cols;
        cv::resize(bgr, bgr, {}, k, k, cv::INTER_NEAREST);
    }
    int h = static_cast<int>(30 * olcek / 0.55);
    cv::Mat cikti(bgr.rows + h, bgr.cols, CV_8UC3, cv::Scalar(255, 255, 255));
    bgr.copyTo(cikti(cv::Rect(0, h, bgr.cols, bgr.rows)));
    cv::putText(cikti, yazi, {6, h - 9}, cv::FONT_HERSHEY_SIMPLEX, olcek, {0, 0, 0}, 1, cv::LINE_AA);
    return cikti;
}

// Görüntüleri hücre boyutuna (en-boy oranını koruyarak) sığdırıp ızgara yapar.
inline cv::Mat panel(const std::vector<cv::Mat>& gorseller, int sutun, int hucreG, int hucreY) {
    int satir = (static_cast<int>(gorseller.size()) + sutun - 1) / sutun;
    cv::Mat p(satir * hucreY, sutun * hucreG, CV_8UC3, cv::Scalar(255, 255, 255));
    for (size_t i = 0; i < gorseller.size(); ++i) {
        cv::Mat g = bgrYap(gorseller[i]);
        double s = std::min(static_cast<double>(hucreG - 8) / g.cols, static_cast<double>(hucreY - 8) / g.rows);
        cv::Mat k;
        cv::resize(g, k, cv::Size(), s, s, s < 1 ? cv::INTER_AREA : cv::INTER_NEAREST);
        int r = static_cast<int>(i) / sutun, c = static_cast<int>(i) % sutun;
        int x = c * hucreG + (hucreG - k.cols) / 2, y = r * hucreY + (hucreY - k.rows) / 2;
        k.copyTo(p(cv::Rect(x, y, k.cols, k.rows)));
    }
    return p;
}

// Gruplu çubuk grafik. seriler[s][k]: s. serinin k. kategorideki değeri.
inline cv::Mat cubukGrafik(const std::vector<std::string>& kategoriler, const std::vector<Vektor>& seriler,
                           const std::vector<std::string>& seriAdlari, const std::string& baslik, double ymin,
                           double ymax, cv::Size boyut = {900, 420}, bool etiketDik = false,
                           const std::vector<cv::Scalar>& ozelRenk = {}) {
    static const cv::Scalar renkler[] = {{143, 157, 42}, {81, 111, 231}, {39, 174, 96}, {182, 89, 155},
                                         {0, 140, 230}, {120, 120, 120}};
    auto renk = [&](size_t s) { return s < ozelRenk.size() ? ozelRenk[s] : renkler[s % 6]; };
    size_t enUzun = 0;
    for (auto& k : kategoriler) enUzun = std::max(enUzun, k.size());
    int sol = 60, sag = 15, ust = seriAdlari.empty() ? 40 : 62;
    int alt = etiketDik ? 16 + 8 * static_cast<int>(enUzun) : 45;   // dik etiketler sığsın
    cv::Mat g(boyut, CV_8UC3, cv::Scalar(255, 255, 255));
    int W = boyut.width - sol - sag, H = boyut.height - ust - alt;
    auto yPix = [&](double v) {
        v = std::clamp(v, ymin, ymax);
        return ust + static_cast<int>(H * (1 - (v - ymin) / (ymax - ymin)));
    };
    for (int i = 0; i <= 4; ++i) {
        double v = ymin + (ymax - ymin) * i / 4;
        int y = yPix(v);
        cv::line(g, {sol, y}, {sol + W, y}, {225, 225, 225}, 1);
        cv::putText(g, fmt("%.3g", v), {4, y + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {60, 60, 60}, 1, cv::LINE_AA);
    }
    int y0 = yPix(std::max(0.0, ymin));
    cv::line(g, {sol, y0}, {sol + W, y0}, {0, 0, 0}, 1);
    size_t K = kategoriler.size(), S = seriler.size();
    double grupG = static_cast<double>(W) / K;
    double cubukG = grupG * 0.8 / S;
    for (size_t k = 0; k < K; ++k) {
        for (size_t s = 0; s < S; ++s) {
            int x1 = sol + static_cast<int>(k * grupG + grupG * 0.1 + s * cubukG);
            int x2 = std::max(x1 + 1, static_cast<int>(x1 + cubukG) - 1);
            int y = yPix(seriler[s][k]);
            cv::rectangle(g, {x1, std::min(y, y0)}, {x2, std::max(y, y0)}, renk(s), cv::FILLED);
        }
        if (!kategoriler[k].empty()) {
            int xm = sol + static_cast<int>((k + 0.5) * grupG);
            if (etiketDik) {
                cv::Mat yazi(20, alt - 5, CV_8UC3, cv::Scalar(255, 255, 255));
                cv::putText(yazi, kategoriler[k], {2, 14}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {0, 0, 0}, 1, cv::LINE_AA);
                cv::rotate(yazi, yazi, cv::ROTATE_90_COUNTERCLOCKWISE);
                int x = std::clamp(xm - 10, 0, g.cols - yazi.cols);
                yazi.copyTo(g(cv::Rect(x, ust + H + 3, yazi.cols, yazi.rows)));
            } else {
                int bl;
                cv::Size ts = cv::getTextSize(kategoriler[k], cv::FONT_HERSHEY_SIMPLEX, 0.38, 1, &bl);
                cv::putText(g, kategoriler[k], {xm - ts.width / 2, ust + H + 16}, cv::FONT_HERSHEY_SIMPLEX, 0.38,
                            {0, 0, 0}, 1, cv::LINE_AA);
            }
        }
    }
    cv::putText(g, baslik, {sol, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 1, cv::LINE_AA);
    int lx = sol;
    for (size_t s = 0; s < seriAdlari.size(); ++s) {
        int ly = 48;
        cv::rectangle(g, {lx, ly - 9}, {lx + 12, ly + 1}, renk(s), cv::FILLED);
        cv::putText(g, seriAdlari[s], {lx + 18, ly}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 0, 0}, 1, cv::LINE_AA);
        int bl;
        lx += 30 + cv::getTextSize(seriAdlari[s], cv::FONT_HERSHEY_SIMPLEX, 0.42, 1, &bl).width;
    }
    return g;
}


// ===========================================================================
// 3. Doğrulama ölçütleri
// ===========================================================================
struct Fark {
    double mae = 0;       // ortalama mutlak hata
    double enBuyuk = 0;   // en büyük mutlak fark
    double esitOran = 0;  // birebir aynı değerlerin oranı (%)
    double psnr = 0;      // dB, aynıysa sonsuz
};

// İki görüntüyü (aynı boyut ve kanal) karşılaştırır.
inline Fark karsilastir(const cv::Mat& a, const cv::Mat& b) {
    CV_Assert(a.size() == b.size() && a.channels() == b.channels());
    cv::Mat fa, fb, d;
    a.convertTo(fa, CV_64F);
    b.convertTo(fb, CV_64F);
    cv::absdiff(fa, fb, d);
    Fark f;
    cv::Scalar s = cv::mean(d);
    for (int k = 0; k < a.channels(); ++k) f.mae += s[k];
    f.mae /= a.channels();
    cv::minMaxLoc(d.reshape(1), nullptr, &f.enBuyuk);
    cv::Mat sifir = d.reshape(1) == 0;
    f.esitOran = 100.0 * cv::countNonZero(sifir) / static_cast<double>(sifir.total());
    f.psnr = cv::PSNR(a, b);
    return f;
}

inline std::string farkYazi(const Fark& f) {
    return fmt("MAE %.4f, en buyuk fark %.0f, birebir ayni %%%.2f, PSNR %s", f.mae, f.enBuyuk, f.esitOran,
               f.psnr >= 361 ? "sonsuz" : fmt("%.2f dB", f.psnr).c_str());
}

inline double medyan(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

}  // namespace h9
