#pragma once
// Hafta 13 - Öznitelik vektörü oluşturma: ortak kod.
//
// İçerik:
//   1. Genel yardımcılar: argüman, okuma, rapor, süre ölçümü, CSV yazma
//   2. Görselleştirme: başlık, panel, çubuk grafik
//   3. Renk histogramı vektörleri (marjinal BGR, ortak 3B BGR, HSV H-S), elle sayım
//   4. LBP: temel 3x3 (256 kod) ve döndürmeye karşı değişmez uniform (riu2)
//   5. HOG: cv::HOGDescriptor ile birebir aynı sonucu veren kendi gerçeklememiz
//   6. Diğer öznitelikler: renk momentleri ve Hu momentleri (elle)
//   7. Vektör normalizasyonu ve birleştirme
//   8. Yakınlık ölçütleri (aynı imza, fonksiyon pointer ile çağrılır)
//   9. Değerlendirme kümesi: aynı ROI'nin bozulmuş halleri (pozitif) ve
//      başka bölgeler (negatif), AUC ve ayırma oranı
//
// Bütün kodlar C++17 + OpenCV 4. Ek kütüphane gerekmez.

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
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ov {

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
                  << "Program Hafta13 klasorunden calistirilmali (ornek: ./gorev_1/gorev_1).\n";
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
// 3. Renk histogramı vektörleri (elle sayım)
// ===========================================================================
// Bir 0..aralik-1 değerinin hangi seleye düştüğü. cv::calcHist'in düzgün
// (uniform) selelemesiyle aynı: sele = floor(deger * seleSayisi / aralik).
// "deger / (aralik / seleSayisi)" yazılmaz: aralık sele sayısına tam
// bölünmüyorsa (ör. 180 / 16) son seleler kayar.
inline int seleBul(int deger, int seleSayisi, int aralik) { return deger * seleSayisi / aralik; }

// Marjinal BGR histogramı: her kanal ayrı ayrı selelenir, üç histogram
// uç uca eklenir: [B_0..B_{n-1}, G_0..G_{n-1}, R_0..R_{n-1}], boyut 3n.
// L1 normalize: her kanal piksel sayısına bölünür, toplam 3 olur; sonra 3'e
// bölünür, toplam 1 olur. Böylece farklı boyuttaki ROI'ler karşılaştırılabilir.
inline Vektor renkHistMarjinal(const cv::Mat& roi, int sele) {
    CV_Assert(roi.type() == CV_8UC3);
    Vektor h(3 * static_cast<size_t>(sele), 0.0);
    for (int y = 0; y < roi.rows; ++y) {
        const cv::Vec3b* s = roi.ptr<cv::Vec3b>(y);
        for (int x = 0; x < roi.cols; ++x)
            for (int k = 0; k < 3; ++k) h[static_cast<size_t>(k) * sele + seleBul(s[x][k], sele, 256)] += 1;
    }
    double n = 3.0 * roi.total();
    for (auto& v : h) v /= n;
    return h;
}

// Ortak (joint) 3B BGR histogramı: her piksel tek bir (b, g, r) hücresine
// oy verir, boyut n^3. Renklerin birlikte görülmesini korur (marjinal
// histogram korumaz: kırmızı+mavi ile mor aynı marjinalleri verebilir).
inline Vektor renkHist3B(const cv::Mat& roi, int sele) {
    CV_Assert(roi.type() == CV_8UC3);
    Vektor h(static_cast<size_t>(sele) * sele * sele, 0.0);
    for (int y = 0; y < roi.rows; ++y) {
        const cv::Vec3b* s = roi.ptr<cv::Vec3b>(y);
        for (int x = 0; x < roi.cols; ++x) {
            size_t b = seleBul(s[x][0], sele, 256), g = seleBul(s[x][1], sele, 256), r = seleBul(s[x][2], sele, 256);
            h[(b * sele + g) * sele + r] += 1;
        }
    }
    for (auto& v : h) v /= static_cast<double>(roi.total());
    return h;
}

// HSV uzayında H-S (ton-doygunluk) 2B histogramı. V (parlaklık) kanalı
// kullanılmaz, bu yüzden ışık şiddeti değişimine daha dayanıklıdır.
// OpenCV 8 bit HSV: H 0..179, S 0..255.
inline Vektor renkHistHS(const cv::Mat& roi, int hSele, int sSele) {
    CV_Assert(roi.type() == CV_8UC3);
    cv::Mat hsv;
    cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
    Vektor h(static_cast<size_t>(hSele) * sSele, 0.0);
    for (int y = 0; y < hsv.rows; ++y) {
        const cv::Vec3b* s = hsv.ptr<cv::Vec3b>(y);
        for (int x = 0; x < hsv.cols; ++x)
            h[static_cast<size_t>(seleBul(s[x][0], hSele, 180)) * sSele + seleBul(s[x][1], sSele, 256)] += 1;
    }
    for (auto& v : h) v /= static_cast<double>(hsv.total());
    return h;
}

// --- Aynı vektörlerin cv::calcHist ile hesaplanması (doğrulama için) ---
inline Vektor cvRenkHistMarjinal(const cv::Mat& roi, int sele) {
    Vektor v;
    for (int k = 0; k < 3; ++k) {
        cv::Mat h;
        int kanal = k, boyut = sele;
        float aralik[] = {0, 256};
        const float* ar[] = {aralik};
        cv::calcHist(&roi, 1, &kanal, cv::Mat(), h, 1, &boyut, ar, true, false);
        Vektor kv = matVektor(h);
        v.insert(v.end(), kv.begin(), kv.end());
    }
    double n = 3.0 * roi.total();
    for (auto& e : v) e /= n;
    return v;
}

inline Vektor cvRenkHist3B(const cv::Mat& roi, int sele) {
    cv::Mat h;
    int kanallar[] = {0, 1, 2}, boyut[] = {sele, sele, sele};
    float aralik[] = {0, 256};
    const float* ar[] = {aralik, aralik, aralik};
    cv::calcHist(&roi, 1, kanallar, cv::Mat(), h, 3, boyut, ar, true, false);
    // 3B Mat'ın verisi [b][g][r] sırasıyla süreklidir; reshape ile düzleştirilir
    Vektor v(h.ptr<float>(), h.ptr<float>() + h.total());
    for (auto& e : v) e /= static_cast<double>(roi.total());
    return v;
}

inline Vektor cvRenkHistHS(const cv::Mat& roi, int hSele, int sSele) {
    cv::Mat hsv, h;
    cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
    int kanallar[] = {0, 1}, boyut[] = {hSele, sSele};
    float hA[] = {0, 180}, sA[] = {0, 256};
    const float* ar[] = {hA, sA};
    cv::calcHist(&hsv, 1, kanallar, cv::Mat(), h, 2, boyut, ar, true, false);
    Vektor v = matVektor(h);
    for (auto& e : v) e /= static_cast<double>(hsv.total());
    return v;
}

// ===========================================================================
// 4. LBP
// ===========================================================================
// Temel 3x3 LBP. Komşular sol üstten başlayıp saat yönünde: bit 0..7.
//     0 1 2
//     7 c 3
//     6 5 4
// komşu >= merkez ise bit 1. Kod 0..255. Kenarlarda yansıtma (REFLECT_101).
const int KOMSU_DY[8] = {-1, -1, -1, 0, 1, 1, 1, 0};
const int KOMSU_DX[8] = {-1, 0, 1, 1, 1, 0, -1, -1};

inline cv::Mat lbp3x3(const cv::Mat& gri) {
    cv::Mat g;
    cv::copyMakeBorder(gri, g, 1, 1, 1, 1, cv::BORDER_REFLECT_101);
    cv::Mat kod(gri.size(), CV_8U);
    for (int y = 0; y < gri.rows; ++y) {
        uchar* o = kod.ptr<uchar>(y);
        for (int x = 0; x < gri.cols; ++x) {
            uchar c = g.at<uchar>(y + 1, x + 1);
            uchar k = 0;
            for (int b = 0; b < 8; ++b)
                if (g.at<uchar>(y + 1 + KOMSU_DY[b], x + 1 + KOMSU_DX[b]) >= c) k |= static_cast<uchar>(1u << b);
            o[x] = k;
        }
    }
    return kod;
}

// Döndürmeye karşı değişmez uniform LBP (Ojala, Pietikäinen, Mäenpää 2002, "riu2").
// P komşu, R yarıçaplı çember üzerinde, çift doğrusal ara değerle örneklenir:
//   komşu p'nin konumu: (y - R sin(2πp/P), x + R cos(2πp/P))
// 0->1 / 1->0 geçiş sayısı <= 2 ise (uniform desen) kod = 1 olan bit sayısı (0..P),
// değilse P+1. Toplam P+2 kod. Bu tanım scikit-image local_binary_pattern
// (method="uniform") ile aynıdır, dogrulama/ klasöründe karşılaştırılır.
inline cv::Mat lbpUniform(const cv::Mat& gri, int P, double R) {
    cv::Mat g;
    gri.convertTo(g, CV_64F);
    cv::Mat kod(gri.size(), CV_8U);
    std::vector<double> dy(P), dx(P);
    for (int p = 0; p < P; ++p) {
        dy[p] = -R * std::sin(2 * PI * p / P);
        dx[p] = R * std::cos(2 * PI * p / P);
        if (std::abs(dy[p]) < 1e-9) dy[p] = 0;   // 1e-16 gibi sayısal kalıntıları temizle
        if (std::abs(dx[p]) < 1e-9) dx[p] = 0;
    }
    auto ornek = [&](double y, double x) {
        y = std::clamp(y, 0.0, g.rows - 1.0);
        x = std::clamp(x, 0.0, g.cols - 1.0);
        int y0 = static_cast<int>(std::floor(y)), x0 = static_cast<int>(std::floor(x));
        int y1 = std::min(y0 + 1, g.rows - 1), x1 = std::min(x0 + 1, g.cols - 1);
        double fy = y - y0, fx = x - x0;
        return (1 - fy) * ((1 - fx) * g.at<double>(y0, x0) + fx * g.at<double>(y0, x1)) +
               fy * ((1 - fx) * g.at<double>(y1, x0) + fx * g.at<double>(y1, x1));
    };
    std::vector<int> bit(P);
    for (int y = 0; y < g.rows; ++y)
        for (int x = 0; x < g.cols; ++x) {
            double c = g.at<double>(y, x);
            int birler = 0;
            for (int p = 0; p < P; ++p) {
                bit[p] = ornek(y + dy[p], x + dx[p]) - c >= -1e-9 ? 1 : 0;
                birler += bit[p];
            }
            int gecis = 0;
            for (int p = 0; p < P; ++p) gecis += bit[p] != bit[(p + 1) % P];
            kod.at<uchar>(y, x) = static_cast<uchar>(gecis <= 2 ? birler : P + 1);
        }
    return kod;
}

// Kod görüntüsünün (elle sayılmış) normalize histogramı. kodSayisi: 256 veya P+2.
inline Vektor kodHistogrami(const cv::Mat& kod, int kodSayisi) {
    Vektor h(kodSayisi, 0.0);
    for (int y = 0; y < kod.rows; ++y) {
        const uchar* s = kod.ptr<uchar>(y);
        for (int x = 0; x < kod.cols; ++x) h[s[x]] += 1;
    }
    for (auto& v : h) v /= static_cast<double>(kod.total());
    return h;
}

// Uzamsal LBP vektörü (Ahonen 2006): kod görüntüsü izgara x izgara hücreye
// bölünür, her hücrenin histogramı uç uca eklenir. izgara = 1 ise tek
// (global) histogram. Global histogram "nerede" bilgisini kaybeder, ızgara korur.
inline Vektor lbpIzgaraVektoru(const cv::Mat& kod, int kodSayisi, int izgara) {
    Vektor v;
    for (int gy = 0; gy < izgara; ++gy)
        for (int gx = 0; gx < izgara; ++gx) {
            int y0 = gy * kod.rows / izgara, y1 = (gy + 1) * kod.rows / izgara;
            int x0 = gx * kod.cols / izgara, x1 = (gx + 1) * kod.cols / izgara;
            Vektor h = kodHistogrami(kod(cv::Range(y0, y1), cv::Range(x0, x1)), kodSayisi);
            for (auto& e : h) e /= izgara * izgara;   // toplam 1 kalsın
            v.insert(v.end(), h.begin(), h.end());
        }
    return v;
}

// ===========================================================================
// 5. HOG: cv::HOGDescriptor ile birebir uyumlu kendi gerçeklememiz
// ===========================================================================
// Dalal & Triggs (2005) HOG'u, OpenCV'nin (modules/objdetect/src/hog.cpp)
// yaptığı her adımla aynı şekilde hesaplanır. Böylece sonucumuz
// cv::HOGDescriptor::compute çıktısıyla sayısal olarak karşılaştırılabilir.
//   1. Gama düzeltmesi: I' = sqrt(I)
//   2. Gradyan: [-1 0 1] (kenarlarda REFLECT_101), büyüklük ve yön
//   3. Yön selesi: işaretsiz yön (0..180°), 9 sele; oy iki komşu seleye
//      doğrusal paylaştırılır (sele merkezleri 10°, 30°, ...)
//   4. Blok içinde Gauss pencere ağırlığı: sigma = (blokG + blokY) / 8
//   5. Uzamsal ara değer: her piksel bloğun içindeki en yakın 4 hücreye
//      çift doğrusal ağırlıkla oy verir (sadece blok içindeki hücreler)
//   6. Blok normalizasyonu (L2-Hys): v / (|v| + 0.1*boyut), 0.2'de kırp,
//      v / (|v| + 1e-3)
//   7. Sıra: bloklar sütun sütun (önce y), blok içindeki hücreler de sütun
//      sütun, her hücrede 9 sele
struct HogAyar {
    cv::Size pencere{64, 64};   // ROI bu boyuta ölçeklenir
    int hucre = 8;              // hücre kenarı (piksel)
    int blok = 2;               // blok kenarı (hücre)
    int adim = 1;               // blok kayma adımı (hücre)
    int sele = 9;
    bool gama = true;
    // Aynı ayarlarla cv::HOGDescriptor
    cv::HOGDescriptor opencv() const {
        int b = blok * hucre;
        return cv::HOGDescriptor(pencere, {b, b}, {adim * hucre, adim * hucre}, {hucre, hucre}, sele, 1, -1,
                                 cv::HOGDescriptor::L2Hys, 0.2, gama);
    }
    size_t boyut() const {
        size_t bx = (pencere.width - blok * hucre) / (adim * hucre) + 1;
        size_t by = (pencere.height - blok * hucre) / (adim * hucre) + 1;
        return bx * by * blok * blok * sele;
    }
};

struct HogSonuc {
    Vektor vektor;
    cv::Mat buyukluk;          // CV_32F, gama sonrası gradyan büyüklüğü
    std::vector<float> hucre;  // görselleştirme için normalize edilmemiş hücre histogramları [cy][cx][sele]
    int hy = 0, hx = 0;
};

// gri: pencere boyutunda (ROI zaten ölçeklenmiş) CV_8U görüntü
inline HogSonuc hogHesapla(const cv::Mat& gri, const HogAyar& a = {}) {
    CV_Assert(gri.type() == CV_8U && gri.size() == a.pencere);
    HogSonuc s;
    const int H = gri.rows, W = gri.cols;
    // 1. Gama
    cv::Mat f(H, W, CV_32F);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float v = gri.at<uchar>(y, x);
            f.at<float>(y, x) = a.gama ? std::sqrt(v) : v;
        }
    // 2. Gradyan
    cv::Mat dx(H, W, CV_32F), dy(H, W, CV_32F);
    for (int y = 0; y < H; ++y) {
        int ya = cv::borderInterpolate(y - 1, H, cv::BORDER_REFLECT_101);
        int yb = cv::borderInterpolate(y + 1, H, cv::BORDER_REFLECT_101);
        for (int x = 0; x < W; ++x) {
            int xa = cv::borderInterpolate(x - 1, W, cv::BORDER_REFLECT_101);
            int xb = cv::borderInterpolate(x + 1, W, cv::BORDER_REFLECT_101);
            dx.at<float>(y, x) = f.at<float>(y, xb) - f.at<float>(y, xa);
            dy.at<float>(y, x) = f.at<float>(yb, x) - f.at<float>(ya, x);
        }
    }
    cv::Mat aci;
    cv::cartToPolar(dx, dy, s.buyukluk, aci, false);   // radyan, 0..2π
    // 3. Her piksel için iki sele ve ağırlıkları
    const int n = a.sele;
    const float aciOlcek = static_cast<float>(n / PI);
    cv::Mat sele0(H, W, CV_32S), sele1(H, W, CV_32S), oy0(H, W, CV_32F), oy1(H, W, CV_32F);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float m = s.buyukluk.at<float>(y, x);
            float hi = aci.at<float>(y, x) * aciOlcek - 0.5f;
            int h0 = static_cast<int>(std::floor(hi));
            float pay = hi - h0;
            if (h0 < 0)
                h0 += n;
            else if (h0 >= n)
                h0 -= n;
            int h1 = h0 + 1 < n ? h0 + 1 : 0;   // 2π'den sonra yön 180°'de katlanır
            sele0.at<int>(y, x) = h0;
            sele1.at<int>(y, x) = h1;
            oy0.at<float>(y, x) = m * (1 - pay);
            oy1.at<float>(y, x) = m * pay;
        }
    // Görselleştirme için ağırlıksız hücre histogramları
    s.hy = H / a.hucre;
    s.hx = W / a.hucre;
    s.hucre.assign(static_cast<size_t>(s.hy) * s.hx * n, 0.f);
    for (int y = 0; y < s.hy * a.hucre; ++y)
        for (int x = 0; x < s.hx * a.hucre; ++x) {
            size_t taban = (static_cast<size_t>(y / a.hucre) * s.hx + x / a.hucre) * n;
            s.hucre[taban + sele0.at<int>(y, x)] += oy0.at<float>(y, x);
            s.hucre[taban + sele1.at<int>(y, x)] += oy1.at<float>(y, x);
        }
    // 4-5. Blok içi Gauss ağırlığı ve uzamsal çift doğrusal paylaşım
    const int B = a.blok * a.hucre;
    const double sigma = (B + B) / 8.0;
    const double gOlcek = 1.0 / (sigma * sigma * 2);
    const int adimPx = a.adim * a.hucre;
    const int nbx = (W - B) / adimPx + 1, nby = (H - B) / adimPx + 1;
    const size_t blokBoyut = static_cast<size_t>(a.blok) * a.blok * n;
    std::vector<double> blk(blokBoyut);
    for (int bx = 0; bx < nbx; ++bx)       // 7. sütun sütun: önce y
        for (int by = 0; by < nby; ++by) {
            std::fill(blk.begin(), blk.end(), 0.0);
            int ox = bx * adimPx, oy = by * adimPx;
            for (int i = 0; i < B; ++i)
                for (int j = 0; j < B; ++j) {
                    double di = i - B * 0.5, dj = j - B * 0.5;
                    double gw = std::exp(-(di * di + dj * dj) * gOlcek);
                    double cx = (j + 0.5) / a.hucre - 0.5, cy = (i + 0.5) / a.hucre - 0.5;
                    int icx = static_cast<int>(std::floor(cx)), icy = static_cast<int>(std::floor(cy));
                    double fx = cx - icx, fy = cy - icy;
                    int yy = oy + i, xx = ox + j;
                    int h0 = sele0.at<int>(yy, xx), h1 = sele1.at<int>(yy, xx);
                    double o0 = oy0.at<float>(yy, xx), o1 = oy1.at<float>(yy, xx);
                    for (int ky = 0; ky < 2; ++ky)
                        for (int kx = 0; kx < 2; ++kx) {
                            int hcx = icx + kx, hcy = icy + ky;
                            if (hcx < 0 || hcx >= a.blok || hcy < 0 || hcy >= a.blok) continue;
                            double w = gw * (kx ? fx : 1 - fx) * (ky ? fy : 1 - fy);
                            size_t t = (static_cast<size_t>(hcx) * a.blok + hcy) * n;   // hücreler de sütun sütun
                            blk[t + h0] += w * o0;
                            blk[t + h1] += w * o1;
                        }
                }
            // 6. L2-Hys
            double t = 0;
            for (double e : blk) t += e * e;
            double k = 1.0 / (std::sqrt(t) + blokBoyut * 0.1);
            t = 0;
            for (double& e : blk) {
                e = std::min(e * k, 0.2);
                t += e * e;
            }
            k = 1.0 / (std::sqrt(t) + 1e-3);
            for (double& e : blk) e *= k;
            s.vektor.insert(s.vektor.end(), blk.begin(), blk.end());
        }
    return s;
}

// HOG görselleştirmesi: her hücrede sele yönüne dik (kenar yönünde)
// çizgiler, parlaklık = o yöndeki oy miktarı.
inline cv::Mat hogCiz(const HogSonuc& s, int sele = 9, int olcek = 16) {
    cv::Mat img = cv::Mat::zeros(s.hy * olcek, s.hx * olcek, CV_32F);
    float mx = 1e-9f;
    for (float v : s.hucre) mx = std::max(mx, v);
    for (int cy = 0; cy < s.hy; ++cy)
        for (int cx = 0; cx < s.hx; ++cx)
            for (int k = 0; k < sele; ++k) {
                float v = s.hucre[(static_cast<size_t>(cy) * s.hx + cx) * sele + k] / mx;
                double aci = (k + 0.5) * PI / sele + PI / 2;   // gradyana dik = kenar yönü
                double r = olcek * 0.48;
                cv::Point2d m((cx + 0.5) * olcek, (cy + 0.5) * olcek), d(r * std::cos(aci), -r * std::sin(aci));
                cv::line(img, m - d, m + d, cv::Scalar(std::min(1.f, v * 1.5f)), 1, cv::LINE_AA);
            }
    cv::Mat u8;
    img.convertTo(u8, CV_8U, 255);
    return u8;
}

// ===========================================================================
// 6. Diğer öznitelikler: renk momentleri ve Hu momentleri
// ===========================================================================
// Renk momentleri (Stricker & Orengo 1995): her kanalın ortalaması, standart
// sapması ve çarpıklığının küp kökü. 3 kanal x 3 = 9 boyut. Histogramın
// özetidir: çok kısa ama renk dağılımının ilk üç momentini taşır.
// Ortalama ve std 0..1 aralığına getirmek için 255'e bölünür.
inline Vektor renkMomentleri(const cv::Mat& roi) {
    CV_Assert(roi.type() == CV_8UC3);
    Vektor v;
    const double N = static_cast<double>(roi.total());
    for (int k = 0; k < 3; ++k) {
        double t = 0;
        for (int y = 0; y < roi.rows; ++y)
            for (int x = 0; x < roi.cols; ++x) t += roi.at<cv::Vec3b>(y, x)[k];
        double ort = t / N, m2 = 0, m3 = 0;
        for (int y = 0; y < roi.rows; ++y)
            for (int x = 0; x < roi.cols; ++x) {
                double d = roi.at<cv::Vec3b>(y, x)[k] - ort;
                m2 += d * d;
                m3 += d * d * d;
            }
        double std = std::sqrt(m2 / N);   // popülasyon std (cv::meanStdDev ile aynı)
        double carp = std::cbrt(m3 / N);  // çarpıklık^(1/3), birimi piksel değeri
        v.push_back(ort / 255.0);
        v.push_back(std / 255.0);
        v.push_back(carp / 255.0);
    }
    return v;
}

// Hu momentleri (Hu 1962): şeklin öteleme, ölçek ve döndürmeye karşı
// değişmez 7 sayısı. Gri seviyeler ağırlık kabul edilir (cv::moments
// binaryImage=false ile aynı).
//   ham moment     m_pq  = Σ x^p y^q I(x,y)
//   merkezi moment mu_pq = Σ (x-x̄)^p (y-ȳ)^q I(x,y)
//   normalize      eta_pq = mu_pq / m00^(1 + (p+q)/2)
inline Vektor huMomentleri(const cv::Mat& gri) {
    CV_Assert(gri.type() == CV_8U);
    double m00 = 0, m10 = 0, m01 = 0;
    for (int y = 0; y < gri.rows; ++y)
        for (int x = 0; x < gri.cols; ++x) {
            double I = gri.at<uchar>(y, x);
            m00 += I;
            m10 += x * I;
            m01 += y * I;
        }
    double xo = m10 / m00, yo = m01 / m00;
    double mu[4][4] = {};
    for (int y = 0; y < gri.rows; ++y)
        for (int x = 0; x < gri.cols; ++x) {
            double I = gri.at<uchar>(y, x), dx = x - xo, dy = y - yo;
            double px[4] = {1, dx, dx * dx, dx * dx * dx}, py[4] = {1, dy, dy * dy, dy * dy * dy};
            for (int p = 0; p <= 3; ++p)
                for (int q = 0; p + q <= 3; ++q) mu[p][q] += px[p] * py[q] * I;
        }
    auto eta = [&](int p, int q) { return mu[p][q] / std::pow(m00, 1.0 + (p + q) / 2.0); };
    double n20 = eta(2, 0), n02 = eta(0, 2), n11 = eta(1, 1);
    double n30 = eta(3, 0), n03 = eta(0, 3), n21 = eta(2, 1), n12 = eta(1, 2);
    double a = n30 + n12, b = n21 + n03, c = n30 - 3 * n12, d = 3 * n21 - n03;
    Vektor h(7);
    h[0] = n20 + n02;
    h[1] = (n20 - n02) * (n20 - n02) + 4 * n11 * n11;
    h[2] = c * c + d * d;
    h[3] = a * a + b * b;
    h[4] = c * a * (a * a - 3 * b * b) + d * b * (3 * a * a - b * b);
    h[5] = (n20 - n02) * (a * a - b * b) + 4 * n11 * a * b;
    h[6] = d * a * (a * a - 3 * b * b) - c * b * (3 * a * a - b * b);
    return h;
}

// Hu değerleri 1e-1 ile 1e-20 arasında değişir. Vektörde kullanmak için
// logaritmik ölçeğe alınır: -işaret(h) * log10|h|. İşaret korunur (h7
// yansımada işaret değiştirir).
inline Vektor huLog(const Vektor& h) {
    Vektor v;
    for (double e : h) v.push_back(e == 0 ? 0.0 : -std::copysign(1.0, e) * std::log10(std::abs(e)));
    return v;
}

// Hu momentlerinin öznitelik vektöründe kullanılan hali.
// Gri seviyeler doğrudan ağırlık alınırsa Hu değerleri parlaklık ölçeğine
// bağlı olur: eta_pq = mu_pq / m00^(1+(p+q)/2) ifadesinde I, c ile
// çarpılınca eta 1/c ile ölçeklenir. Bu yüzden şekil Otsu eşiklemesiyle
// 0/1 maskeye çevrilir (Hu'nun asıl kullanımı ikili şekillerdir).
// h5..h7 çoğu şekilde 1e-20 mertebesindedir ve işaretleri gürültüyle
// değişir; -işaret*log yerine -log10|h| kullanılır (yansıma bilgisi kaybolur).
inline cv::Mat otsuMaske(const cv::Mat& bgr) {
    cv::Mat m;
    cv::threshold(griYap(bgr), m, 0, 1, cv::THRESH_BINARY | cv::THRESH_OTSU);
    return m;   // 0/1
}

inline Vektor huVektoru(const cv::Mat& bgr) {
    Vektor h = huMomentleri(otsuMaske(bgr)), v;
    for (double e : h) v.push_back(-std::log10(std::abs(e) + 1e-30));
    return v;
}

// ===========================================================================
// 7. Normalizasyon ve birleştirme
// ===========================================================================
inline Vektor l1Normalize(Vektor v) {
    double t = 0;
    for (double e : v) t += std::abs(e);
    if (t > 0)
        for (auto& e : v) e /= t;
    return v;
}

inline Vektor l2Normalize(Vektor v) {
    double t = 0;
    for (double e : v) t += e * e;
    t = std::sqrt(t);
    if (t > 0)
        for (auto& e : v) e /= t;
    return v;
}

// Birleşik öznitelik vektörü. Parçaların boyutları çok farklıdır (ör. HOG
// 1764, Hu 7). Doğrudan uç uca eklenirse uzun parça uzaklığa hâkim olur.
// Bu yüzden her parça önce L2 ile birim uzunluğa getirilir, sonra
// sqrt(ağırlık) ile çarpılır. Sonuçta |v|^2 = Σ ağırlık ve her parçanın
// Öklid uzaklığına katkısı kendi ağırlığıyla orantılıdır.
struct Parca {
    std::string ad;
    Vektor v;
    double agirlik = 1.0;
};

inline Vektor birlestir(const std::vector<Parca>& parcalar) {
    double tw = 0;
    for (auto& p : parcalar) tw += p.agirlik;
    Vektor v;
    for (auto& p : parcalar) {
        Vektor n = l2Normalize(p.v);
        double k = std::sqrt(p.agirlik / tw);
        for (double e : n) v.push_back(e * k);
    }
    return v;
}

// ===========================================================================
// 8. Yakınlık ölçütleri
// ===========================================================================
// Hepsi aynı imzaya sahiptir ve fonksiyon pointer ile çağrılır.
// "uzaklik" ölçütleri: 0 = aynı, büyük = farklı.
// "benzerlik" ölçütleri (kosinüs, kesişim, korelasyon): büyük = aynı.
typedef double (*OlcutFonk)(const Vektor&, const Vektor&);

// Öklid (L2) uzaklığı: sqrt(Σ (a_i - b_i)^2)
inline double oklid(const Vektor& a, const Vektor& b) {
    double t = 0;
    for (size_t i = 0; i < a.size(); ++i) t += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(t);
}

// Manhattan (L1) uzaklığı: Σ |a_i - b_i|. L1 normalize histogramlarda 0..2.
inline double manhattan(const Vektor& a, const Vektor& b) {
    double t = 0;
    for (size_t i = 0; i < a.size(); ++i) t += std::abs(a[i] - b[i]);
    return t;
}

// Kosinüs benzerliği: a·b / (|a||b|). Vektörlerin yönüne bakar, uzunluğa bakmaz.
inline double kosinus(const Vektor& a, const Vektor& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / (std::sqrt(aa * bb) + 1e-300);
}

// Ki-kare uzaklığı (OpenCV HISTCMP_CHISQR tanımı, asimetrik): Σ (a_i - b_i)^2 / a_i
inline double kiKare(const Vektor& a, const Vektor& b) {
    double t = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(a[i]) > 1e-10) t += (a[i] - b[i]) * (a[i] - b[i]) / a[i];
    return t;
}

// Simetrik ki-kare (OpenCV HISTCMP_CHISQR_ALT): 2 Σ (a_i - b_i)^2 / (a_i + b_i)
// Histogram karşılaştırmada en yaygın kullanılan sürüm. a ile b yer değiştirince sonuç aynı.
inline double kiKareSimetrik(const Vektor& a, const Vektor& b) {
    double t = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] + b[i] > 1e-10) t += (a[i] - b[i]) * (a[i] - b[i]) / (a[i] + b[i]);
    return 2 * t;
}

// Histogram kesişimi (Swain & Ballard 1991): Σ min(a_i, b_i). L1 normalize histogramda 0..1.
inline double kesisim(const Vektor& a, const Vektor& b) {
    double t = 0;
    for (size_t i = 0; i < a.size(); ++i) t += std::min(a[i], b[i]);
    return t;
}

// Bhattacharyya uzaklığı (OpenCV HISTCMP_BHATTACHARYYA, Hellinger ile aynı):
//   sqrt(1 - Σ sqrt(a_i b_i) / sqrt(ā b̄ N^2)),  0..1
// İki olasılık dağılımının örtüşmesini ölçer.
inline double bhattacharyya(const Vektor& a, const Vektor& b) {
    double sa = 0, sb = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        sa += a[i];
        sb += b[i];
        s += std::sqrt(a[i] * b[i]);
    }
    double k = 1.0 / std::sqrt(sa * sb + 1e-300);   // = 1 / sqrt(ā b̄ N^2)
    return std::sqrt(std::max(0.0, 1.0 - s * k));
}

// Pearson korelasyonu (OpenCV HISTCMP_CORREL): -1..1
inline double korelasyon(const Vektor& a, const Vektor& b) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= a.size();
    mb /= b.size();
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += (a[i] - ma) * (b[i] - mb);
        aa += (a[i] - ma) * (a[i] - ma);
        bb += (b[i] - mb) * (b[i] - mb);
    }
    return ab / (std::sqrt(aa * bb) + 1e-300);
}

struct Olcut {
    std::string ad;
    OlcutFonk f;
    bool benzerlik;   // true: büyük = benzer
    // Tüm ölçütleri tek yönde karşılaştırabilmek için uzaklığa çevirir
    double uzaklik(const Vektor& a, const Vektor& b) const {
        double d = f(a, b);
        return benzerlik ? -d : d;
    }
};

inline std::vector<Olcut> olcutler() {
    return {{"Oklid (L2)", &oklid, false},        {"Manhattan (L1)", &manhattan, false},
            {"Kosinus", &kosinus, true},          {"Ki-kare", &kiKare, false},
            {"Ki-kare simetrik", &kiKareSimetrik, false}, {"Kesisim", &kesisim, true},
            {"Bhattacharyya", &bhattacharyya, false},     {"Korelasyon", &korelasyon, true}};
}

// ===========================================================================
// 9. Değerlendirme kümesi
// ===========================================================================
// Pozitif örnekler: aynı ROI'nin bilinen bozulmalardan geçmiş halleri.
// Döndürme ve ölçekte bütün görüntü dönüştürülür ve ROI merkezi yeni
// konumuna taşınarak aynı boyutta kesilir (kenarda siyah dolgu oluşmaz).
// Negatif örnekler: aynı görüntüde ROI ile örtüşmeyen bölgeler ve başka
// görüntülerden (kedi, tuğla) rastgele bölgeler.
struct Ornek {
    std::string ad;
    cv::Mat roi;   // CV_8UC3, sorgu ROI ile aynı boyutta
    bool ayni;     // true: sorgu ROI ile aynı nesne
};

inline cv::Mat dondurOlcekle(const cv::Mat& img, const cv::Rect& r, double aciDer, double olcek) {
    cv::Point2f m(r.x + r.width / 2.f, r.y + r.height / 2.f);
    cv::Mat M = cv::getRotationMatrix2D(m, aciDer, olcek);
    cv::Mat d;
    cv::warpAffine(img, d, M, img.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    return d(r).clone();   // merkez sabit kaldığı için ROI aynı yerde
}

inline double ortusme(const cv::Rect& a, const cv::Rect& b) {
    double k = (a & b).area();
    return k / (a.area() + b.area() - k);
}

inline std::vector<Ornek> degerlendirmeKumesi(const cv::Mat& img, const cv::Rect& r,
                                              const std::vector<cv::Mat>& digerGoruntuler, int negatifSayisi = 30,
                                              unsigned tohum = 13) {
    std::vector<Ornek> k;
    auto kes = [&](cv::Rect q) { return img(q & cv::Rect(0, 0, img.cols, img.rows)).clone(); };
    // clone: cv::Mat atama sığ kopyadır. Aynı "a" değişkenine sonraki bozulma
    // yazılınca öncekinin verisi de değişmesin diye her örnek kopyalanır.
    auto bozulma = [&](const std::string& ad, const cv::Mat& m) { k.push_back({ad, m.clone(), true}); };
    for (int s : {4, 8, 16}) bozulma(fmt("kaydirma %dpx", s), kes(r + cv::Point(s, s / 2)));
    {
        cv::Mat a;
        img(r).convertTo(a, -1, 0.6, 40);
        bozulma("parlaklik 0.6I+40", a);
        img(r).convertTo(a, -1, 1.3, -10);
        bozulma("kontrast 1.3I-10", a);
    }
    for (double aci : {10.0, 20.0}) bozulma(fmt("dondurme %.0f derece", aci), dondurOlcekle(img, r, aci, 1.0));
    for (double o : {0.9, 1.1}) bozulma(fmt("olcek %.1f", o), dondurOlcekle(img, r, 0.0, o));
    {
        cv::Mat a;
        cv::GaussianBlur(img(r), a, {0, 0}, 2.0);
        bozulma("bulaniklik sigma=2", a);
        cv::Mat gurultu(r.size(), CV_32FC3), f;
        cv::RNG rng(7);
        rng.fill(gurultu, cv::RNG::NORMAL, 0, 10);
        img(r).convertTo(f, CV_32FC3);
        cv::Mat(f + gurultu).convertTo(a, CV_8UC3);
        bozulma("gurultu sigma=10", a);
        std::vector<uchar> buf;
        cv::imencode(".jpg", img(r), buf, {cv::IMWRITE_JPEG_QUALITY, 25});
        bozulma("JPEG kalite 25", cv::imdecode(buf, cv::IMREAD_COLOR));
    }
    // Negatifler
    std::mt19937 rng(tohum);
    int ayniGoruntu = negatifSayisi / 2, sayac = 0, deneme = 0;
    while (sayac < ayniGoruntu && deneme++ < 10000) {
        std::uniform_int_distribution<int> ux(0, img.cols - r.width), uy(0, img.rows - r.height);
        cv::Rect q(ux(rng), uy(rng), r.width, r.height);
        if (ortusme(q, r) > 0.1) continue;
        k.push_back({fmt("ayni goruntu (%d,%d)", q.x, q.y), img(q).clone(), false});
        ++sayac;
    }
    for (size_t gi = 0; gi < digerGoruntuler.size(); ++gi) {
        const cv::Mat& g = digerGoruntuler[gi];
        int adet = (negatifSayisi - ayniGoruntu) / static_cast<int>(digerGoruntuler.size());
        for (int i = 0; i < adet; ++i) {
            // Diğer görüntü ROI'den küçükse önce büyütülür
            cv::Mat gg = g;
            if (g.cols < r.width || g.rows < r.height) {
                double s = std::max(static_cast<double>(r.width) / g.cols, static_cast<double>(r.height) / g.rows);
                cv::resize(g, gg, {}, s, s);
            }
            std::uniform_int_distribution<int> ux(0, gg.cols - r.width), uy(0, gg.rows - r.height);
            cv::Rect q(ux(rng), uy(rng), r.width, r.height);
            k.push_back({fmt("goruntu%zu (%d,%d)", gi + 2, q.x, q.y), gg(q).clone(), false});
        }
    }
    return k;
}

// AUC: rastgele seçilen bir pozitifin rastgele bir negatiften sorguya daha
// yakın olma olasılığı (eşitlikte 0.5). 1 = mükemmel ayrım, 0.5 = yazı tura.
inline double auc(const Vektor& pozUzaklik, const Vektor& negUzaklik) {
    double t = 0;
    for (double p : pozUzaklik)
        for (double n : negUzaklik) t += p < n ? 1.0 : (p == n ? 0.5 : 0.0);
    return t / (pozUzaklik.size() * negUzaklik.size());
}

// Ayırma payı: en yakın negatif ile en uzak pozitif arasındaki fark, ölçütün
// kendi ölçeğinden bağımsız olsun diye bütün uzaklıkların aralığına bölünür.
// > 0 ise tek bir eşikle bütün örnekler doğru ayrılır.
inline double ayirmaPayi(const Vektor& poz, const Vektor& neg) {
    double maxP = *std::max_element(poz.begin(), poz.end()), minN = *std::min_element(neg.begin(), neg.end());
    double lo = std::min(*std::min_element(poz.begin(), poz.end()), minN);
    double hi = std::max(maxP, *std::max_element(neg.begin(), neg.end()));
    return (minN - maxP) / (hi - lo + 1e-300);
}


// ===========================================================================
// 10. Bir ROI'nin bütün öznitelik vektörleri (Görev 2 ve 3'te ortak)
// ===========================================================================
// Parametreler Görev 1 ve Görev 2'nin parametre analizlerine göre seçildi.
struct OznitelikAyar {
    int hsH = 8, hsS = 8;      // renk: H-S histogramı (Görev 1: 8x8 en iyi denge)
    int lbpP = 8;              // LBP riu2 komşu sayısı
    double lbpR = 1.0;         // LBP yarıçapı
    int lbpIzgara = 4;         // 4x4 hücre, her hücrede ayrı histogram (Görev 2 analizi)
    double lbpSigma = 2.0;     // LBP öncesi Gauss yumuşatma (0 = yok); gürültüye dayanıklılık
    HogAyar hog;               // 64x64 pencere, 8x8 hücre, 2x2 blok, 9 sele
    // Birleşik vektörde parçaların ağırlıkları
    double wRenk = 1, wLbp = 1, wHog = 1, wMoment = 1, wHu = 1;
};

struct OznitelikSeti {
    Vektor renkHS, lbp, hog, renkMoment, hu, birlesik;
    std::vector<Parca> parcalar() const {
        return {{"renk H-S", renkHS, 1}, {"LBP riu2 4x4", lbp, 1}, {"HOG", hog, 1},
                {"renk momentleri", renkMoment, 1}, {"Hu (maske)", hu, 1}};
    }
};

inline cv::Mat hogPenceresi(const cv::Mat& roiBGR, const HogAyar& a) {
    cv::Mat p;
    cv::resize(griYap(roiBGR), p, a.pencere, 0, 0, cv::INTER_AREA);
    return p;
}

inline OznitelikSeti oznitelikCikar(const cv::Mat& roiBGR, const OznitelikAyar& a = {}) {
    OznitelikSeti s;
    cv::Mat gri = griYap(roiBGR);
    s.renkHS = renkHistHS(roiBGR, a.hsH, a.hsS);
    cv::Mat lg = gri;
    if (a.lbpSigma > 0) cv::GaussianBlur(gri, lg, {0, 0}, a.lbpSigma);
    s.lbp = lbpIzgaraVektoru(lbpUniform(lg, a.lbpP, a.lbpR), a.lbpP + 2, a.lbpIzgara);
    s.hog = hogHesapla(hogPenceresi(roiBGR, a.hog), a.hog).vektor;
    s.renkMoment = renkMomentleri(roiBGR);
    s.hu = huVektoru(roiBGR);
    s.birlesik = birlestir({{"renk H-S", s.renkHS, a.wRenk},
                            {"LBP riu2 4x4", s.lbp, a.wLbp},
                            {"HOG", s.hog, a.wHog},
                            {"renk momentleri", s.renkMoment, a.wMoment},
                            {"Hu (maske)", s.hu, a.wHu}});
    return s;
}

}  // namespace ov
