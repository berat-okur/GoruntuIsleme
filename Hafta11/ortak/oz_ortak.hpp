#pragma once
// Hafta 11 - Öznitelik çıkarma ortak kodu.
//
// - klasör argümanları, okuma / yazma, rapor
// - panel (birden çok görüntüyü ızgara halinde birleştirme) ve basit çubuk grafik
// - bilinen geometrik / fotometrik dönüşümler ve eşleşme doğrulaması
// - kendi gerçeklemelerimiz: LBP (3x3 ve uniform), HOG, BRIEF

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace oz {

const double PI = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// Genel yardımcılar
// ---------------------------------------------------------------------------
inline std::string argVeya(int argc, char** argv, int i, const std::string& varsayilan) {
    return argc > i ? std::string(argv[i]) : varsayilan;
}

inline std::string fmt(const char* bicim, ...) {
    char tampon[1024];
    va_list a;
    va_start(a, bicim);
    std::vsnprintf(tampon, sizeof(tampon), bicim, a);
    va_end(a);
    return tampon;
}

inline cv::Mat oku(const std::string& yol, int bayrak = cv::IMREAD_COLOR) {
    cv::Mat m = cv::imread(yol, bayrak);
    if (m.empty()) {
        std::cerr << "Okunamadi: " << yol << "\n";
        std::exit(1);
    }
    return m;
}

// Renkli okuyup cvtColor ile griye çevirir. IMREAD_GRAYSCALE bazı
// kurulumlarda PNG kütüphanesinin kendi dönüşümünü kullanır ve sonuç
// cvtColor'dan biraz farklı olabilir. Böylece her ortamda aynı gri değerler elde edilir.
inline cv::Mat okuGri(const std::string& yol) {
    cv::Mat r = oku(yol, cv::IMREAD_UNCHANGED);
    if (r.channels() == 1) return r;
    cv::Mat g;
    cv::cvtColor(r, g, r.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
    return g;
}

inline void klasorHazirla(const std::string& klasor) {
    std::filesystem::create_directories(klasor);
}

// Hem ekrana hem dosyaya yazılan rapor
class Rapor {
public:
    void satir(const std::string& s) {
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

// ---------------------------------------------------------------------------
// Görselleştirme
// ---------------------------------------------------------------------------
// Tek kanallı / float görüntüyü 8 bit BGR'ye çevirir (min-max ile ölçekler).
inline cv::Mat bgrYap(const cv::Mat& m, int renkHaritasi = -1) {
    cv::Mat u8;
    if (m.depth() == CV_8U) {
        u8 = m;
    } else {
        cv::normalize(m, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    }
    cv::Mat bgr;
    if (u8.channels() == 3) {
        bgr = u8.clone();
    } else if (renkHaritasi >= 0) {
        cv::applyColorMap(u8, bgr, renkHaritasi);
    } else {
        cv::cvtColor(u8, bgr, cv::COLOR_GRAY2BGR);
    }
    return bgr;
}

// Görüntünün üstüne başlık şeridi ekler. OpenCV yazı tipi Türkçe karakter
// çizemediği için başlıklar ASCII yazılır.
inline cv::Mat baslikEkle(const cv::Mat& img, const std::string& yazi, double olcek = 0.55) {
    cv::Mat bgr = bgrYap(img);
    // Küçük görüntüleri (ör. tek bir yama) en yakın komşuyla büyüt ki başlık sığsın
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

// Basit gruplu çubuk grafik. seriler[s][k]: s. serinin k. kategorideki değeri.
inline cv::Mat cubukGrafik(const std::vector<std::string>& kategoriler,
                           const std::vector<std::vector<double>>& seriler,
                           const std::vector<std::string>& seriAdlari,
                           const std::string& baslik, double ymin, double ymax,
                           cv::Size boyut = {900, 420}, bool etiketDik = false) {
    static const cv::Scalar renkler[] = {{143, 157, 42}, {81, 111, 231}, {39, 174, 96},
                                         {182, 89, 155}, {0, 140, 230}};
    int sol = 60, sag = 15, ust = seriAdlari.empty() ? 40 : 62, alt = etiketDik ? 215 : 45;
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
            cv::rectangle(g, {x1, std::min(y, y0)}, {x2, std::max(y, y0)}, renkler[s % 5], cv::FILLED);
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
                cv::putText(g, kategoriler[k], {xm - ts.width / 2, ust + H + 16}, cv::FONT_HERSHEY_SIMPLEX,
                            0.38, {0, 0, 0}, 1, cv::LINE_AA);
            }
        }
    }
    cv::putText(g, baslik, {sol, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 1, cv::LINE_AA);
    // Lejant: başlığın altında tek satır
    int lx = sol;
    for (size_t s = 0; s < seriAdlari.size(); ++s) {
        int ly = 48;
        cv::rectangle(g, {lx, ly - 9}, {lx + 12, ly + 1}, renkler[s % 5], cv::FILLED);
        cv::putText(g, seriAdlari[s], {lx + 18, ly}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 0, 0}, 1, cv::LINE_AA);
        int bl;
        lx += 30 + cv::getTextSize(seriAdlari[s], cv::FONT_HERSHEY_SIMPLEX, 0.42, 1, &bl).width;
    }
    return g;
}

// ---------------------------------------------------------------------------
// Bilinen dönüşümler. M orijinal koordinatı yeni koordinata taşır (2x3, CV_64F).
// ---------------------------------------------------------------------------
struct Donusum {
    std::string ad;
    cv::Mat img;
    cv::Mat M;
};

inline std::vector<Donusum> donusumler(const cv::Mat& img) {
    cv::Point2f merkez(img.cols / 2.f, img.rows / 2.f);
    std::vector<Donusum> d;
    cv::Mat M, cikti;
    M = cv::getRotationMatrix2D(merkez, 30, 1.0);
    cv::warpAffine(img, cikti, M, img.size());
    d.push_back({"dondurme 30", cikti.clone(), M.clone()});
    M = cv::getRotationMatrix2D(merkez, 0, 0.6);
    cv::warpAffine(img, cikti, M, img.size());
    d.push_back({"olcek 0.6", cikti.clone(), M.clone()});
    M = cv::getRotationMatrix2D(merkez, 45, 1.4);
    cv::warpAffine(img, cikti, M, img.size());
    d.push_back({"dondurme 45 + olcek 1.4", cikti.clone(), M.clone()});
    cv::Mat birim = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, 0);
    cv::convertScaleAbs(img, cikti, 0.5, 20);
    d.push_back({"parlaklik/kontrast 0.5*I+20", cikti.clone(), birim.clone()});
    cv::GaussianBlur(img, cikti, cv::Size(0, 0), 2.0);
    d.push_back({"Gauss bulaniklik s=2", cikti.clone(), birim.clone()});
    cv::Mat gurultu(img.size(), CV_32FC(img.channels()));
    cv::RNG rng(0);
    rng.fill(gurultu, cv::RNG::NORMAL, 0, 15);
    cv::Mat f;
    img.convertTo(f, CV_32F);
    f += gurultu;
    f.convertTo(cikti, img.type());   // doygunlukla 0..255'e kırpar
    d.push_back({"Gauss gurultu s=15", cikti.clone(), birim.clone()});
    return d;
}

inline std::vector<cv::DMatch> eslestir(const cv::Mat& d1, const cv::Mat& d2, int norm, double oran = 0.75) {
    std::vector<cv::DMatch> iyi;
    if (d1.rows < 2 || d2.rows < 2) return iyi;
    cv::BFMatcher bf(norm);
    std::vector<std::vector<cv::DMatch>> knn;
    bf.knnMatch(d1, d2, knn, 2);
    for (auto& ikili : knn)
        if (ikili.size() == 2 && ikili[0].distance < oran * ikili[1].distance) iyi.push_back(ikili[0]);
    return iyi;
}

// Eşleşen noktanın orijinal konumu M ile taşındığında karşı noktaya
// tolerans pikselden yakınsa eşleşme doğrudur.
inline int dogruEslesme(const std::vector<cv::KeyPoint>& kp1, const std::vector<cv::KeyPoint>& kp2,
                        const std::vector<cv::DMatch>& es, const cv::Mat& M, double tolerans = 4.0) {
    int n = 0;
    for (auto& m : es) {
        cv::Point2f p = kp1[m.queryIdx].pt, q = kp2[m.trainIdx].pt;
        double x = M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y + M.at<double>(0, 2);
        double y = M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y + M.at<double>(1, 2);
        if (std::hypot(x - q.x, y - q.y) < tolerans) ++n;
    }
    return n;
}

struct SaglamlikSatiri {
    std::string ad;
    int nokta, eslesme, dogru;
};

// Görüntüyü donusumler() ile bozar, öznitelik çıkarıp orijinalle eşleştirir.
inline std::vector<SaglamlikSatiri> saglamlik(const cv::Mat& gri, cv::Ptr<cv::Feature2D> f, int norm,
                                              const std::vector<cv::KeyPoint>& kp0, const cv::Mat& d0) {
    std::vector<SaglamlikSatiri> s;
    for (auto& d : donusumler(gri)) {
        std::vector<cv::KeyPoint> kp2;
        cv::Mat d2;
        f->detectAndCompute(d.img, cv::noArray(), kp2, d2);
        auto es = eslestir(d0, d2, norm);
        s.push_back({d.ad, static_cast<int>(kp2.size()), static_cast<int>(es.size()), dogruEslesme(kp0, kp2, es, d.M)});
    }
    return s;
}

inline void saglamlikYaz(Rapor& r, const std::vector<SaglamlikSatiri>& s, size_t noktaSayisi) {
    r.satir("\nSaglamlik (Lowe oran testi 0.75, dogru = bilinen donusumle 4 px icinde):");
    r.satir(fmt("%-30s %6s %8s %6s %8s %9s", "bozulma", "nokta", "eslesme", "dogru", "dogru %", "tekrar %"));
    for (auto& x : s)
        r.satir(fmt("%-30s %6d %8d %6d %8.1f %9.1f", x.ad.c_str(), x.nokta, x.eslesme, x.dogru,
                    100.0 * x.dogru / std::max(x.eslesme, 1), 100.0 * x.dogru / std::max<size_t>(noktaSayisi, 1)));
}

// ---------------------------------------------------------------------------
// LBP
// ---------------------------------------------------------------------------
// 8 komşulu, yarıçap 1 temel LBP. Komşular sol üstten saat yönünde: bit 0..7.
//     0 1 2
//     7 c 3
//     6 5 4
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

// Döndürmeye karşı değişmez uniform LBP (Ojala 2002, "riu2").
// P komşu R yarıçaplı çember üzerinde, çift doğrusal ara değerle örneklenir.
// 0->1 / 1->0 geçiş sayısı <= 2 ise kod = 1 olan bit sayısı (0..P),
// değilse P+1. Toplam P+2 kod.
inline cv::Mat lbpUniform(const cv::Mat& gri, int P, double R) {
    cv::Mat g;
    gri.convertTo(g, CV_64F);
    cv::Mat kod(gri.size(), CV_8U);
    std::vector<double> dy(P), dx(P);
    for (int p = 0; p < P; ++p) {
        dy[p] = -R * std::sin(2 * PI * p / P);
        dx[p] = R * std::cos(2 * PI * p / P);
        // sayısal gürültüyü temizle (ör. 1e-16 -> 0) ki tam piksel konumları tam kalsın
        if (std::abs(dy[p]) < 1e-9) dy[p] = 0;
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

inline std::vector<double> histogram(const cv::Mat& kod, int sele) {
    std::vector<double> h(sele, 0.0);
    for (int y = 0; y < kod.rows; ++y)
        for (int x = 0; x < kod.cols; ++x) h[kod.at<uchar>(y, x)] += 1;
    double t = static_cast<double>(kod.total());
    for (auto& v : h) v /= t;
    return h;
}

inline double kiKare(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += (a[i] - b[i]) * (a[i] - b[i]) / (a[i] + b[i] + 1e-12);
    return 0.5 * s;
}

inline double kosinus(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / (std::sqrt(aa * bb) + 1e-12);
}

// ---------------------------------------------------------------------------
// HOG (Dalal & Triggs 2005)
// ---------------------------------------------------------------------------
struct HogSonuc {
    cv::Mat buyukluk, aci;              // CV_32F, aci 0..180
    std::vector<float> hucre;           // [cy][cx][sele], normalize edilmemiş
    int hy = 0, hx = 0;
    std::vector<double> vektor;         // blok normalize edilmiş öznitelik vektörü
};

inline HogSonuc hogHesapla(const cv::Mat& gri, int hucre = 8, int sele = 9, int blok = 2) {
    HogSonuc s;
    cv::Mat g;
    gri.convertTo(g, CV_32F);
    // 1. Gradyan: [-1 0 1] çekirdeği
    cv::Mat gx, gy;
    cv::Mat kx = (cv::Mat_<float>(1, 3) << -1, 0, 1), ky = (cv::Mat_<float>(3, 1) << -1, 0, 1);
    cv::filter2D(g, gx, CV_32F, kx, {-1, -1}, 0, cv::BORDER_REFLECT_101);
    cv::filter2D(g, gy, CV_32F, ky, {-1, -1}, 0, cv::BORDER_REFLECT_101);
    cv::cartToPolar(gx, gy, s.buyukluk, s.aci, true);
    s.aci.forEach<float>([](float& a, const int*) { a = std::fmod(a, 180.f); });   // işaretsiz yön

    // 2. Hücre histogramları: oy iki komşu seleye doğrusal paylaştırılır
    s.hy = gri.rows / hucre;
    s.hx = gri.cols / hucre;
    s.hucre.assign(static_cast<size_t>(s.hy) * s.hx * sele, 0.f);
    float genislik = 180.f / sele;
    for (int y = 0; y < s.hy * hucre; ++y)
        for (int x = 0; x < s.hx * hucre; ++x) {
            float b = s.buyukluk.at<float>(y, x);
            float konum = s.aci.at<float>(y, x) / genislik - 0.5f;   // sele merkezleri 10, 30, ...
            int alt = static_cast<int>(std::floor(konum));
            float pay = konum - alt;
            int a = (alt % sele + sele) % sele, u = (alt + 1) % sele;
            size_t taban = (static_cast<size_t>(y / hucre) * s.hx + x / hucre) * sele;
            s.hucre[taban + a] += b * (1 - pay);
            s.hucre[taban + u] += b * pay;
        }

    // 3. Blok normalizasyonu (L2-Hys) ve 4. birleştirme
    const double eps = 1e-5;
    for (int by = 0; by + blok <= s.hy; ++by)
        for (int bx = 0; bx + blok <= s.hx; ++bx) {
            std::vector<double> v;
            for (int cy = by; cy < by + blok; ++cy)
                for (int cx = bx; cx < bx + blok; ++cx)
                    for (int k = 0; k < sele; ++k)
                        v.push_back(s.hucre[(static_cast<size_t>(cy) * s.hx + cx) * sele + k]);
            for (int tur = 0; tur < 2; ++tur) {
                double n = eps * eps;
                for (double e : v) n += e * e;
                n = std::sqrt(n);
                for (double& e : v) {
                    e /= n;
                    if (tur == 0) e = std::min(e, 0.2);   // Hys: 0.2'de kırp, tekrar normalize et
                }
            }
            s.vektor.insert(s.vektor.end(), v.begin(), v.end());
        }
    return s;
}

// Her hücrede sele yönüne dik (kenar yönünde) çizgiler; parlaklık = oy miktarı.
inline cv::Mat hogCiz(const HogSonuc& s, int sele = 9, int olcek = 8) {
    cv::Mat img = cv::Mat::zeros(s.hy * olcek, s.hx * olcek, CV_32F);
    std::vector<float> tum(s.hucre);
    std::nth_element(tum.begin(), tum.begin() + static_cast<long>(tum.size() * 0.995), tum.end());
    float mx = tum[static_cast<size_t>(tum.size() * 0.995)] + 1e-9f;
    for (int cy = 0; cy < s.hy; ++cy)
        for (int cx = 0; cx < s.hx; ++cx) {
            cv::Point2f m(cx * olcek + olcek / 2.f, cy * olcek + olcek / 2.f);
            for (int k = 0; k < sele; ++k) {
                float v = std::min(s.hucre[(static_cast<size_t>(cy) * s.hx + cx) * sele + k] / mx, 1.f);
                if (v < 0.02f) continue;
                double t = (k * 180.0 / sele + 90.0 / sele + 90.0) * PI / 180.0;
                cv::Point2f d(static_cast<float>(std::cos(t)), static_cast<float>(std::sin(t)));
                d *= olcek / 2.f * 0.95f;
                cv::line(img, m - d, m + d, cv::Scalar(v), 1, cv::LINE_AA);
            }
        }
    cv::Mat u8;
    img.convertTo(u8, CV_8U, 255);
    return u8;
}

// ---------------------------------------------------------------------------
// BRIEF (Calonder ve ark. 2010) - kendi gerçeklememiz
// ---------------------------------------------------------------------------
// Yama 48x48, 256 nokta çifti izotropik Gauss (sigma = 48/5) ile sabit
// tohumla seçilir. Görüntü önce Gauss ile yumuşatılır. Bit = I(p) < I(q).
// Yön ve ölçek yoktur. Bu yüzden döndürmeye karşı değişmez değildir.
class Brief : public cv::Feature2D {
public:
    explicit Brief(int esikFast = 20, int maksNokta = 1000) : maks_(maksNokta) {
        fast_ = cv::FastFeatureDetector::create(esikFast);
        std::mt19937 rng(12345);
        std::normal_distribution<double> n(0.0, YAMA / 5.0);
        auto kirp = [](double v) { return static_cast<int>(std::clamp(std::round(v), -YARI + 1.0, YARI - 1.0)); };
        for (int i = 0; i < 256; ++i) ciftler_.push_back({kirp(n(rng)), kirp(n(rng)), kirp(n(rng)), kirp(n(rng))});
    }
    void detectAndCompute(cv::InputArray img, cv::InputArray, std::vector<cv::KeyPoint>& kp,
                          cv::OutputArray tanim, bool = false) override {
        cv::Mat g = img.getMat();
        std::vector<cv::KeyPoint> tum;
        fast_->detect(g, tum);
        // Yama görüntü dışına taşmasın
        tum.erase(std::remove_if(tum.begin(), tum.end(), [&](const cv::KeyPoint& k) {
                      return k.pt.x < YARI || k.pt.y < YARI || k.pt.x >= g.cols - YARI || k.pt.y >= g.rows - YARI;
                  }), tum.end());
        std::sort(tum.begin(), tum.end(), [](auto& a, auto& b) { return a.response > b.response; });
        if (static_cast<int>(tum.size()) > maks_) tum.resize(maks_);
        kp = tum;
        cv::Mat yumusak;
        cv::GaussianBlur(g, yumusak, cv::Size(9, 9), 2.0);
        cv::Mat d(static_cast<int>(kp.size()), 32, CV_8U, cv::Scalar(0));
        for (int i = 0; i < static_cast<int>(kp.size()); ++i) {
            int cx = cvRound(kp[i].pt.x), cy = cvRound(kp[i].pt.y);
            for (int b = 0; b < 256; ++b) {
                const auto& c = ciftler_[b];
                if (yumusak.at<uchar>(cy + c[0], cx + c[1]) < yumusak.at<uchar>(cy + c[2], cx + c[3]))
                    d.at<uchar>(i, b / 8) |= static_cast<uchar>(1u << (7 - b % 8));
            }
        }
        d.copyTo(tanim);
    }
    int descriptorSize() const override { return 32; }
    int descriptorType() const override { return CV_8U; }
    int defaultNorm() const override { return cv::NORM_HAMMING; }

private:
    static constexpr int YAMA = 48, YARI = YAMA / 2;
    int maks_;
    cv::Ptr<cv::FastFeatureDetector> fast_;
    std::vector<std::array<int, 4>> ciftler_;
};

}  // namespace oz
