#pragma once
// Hafta 7 - FFT ortak kodu
//
// Bütün görevlerin kullandığı fonksiyonlar tek yerde:
//   1. Sinyal üretme ve gürültü (Görev 1, 2)
//   2. 1B Gauss ve medyan filtreleri (Görev 3)
//   3. 1B DFT (tanımdan), radix-2 FFT, ters dönüşümler (Görev 4, 5, 6)
//   4. 2B DFT: satır ve sütunlara 1B FFT (Görev 7-10)
//   5. Görüntü gürültüleri: Gauss ve tuz-biber (Görev 8)
//   6. Benzerlik / hata ölçütleri: ZMNCC, MSE, PSNR, MAE, SSIM (Görev 9)
//   7. Frekans uzayı filtreleri: alçak, yüksek, bant geçiren, bant durduran (Görev 10)
//   8. Grafik çizimi ve rapor (her görev çıktısını sonuclar/ klasörüne kaydeder)
//
// Bütün rastgele sayılar sabit tohumlu std::mt19937 ile üretilir; sonuçlar her
// çalıştırmada aynıdır.

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fo {

using Kompleks = std::complex<double>;
using Sinyal = std::vector<double>;
using Harmonik = std::vector<Kompleks>;
const double PI = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// Yardımcılar
// ---------------------------------------------------------------------------
inline std::string fmt(const char* bicim, ...) {
    char tampon[2048];
    va_list a;
    va_start(a, bicim);
    std::vsnprintf(tampon, sizeof(tampon), bicim, a);
    va_end(a);
    return tampon;
}

// Ekrana ve dosyaya aynı anda yazan rapor
class Rapor {
public:
    void satir(const std::string& s = "") {
        std::cout << s << "\n";
        metin_ += s + "\n";
    }
    void kaydet(const std::string& yol) const { std::ofstream(yol) << metin_; }

private:
    std::string metin_;
};

inline void klasorHazirla(const std::string& k) { std::filesystem::create_directories(k); }

inline std::string argVeya(int argc, char** argv, int i, const std::string& v) { return argc > i ? argv[i] : v; }

inline bool ikininKuvvetiMi(size_t n) { return n > 0 && (n & (n - 1)) == 0; }

inline void ikininKuvvetiOlmali(size_t n, const char* nerede) {
    if (!ikininKuvvetiMi(n))
        throw std::invalid_argument(fmt("%s: vektor boyutu 2'nin kuvveti olmali (verilen: %zu)", nerede, n));
}

// ===========================================================================
// 1. Sinyal üretme ve gürültü
// ===========================================================================
// Verilen vektörü sinüs değerleriyle doldurur:
//   x[n] = genlik * sin(2*pi*frekans*n/ornekleme + faz)
// Vektörün boyutu 2'nin kuvveti olmalıdır (FFT için); değilse hata fırlatır.
inline void sinusDoldur(Sinyal& v, double faz, double genlik, double frekansHz, double orneklemeHz) {
    ikininKuvvetiOlmali(v.size(), "sinusDoldur");
    for (size_t n = 0; n < v.size(); ++n) v[n] = genlik * std::sin(2.0 * PI * frekansHz * n / orneklemeHz + faz);
}

// Aynı fonksiyonun periyot ile çağrılan hali: frekans = 1 / periyot
inline void sinusDoldurPeriyot(Sinyal& v, double faz, double genlik, double periyotSn, double orneklemeHz) {
    if (periyotSn <= 0) throw std::invalid_argument("periyot pozitif olmali");
    sinusDoldur(v, faz, genlik, 1.0 / periyotSn, orneklemeHz);
}

// Sinyalin genliği: en büyük mutlak değer
inline double genlik(const Sinyal& v) {
    double m = 0;
    for (double e : v) m = std::max(m, std::abs(e));
    return m;
}

// Gürültü ekleme: her elemana [-1, 1] aralığında düzgün dağılımlı rastgele sayı
// x oran x sinyalin genliği eklenir. oran = 0 gürültüsüz, oran = 1 gürültünün
// en büyük değeri sinyalin genliği kadar. Gürültü sinyalin genliğine göre ölçeklendiği
// için aynı oran farklı genlikli sinyallerde aynı göreli bozulmayı yapar.
inline Sinyal gurultuEkle(const Sinyal& v, double oran, unsigned tohum = 7) {
    if (oran < 0.0 || oran > 1.0) throw std::invalid_argument(fmt("gurultu orani [0, 1] araliginda olmali (verilen: %g)", oran));
    std::mt19937 rng(tohum);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    const double A = genlik(v);
    Sinyal s = v;
    for (double& e : s) e += d(rng) * oran * A;
    return s;
}

// Sinyal / gürültü oranı (dB): 10 log10( sum(temiz^2) / sum((gurultulu-temiz)^2) )
inline double snrDb(const Sinyal& temiz, const Sinyal& gurultulu) {
    double ps = 0, pn = 0;
    for (size_t i = 0; i < temiz.size(); ++i) {
        ps += temiz[i] * temiz[i];
        pn += (gurultulu[i] - temiz[i]) * (gurultulu[i] - temiz[i]);
    }
    return pn > 0 ? 10 * std::log10(ps / pn) : INFINITY;
}

inline double mse1D(const Sinyal& a, const Sinyal& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
    return s / a.size();
}

// ===========================================================================
// 2. 1B filtreler (kenarlarda en yakın eleman tekrarlanır)
// ===========================================================================
inline Sinyal gaussFiltre1D(const Sinyal& s, int cekirdek, double sigma) {
    int y = cekirdek / 2;
    std::vector<double> k(cekirdek);
    double t = 0;
    for (int i = -y; i <= y; ++i) t += k[i + y] = std::exp(-(i * i) / (2 * sigma * sigma));
    for (double& e : k) e /= t;
    Sinyal r(s.size());
    for (int i = 0; i < static_cast<int>(s.size()); ++i) {
        double v = 0;
        for (int j = -y; j <= y; ++j) v += s[std::clamp(i + j, 0, static_cast<int>(s.size()) - 1)] * k[j + y];
        r[i] = v;
    }
    return r;
}

inline Sinyal medyanFiltre1D(const Sinyal& s, int pencere) {
    int y = pencere / 2;
    Sinyal r(s.size());
    std::vector<double> w;
    for (int i = 0; i < static_cast<int>(s.size()); ++i) {
        w.clear();
        for (int j = -y; j <= y; ++j) w.push_back(s[std::clamp(i + j, 0, static_cast<int>(s.size()) - 1)]);
        std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
        r[i] = w[w.size() / 2];
    }
    return r;
}

// ===========================================================================
// 3. 1B DFT ve FFT
// ===========================================================================
// DFT tanımı: X[k] = sum_{n=0}^{N-1} x[n] e^{-j 2 pi k n / N},  O(N^2)
// Dönen "harmonik vektörü" X'tir: X[k], k. harmoniğin (frekans k * fs / N) genlik ve fazını taşır.
inline Harmonik dft1D(const Sinyal& x) {
    ikininKuvvetiOlmali(x.size(), "dft1D");
    const size_t N = x.size();
    Harmonik X(N);
    for (size_t k = 0; k < N; ++k) {
        Kompleks t(0, 0);
        for (size_t n = 0; n < N; ++n) {
            double a = -2.0 * PI * static_cast<double>((k * n) % N) / N;   // (k*n) mod N: açı küçük kalır, hassasiyet artar
            t += x[n] * Kompleks(std::cos(a), std::sin(a));
        }
        X[k] = t;
    }
    return X;
}

// Ters DFT: x[n] = (1/N) sum_k X[k] e^{+j 2 pi k n / N}
inline Harmonik idft1D(const Harmonik& X) {
    const size_t N = X.size();
    Harmonik x(N);
    for (size_t n = 0; n < N; ++n) {
        Kompleks t(0, 0);
        for (size_t k = 0; k < N; ++k) {
            double a = 2.0 * PI * static_cast<double>((k * n) % N) / N;
            t += X[k] * Kompleks(std::cos(a), std::sin(a));
        }
        x[n] = t / static_cast<double>(N);
    }
    return x;
}

// Radix-2 Cooley-Tukey FFT (yerinde, yinelemeli). Aynı X'i O(N log N)'de verir.
// Boyutun 2'nin kuvveti olması bu yüzden gerekir: dizi her adımda ikiye bölünür.
// ters = true: ters dönüşüm (1/N ölçeği dahil)
inline void fft1D(Harmonik& a, bool ters = false) {
    ikininKuvvetiOlmali(a.size(), "fft1D");
    const size_t N = a.size();
    // Bit ters çevirme sıralaması
    for (size_t i = 1, j = 0; i < N; ++i) {
        size_t bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    // Kelebek adımları
    for (size_t uz = 2; uz <= N; uz <<= 1) {
        double aci = 2 * PI / uz * (ters ? 1 : -1);
        for (size_t i = 0; i < N; i += uz)
            for (size_t j = 0; j < uz / 2; ++j) {
                Kompleks w = std::polar(1.0, aci * j);
                Kompleks u = a[i + j], v = a[i + j + uz / 2] * w;
                a[i + j] = u + v;
                a[i + j + uz / 2] = u - v;
            }
    }
    if (ters)
        for (auto& e : a) e /= static_cast<double>(N);
}

inline Harmonik fft1D(const Sinyal& x) {
    Harmonik a(x.begin(), x.end());
    fft1D(a, false);
    return a;
}

inline Sinyal gercekKisim(const Harmonik& x) {
    Sinyal s(x.size());
    for (size_t i = 0; i < x.size(); ++i) s[i] = x[i].real();
    return s;
}

// Tek taraflı genlik spektrumu: k = 0..N/2, A_k = 2|X_k| / N (k = 0 ve N/2 için |X_k| / N).
// Bir sinüsün genliği A ise kendi frekansındaki çubuğun yüksekliği tam A çıkar.
inline Sinyal genlikSpektrumu(const Harmonik& X) {
    const size_t N = X.size();
    Sinyal a(N / 2 + 1);
    for (size_t k = 0; k <= N / 2; ++k) a[k] = std::abs(X[k]) / N * ((k == 0 || k == N / 2) ? 1.0 : 2.0);
    return a;
}

struct Tepe {
    size_t k;
    double frekansHz, genlik;
};

// Tek taraflı spektrumdaki en büyük 'adet' tepe
inline std::vector<Tepe> enBuyukTepeler(const Harmonik& X, double orneklemeHz, int adet) {
    Sinyal a = genlikSpektrumu(X);
    std::vector<size_t> sira(a.size());
    std::iota(sira.begin(), sira.end(), 0);
    std::sort(sira.begin(), sira.end(), [&](size_t i, size_t j) { return a[i] > a[j]; });
    std::vector<Tepe> t;
    for (int i = 0; i < adet && i < static_cast<int>(sira.size()); ++i)
        t.push_back({sira[i], sira[i] * orneklemeHz / X.size(), a[sira[i]]});
    return t;
}

inline double enBuyukFark(const Harmonik& a, const Harmonik& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

// Frekans filtresi: genliği (|X_k|) eşiğin altında kalan bütün harmonikler sıfırlanır,
// kalanlardan ters DFT ile sinyal yeniden üretilir. Eşik |X_k| cinsindendir.
// kalan: kaç harmoniğin kaldığını döndürür (isteğe bağlı)
inline Sinyal frekansFiltresi(const Harmonik& X, double esik, int* kalan = nullptr) {
    Harmonik Y = X;
    int say = 0;
    for (auto& h : Y) {
        if (std::abs(h) < esik)
            h = 0;
        else
            ++say;
    }
    if (kalan) *kalan = say;
    fft1D(Y, true);   // ters dönüşüm (idft1D ile aynı sonuç, daha hızlı)
    return gercekKisim(Y);
}

// ===========================================================================
// 4. 2B DFT
// ===========================================================================
// 2B DFT ayrışabilirdir: önce her satıra, sonra her sütuna 1B FFT uygulanır.
//   F(u, v) = sum_x sum_y f(x, y) e^{-j 2 pi (u x / M + v y / N)}
// Giriş: tek kanallı resim (boyutlar 2'nin kuvveti). Çıkış: harmonik matrisi,
// CV_64FC2 (her eleman gerçek ve sanal kısım).
inline cv::Mat dft2D(const cv::Mat& resim) {
    CV_Assert(resim.channels() == 1);
    ikininKuvvetiOlmali(resim.rows, "dft2D (satir)");
    ikininKuvvetiOlmali(resim.cols, "dft2D (sutun)");
    cv::Mat f;
    resim.convertTo(f, CV_64F);
    const int M = f.rows, N = f.cols;
    std::vector<Harmonik> F(M, Harmonik(N));
    for (int y = 0; y < M; ++y) {
        for (int x = 0; x < N; ++x) F[y][x] = f.at<double>(y, x);
        fft1D(F[y], false);   // satırlar
    }
    Harmonik sutun(M);
    for (int x = 0; x < N; ++x) {   // sütunlar
        for (int y = 0; y < M; ++y) sutun[y] = F[y][x];
        fft1D(sutun, false);
        for (int y = 0; y < M; ++y) F[y][x] = sutun[y];
    }
    cv::Mat H(M, N, CV_64FC2);
    for (int y = 0; y < M; ++y)
        for (int x = 0; x < N; ++x) H.at<cv::Vec2d>(y, x) = {F[y][x].real(), F[y][x].imag()};
    return H;
}

// Ters 2B DFT: aynı ayrışım, ters FFT ile. Gerçek kısım döner (CV_64F).
inline cv::Mat idft2D(const cv::Mat& H) {
    CV_Assert(H.type() == CV_64FC2);
    const int M = H.rows, N = H.cols;
    std::vector<Harmonik> F(M, Harmonik(N));
    for (int y = 0; y < M; ++y) {
        for (int x = 0; x < N; ++x) {
            cv::Vec2d v = H.at<cv::Vec2d>(y, x);
            F[y][x] = {v[0], v[1]};
        }
        fft1D(F[y], true);
    }
    Harmonik sutun(M);
    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < M; ++y) sutun[y] = F[y][x];
        fft1D(sutun, true);
        for (int y = 0; y < M; ++y) F[y][x] = sutun[y];
    }
    cv::Mat r(M, N, CV_64F);
    for (int y = 0; y < M; ++y)
        for (int x = 0; x < N; ++x) r.at<double>(y, x) = F[y][x].real();
    return r;
}

// Dört çeyreğin yerini değiştirir: sıfır frekans (DC) ortaya gelir.
inline cv::Mat merkezle(const cv::Mat& m) {
    cv::Mat r = m.clone();
    int cx = r.cols / 2, cy = r.rows / 2;
    cv::Mat q0(r, {0, 0, cx, cy}), q1(r, {cx, 0, cx, cy}), q2(r, {0, cy, cx, cy}), q3(r, {cx, cy, cx, cy}), t;
    q0.copyTo(t);
    q3.copyTo(q0);
    t.copyTo(q3);
    q1.copyTo(t);
    q2.copyTo(q1);
    t.copyTo(q2);
    return r;
}

// Harmonik matrisinin genliği |F(u, v)|, CV_64F
inline cv::Mat genlik2D(const cv::Mat& H) {
    std::vector<cv::Mat> p;
    cv::split(H, p);
    cv::Mat g;
    cv::magnitude(p[0], p[1], g);
    return g;
}

// Görüntülemek için: log(1 + |F|), merkezlenmiş, 0..255. Ortak bir üst sınır verilirse
// farklı spektrumlar aynı ölçekte gösterilir (kıyaslama için).
inline cv::Mat spektrumGorseli(const cv::Mat& H, double ustSinir = -1) {
    cv::Mat g = genlik2D(H) + 1.0, l;
    cv::log(g, l);
    l = merkezle(l);
    double mx = ustSinir;
    if (mx <= 0) cv::minMaxLoc(l, nullptr, &mx);
    cv::Mat u8;
    l.convertTo(u8, CV_8U, 255.0 / mx);
    return u8;
}

inline double logSpektrumUstSiniri(const cv::Mat& H) {
    cv::Mat g = genlik2D(H) + 1.0, l;
    cv::log(g, l);
    double mx;
    cv::minMaxLoc(l, nullptr, &mx);
    return mx;
}

// Merkezden uzaklığı r'den büyük olan frekansların enerji payı (yüksek frekans enerjisi, DC hariç)
inline double yuksekFrekansPayi(const cv::Mat& H, double r) {
    cv::Mat g = merkezle(genlik2D(H));
    double top = 0, yuksek = 0;
    int cx = g.cols / 2, cy = g.rows / 2;
    for (int y = 0; y < g.rows; ++y)
        for (int x = 0; x < g.cols; ++x) {
            if (x == cx && y == cy) continue;   // DC
            double e = g.at<double>(y, x) * g.at<double>(y, x);
            top += e;
            if (std::hypot(x - cx, y - cy) > r) yuksek += e;
        }
    return yuksek / top;
}

// ===========================================================================
// 5. Görüntü gürültüleri
// ===========================================================================
// Gauss gürültüsü: her piksele ortalaması 0, standart sapması 'sigma' olan normal
// dağılımlı sayı eklenir, sonuç 0..255'e kırpılır. Parametre: gürültü kuvveti (sigma).
inline cv::Mat gaussGurultusu(const cv::Mat& gri, double sigma, unsigned tohum = 11) {
    std::mt19937 rng(tohum);
    std::normal_distribution<double> d(0.0, sigma);
    cv::Mat r(gri.size(), CV_8U);
    for (int y = 0; y < gri.rows; ++y)
        for (int x = 0; x < gri.cols; ++x)
            r.at<uchar>(y, x) = cv::saturate_cast<uchar>(gri.at<uchar>(y, x) + d(rng));
    return r;
}

// Tuz-biber gürültüsü: piksellerin 'oran' kadarı rastgele seçilir, yarısı 255 (tuz),
// yarısı 0 (biber) yapılır. Parametre: gürültü oranı [0, 1].
inline cv::Mat tuzBiberGurultusu(const cv::Mat& gri, double oran, unsigned tohum = 13) {
    if (oran < 0 || oran > 1) throw std::invalid_argument("tuz-biber orani [0, 1] olmali");
    std::mt19937 rng(tohum);
    std::uniform_real_distribution<double> d(0.0, 1.0);
    cv::Mat r = gri.clone();
    for (int y = 0; y < r.rows; ++y)
        for (int x = 0; x < r.cols; ++x) {
            double u = d(rng);
            if (u < oran / 2)
                r.at<uchar>(y, x) = 255;
            else if (u < oran)
                r.at<uchar>(y, x) = 0;
        }
    return r;
}

// ===========================================================================
// 6. Benzerlik / hata ölçütleri (görüntüler CV_8U veya CV_64F)
// ===========================================================================
inline cv::Mat cift(const cv::Mat& m) {
    cv::Mat d;
    m.convertTo(d, CV_64F);
    return d;
}

// Sıfır ortalamalı normalize çapraz korelasyon:
// ZMNCC = sum((a - ort_a)(b - ort_b)) / sqrt(sum(a - ort_a)^2 sum(b - ort_b)^2),  -1..1
inline double zmncc(const cv::Mat& a8, const cv::Mat& b8) {
    cv::Mat a = cift(a8), b = cift(b8);
    a -= cv::mean(a)[0];
    b -= cv::mean(b)[0];
    double p = a.dot(b), q = std::sqrt(a.dot(a) * b.dot(b));
    return q > 0 ? p / q : 0.0;
}

inline double mse(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat d = cift(a) - cift(b);
    return d.dot(d) / d.total();
}

inline double mae(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat d = cv::abs(cift(a) - cift(b));
    return cv::mean(d)[0];
}

inline double psnr(const cv::Mat& a, const cv::Mat& b) {
    double m = mse(a, b);
    return m > 0 ? 10 * std::log10(255.0 * 255.0 / m) : INFINITY;
}

// SSIM (Wang ve diğ., 2004): 11x11, sigma = 1.5 Gauss penceresi, C1 = (0.01*255)^2, C2 = (0.03*255)^2.
// Parlaklık, kontrast ve yapı benzerliğinin çarpımı; yerel pencerelerin ortalaması. -1..1
inline double ssim(const cv::Mat& a8, const cv::Mat& b8) {
    const double C1 = 6.5025, C2 = 58.5225;
    cv::Mat a = cift(a8), b = cift(b8);
    auto g = [](const cv::Mat& m) {
        cv::Mat r;
        cv::GaussianBlur(m, r, {11, 11}, 1.5);
        return r;
    };
    cv::Mat ma = g(a), mb = g(b);
    cv::Mat sa = g(a.mul(a)) - ma.mul(ma), sb = g(b.mul(b)) - mb.mul(mb), sab = g(a.mul(b)) - ma.mul(mb);
    cv::Mat pay = (2 * ma.mul(mb) + C1).mul(2 * sab + C2);
    cv::Mat payda = (ma.mul(ma) + mb.mul(mb) + C1).mul(sa + sb + C2);
    cv::Mat s;
    cv::divide(pay, payda, s);
    return cv::mean(s)[0];
}

// ===========================================================================
// 7. Frekans uzayı filtreleri
// ===========================================================================
// D(u, v): merkezlenmiş spektrumda merkeze uzaklık. Maske merkezlenmiş düzende kurulur,
// sonra DFT düzenine çevrilir (merkezle, iki kez uygulanınca geri döner).
//   ideal  : keskin kesim (1 veya 0)
//   gauss  : yumuşak kesim, H = exp(-D^2 / (2 D0^2)); halkalanma (ringing) yapmaz
// tip: "alcak", "yuksek", "bant_geciren", "bant_durduran"
inline cv::Mat filtreMaskesi(cv::Size boyut, const std::string& tip, bool ideal, double d0, double d1 = 0) {
    cv::Mat m(boyut, CV_64F);
    int cx = boyut.width / 2, cy = boyut.height / 2;
    for (int y = 0; y < boyut.height; ++y)
        for (int x = 0; x < boyut.width; ++x) {
            double D = std::hypot(x - cx, y - cy);
            double alcak0, alcak1;   // d0 ve d1 yarıçaplı alçak geçiren değerleri
            if (ideal) {
                alcak0 = D <= d0 ? 1 : 0;
                alcak1 = D <= d1 ? 1 : 0;
            } else {
                alcak0 = std::exp(-D * D / (2 * d0 * d0));
                alcak1 = d1 > 0 ? std::exp(-D * D / (2 * d1 * d1)) : 0;
            }
            double h;
            if (tip == "alcak")
                h = alcak0;
            else if (tip == "yuksek")
                h = 1 - alcak0;
            else if (tip == "bant_geciren")
                h = alcak1 - alcak0;   // d0 < D < d1 arası
            else if (tip == "bant_durduran")
                h = 1 - (alcak1 - alcak0);
            else
                throw std::invalid_argument("bilinmeyen filtre: " + tip);
            m.at<double>(y, x) = h;
        }
    return merkezle(m);   // DFT düzenine
}

inline cv::Mat maskeUygula(const cv::Mat& H, const cv::Mat& maske) {
    std::vector<cv::Mat> p;
    cv::split(H, p);
    p[0] = p[0].mul(maske);
    p[1] = p[1].mul(maske);
    cv::Mat r;
    cv::merge(p, r);
    return r;
}

// CV_64F görüntüyü 0..255'e kırparak CV_8U yapar (parlaklık bilgisi korunur)
inline cv::Mat sekizBit(const cv::Mat& d, double kayma = 0) {
    cv::Mat r;
    d.convertTo(r, CV_8U, 1.0, kayma);
    return r;
}

// Kenar gücü: Sobel gradyan büyüklüğünün ortalaması
inline double kenarGucu(const cv::Mat& gri) {
    cv::Mat f = cift(gri), gx, gy, m;
    cv::Sobel(f, gx, CV_64F, 1, 0);
    cv::Sobel(f, gy, CV_64F, 0, 1);
    cv::magnitude(gx, gy, m);
    return cv::mean(m)[0];
}

// ===========================================================================
// 8. Grafik ve görsel yardımcıları
// ===========================================================================
struct Seri {
    Sinyal y;
    cv::Scalar renk;
    std::string ad;
    int kalinlik = 2;
    bool nokta = false;   // true: çizgi yerine her örnek nokta olarak çizilir (NaN olanlar atlanır)
};

// Eksenli çizgi grafiği. x ekseni: x0 + i * dx (ör. zaman: dx = 1 / fs)
inline cv::Mat cizgiGrafik(const std::vector<Seri>& seriler, const std::string& baslik, const std::string& xAd,
                           const std::string& yAd, double x0 = 0, double dx = 1, cv::Size boyut = {900, 330},
                           bool cubuk = false) {
    cv::Mat g(boyut, CV_8UC3, cv::Scalar(255, 255, 255));
    const int sol = 64, sag = 16, ust = 34, alt = 46;
    const int W = boyut.width - sol - sag, H = boyut.height - ust - alt;
    double mn = 1e300, mx = -1e300;
    size_t n = 0;
    for (const auto& s : seriler) {
        for (double e : s.y) {
            if (std::isnan(e)) continue;
            mn = std::min(mn, e);
            mx = std::max(mx, e);
        }
        n = std::max(n, s.y.size());
    }
    if (cubuk) mn = std::min(mn, 0.0);
    if (mx - mn < 1e-12) mx = mn + 1;
    double pay = (mx - mn) * 0.05;
    mn -= cubuk ? 0 : pay;
    mx += pay;
    auto px = [&](double i) { return sol + static_cast<int>(W * i / std::max<size_t>(n - 1, 1)); };
    auto py = [&](double v) { return ust + static_cast<int>(H * (mx - v) / (mx - mn)); };
    // ızgara ve eksen yazıları
    for (int i = 0; i <= 4; ++i) {
        double v = mn + (mx - mn) * i / 4;
        int y = py(v);
        cv::line(g, {sol, y}, {sol + W, y}, {225, 225, 225}, 1);
        if (std::abs(v) < 1e-5 * (mx - mn)) v = 0;
        cv::putText(g, fmt("%.3g", v), {4, y + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {60, 60, 60}, 1, cv::LINE_AA);
    }
    for (int i = 0; i <= 8; ++i) {
        double idx = (n - 1) * i / 8.0;
        int x = px(idx);
        cv::line(g, {x, ust}, {x, ust + H}, {235, 235, 235}, 1);
        cv::putText(g, fmt("%.3g", x0 + idx * dx), {x - 12, ust + H + 16}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {60, 60, 60},
                    1, cv::LINE_AA);
    }
    if (mn < 0 && mx > 0) cv::line(g, {sol, py(0)}, {sol + W, py(0)}, {150, 150, 150}, 1);
    cv::rectangle(g, {sol, ust}, {sol + W, ust + H}, {120, 120, 120}, 1);
    for (const auto& s : seriler) {
        if (s.nokta) {
            for (size_t i = 0; i < s.y.size(); ++i)
                if (!std::isnan(s.y[i])) cv::circle(g, {px(i), py(s.y[i])}, 3, s.renk, cv::FILLED, cv::LINE_AA);
        } else if (cubuk) {
            for (size_t i = 0; i < s.y.size(); ++i)
                cv::line(g, {px(i), py(0)}, {px(i), py(s.y[i])}, s.renk, s.kalinlik, cv::LINE_AA);
        } else {
            std::vector<cv::Point> p;
            for (size_t i = 0; i < s.y.size(); ++i) p.push_back({px(i), py(s.y[i])});
            cv::polylines(g, p, false, s.renk, s.kalinlik, cv::LINE_AA);
        }
    }
    // açıklama
    int lx = sol + 8, ly = ust + 14;
    for (const auto& s : seriler) {
        if (s.ad.empty()) continue;
        if (s.nokta)
            cv::circle(g, {lx + 11, ly - 4}, 3, s.renk, cv::FILLED, cv::LINE_AA);
        else
            cv::line(g, {lx, ly - 4}, {lx + 22, ly - 4}, s.renk, 3);
        cv::putText(g, s.ad, {lx + 28, ly}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 0, 0}, 1, cv::LINE_AA);
        ly += 17;
    }
    cv::putText(g, baslik, {sol, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 1, cv::LINE_AA);
    cv::putText(g, xAd, {sol + W / 2 - 40, boyut.height - 8}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
    cv::putText(g, yAd, {4, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.4, {0, 0, 0}, 1, cv::LINE_AA);
    return g;
}

// Grafikleri alt alta birleştirir
inline cv::Mat altAlta(const std::vector<cv::Mat>& v) {
    int w = 0;
    for (const auto& m : v) w = std::max(w, m.cols);
    std::vector<cv::Mat> h;
    for (const auto& m : v) {
        cv::Mat b;
        if (m.channels() == 1)
            cv::cvtColor(m, b, cv::COLOR_GRAY2BGR);
        else
            b = m;
        cv::copyMakeBorder(b, b, 0, 0, 0, w - b.cols, cv::BORDER_CONSTANT, {255, 255, 255});
        h.push_back(b);
    }
    cv::Mat r;
    cv::vconcat(h, r);
    return r;
}

// Başlıklı görüntü kutusu (gri veya renkli)
inline cv::Mat kutu(const cv::Mat& m, const std::string& yazi, int boyut = 256) {
    cv::Mat b, r;
    if (m.channels() == 1)
        cv::cvtColor(m, b, cv::COLOR_GRAY2BGR);
    else
        b = m;
    cv::resize(b, r, {boyut, boyut}, 0, 0, cv::INTER_NEAREST);
    cv::copyMakeBorder(r, r, 26, 6, 4, 4, cv::BORDER_CONSTANT, {255, 255, 255});
    cv::putText(r, yazi, {6, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
    return r;
}

// Kutuları sütun sayısına göre ızgara halinde dizer
inline cv::Mat izgara(const std::vector<cv::Mat>& v, int sutun) {
    std::vector<cv::Mat> satirlar;
    for (size_t i = 0; i < v.size(); i += sutun) {
        std::vector<cv::Mat> s;
        for (size_t j = i; j < i + sutun; ++j)
            s.push_back(j < v.size() ? v[j] : cv::Mat(v[0].size(), v[0].type(), cv::Scalar(255, 255, 255)));
        cv::Mat h;
        cv::hconcat(s, h);
        satirlar.push_back(h);
    }
    cv::Mat r;
    cv::vconcat(satirlar, r);
    return r;
}

// ===========================================================================
// Test görüntüleri (Görev 7-10)
// ===========================================================================
// 1. Sentetik: siyah zemin üzerinde beyaz kare (spektrumu bilinen sinc deseni)
inline cv::Mat kareResmi() {
    cv::Mat m = cv::Mat::zeros(256, 256, CV_8U);
    cv::rectangle(m, {96, 96}, {159, 159}, cv::Scalar(255), cv::FILLED);
    return m;
}

// 2. Gerçek fotoğraf: veri/kahve.png (scikit-image coffee, CC0), ortadan kare kırpılıp
//    256 x 256 gri tona çevrilir (DFT için boyut 2'nin kuvveti)
inline cv::Mat fotografResmi(const std::string& veriKlasoru) {
    cv::Mat r = cv::imread(veriKlasoru + "/kahve.png", cv::IMREAD_GRAYSCALE);
    if (r.empty()) throw std::runtime_error(veriKlasoru + "/kahve.png okunamadi");
    int s = std::min(r.rows, r.cols);
    cv::Mat k = r(cv::Rect((r.cols - s) / 2, (r.rows - s) / 2, s, s)), o;
    cv::resize(k, o, {256, 256}, 0, 0, cv::INTER_AREA);
    return o;
}

}  // namespace fo
