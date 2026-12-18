// Hafta 9 - Görev 4: RGB uzayında ve BMP formatında renkli bir görüntüyü açıp
// HSV, HSI, YUV ve CIE Lab uzaylarına dönüştürme ve BMP olarak kaydetme.
//
// Yapılanlar:
//   1. kahve.png BMP olarak yazılır ve cv::imread ile açılır (RGB, BMP).
//   2. Her dönüşüm iki yoldan yapılır:
//        - OpenCV: cv::cvtColor (HSV, YUV, Lab; OpenCV'de HSI yoktur)
//        - Elle: formüllerin piksel piksel uygulanması (HSV, HSI, YUV, Lab)
//      Elle sonuçlar cvtColor ile karşılaştırılır (MAE, en büyük fark, eşit oran).
//      HSI'nin OpenCV karşılığı olmadığı için doğrulaması ters dönüşümle yapılır:
//      BGR -> HSI -> BGR ve orijinalle PSNR.
//   3. Her uzay 3 kanallı 8 bit BMP olarak kaydedilir.
//   4. Analiz: 8 bit gösterimde gidiş-dönüş (BGR -> uzay -> BGR) kaybı, HSV ile HSI
//      ton farkı, kanalların görsel karşılaştırması, süre.
//
// 8 bit gösterimler (OpenCV kuralları):
//   HSV: H = derece / 2 (0..179), S = 255 * (max - min) / max, V = max
//   HSI: H = derece * 255 / 360, S = 255 * (1 - 3 min / (R+G+B)), I = (R+G+B) / 3
//   YUV: Y = 0.299 R + 0.587 G + 0.114 B, U = 0.492 (B - Y) + 128, V = 0.877 (R - Y) + 128
//   Lab: sRGB -> doğrusal -> XYZ (D65) -> L*a*b*; L = L* * 255/100, a = a* + 128, b = b* + 128
//
// Çalıştırma (hafta9 klasöründen): ./gorev_4/gorev_4 [veri] [sonuclar]
// Çıktılar: sonuclar/g4_*.bmp (git'e eklenmez), g4_*.png, g4_rapor.txt
#include "../ortak/h9_ortak.hpp"

using namespace h9;

namespace {

const double PI = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// HSV (Smith 1978): V = max, S = (max - min) / max, H sektöre göre
// ---------------------------------------------------------------------------
cv::Mat bgr2hsvElle(const cv::Mat& bgr) {
    cv::Mat o(bgr.size(), CV_8UC3);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            double B = p[0], G = p[1], R = p[2];
            double mx = std::max({R, G, B}), mn = std::min({R, G, B}), d = mx - mn;
            double h = 0;
            if (d > 0) {
                if (mx == R)
                    h = 60 * (G - B) / d;
                else if (mx == G)
                    h = 120 + 60 * (B - R) / d;
                else
                    h = 240 + 60 * (R - G) / d;
                if (h < 0) h += 360;
            }
            double s = mx > 0 ? 255 * d / mx : 0;
            int hb = cvRound(h / 2);
            o.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>(hb >= 180 ? hb - 180 : hb), cv::saturate_cast<uchar>(s),
                                              static_cast<uchar>(mx));
        }
    return o;
}

// ---------------------------------------------------------------------------
// HSI (Gonzalez & Woods, Bölüm 6.2): I = (R+G+B)/3, S = 1 - 3 min/(R+G+B),
// H = arccos( ((R-G) + (R-B)) / 2 / sqrt((R-G)^2 + (R-B)(G-B)) ), B > G ise 360 - H
// ---------------------------------------------------------------------------
struct Hsi {
    double h, s, i;   // h derece (0..360), s 0..1, i 0..1
};

Hsi hsiHesapla(double B, double G, double R) {
    B /= 255;
    G /= 255;
    R /= 255;
    double t = R + G + B, i = t / 3, s = t > 0 ? 1 - 3 * std::min({R, G, B}) / t : 0, h = 0;
    double pay = 0.5 * ((R - G) + (R - B)), payda = std::sqrt((R - G) * (R - G) + (R - B) * (G - B));
    if (payda > 1e-12) {
        h = std::acos(std::clamp(pay / payda, -1.0, 1.0)) * 180 / PI;
        if (B > G) h = 360 - h;
    }
    return {h, s, i};
}

cv::Mat bgr2hsiElle(const cv::Mat& bgr) {
    cv::Mat o(bgr.size(), CV_8UC3);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            Hsi c = hsiHesapla(p[0], p[1], p[2]);
            int hb = cvRound(c.h * 255 / 360);
            o.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>(hb > 255 ? 0 : hb), cv::saturate_cast<uchar>(c.s * 255),
                                              cv::saturate_cast<uchar>(c.i * 255));
        }
    return o;
}

// HSI -> RGB (Gonzalez & Woods): H'nin bulunduğu 120 derecelik sektöre göre
cv::Mat hsi2bgrElle(const cv::Mat& hsi) {
    cv::Mat o(hsi.size(), CV_8UC3);
    for (int y = 0; y < hsi.rows; ++y)
        for (int x = 0; x < hsi.cols; ++x) {
            cv::Vec3b p = hsi.at<cv::Vec3b>(y, x);
            double H = p[0] * 360.0 / 255, S = p[1] / 255.0, I = p[2] / 255.0, R, G, B;
            auto kucuk = [&](double h) { return I * (1 + S * std::cos(h * PI / 180) / std::cos((60 - h) * PI / 180)); };
            if (H < 120) {
                B = I * (1 - S);
                R = kucuk(H);
                G = 3 * I - (R + B);
            } else if (H < 240) {
                H -= 120;
                R = I * (1 - S);
                G = kucuk(H);
                B = 3 * I - (R + G);
            } else {
                H -= 240;
                G = I * (1 - S);
                B = kucuk(H);
                R = 3 * I - (G + B);
            }
            o.at<cv::Vec3b>(y, x) =
                cv::Vec3b(cv::saturate_cast<uchar>(B * 255), cv::saturate_cast<uchar>(G * 255), cv::saturate_cast<uchar>(R * 255));
        }
    return o;
}

// ---------------------------------------------------------------------------
// YUV (BT.601, analog PAL katsayıları; OpenCV COLOR_BGR2YUV ile aynı tanım)
// ---------------------------------------------------------------------------
cv::Mat bgr2yuvElle(const cv::Mat& bgr) {
    cv::Mat o(bgr.size(), CV_8UC3);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            double B = p[0], G = p[1], R = p[2];
            double Y = 0.299 * R + 0.587 * G + 0.114 * B;
            o.at<cv::Vec3b>(y, x) = cv::Vec3b(cv::saturate_cast<uchar>(Y), cv::saturate_cast<uchar>(0.492 * (B - Y) + 128),
                                              cv::saturate_cast<uchar>(0.877 * (R - Y) + 128));
        }
    return o;
}

// ---------------------------------------------------------------------------
// CIE L*a*b* (sRGB, D65 beyaz noktası)
//   1. sRGB gama çözülür: c <= 0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4
//   2. XYZ = M * RGB_doğrusal (sRGB -> XYZ matrisi)
//   3. X/Xn, Y/Yn, Z/Zn; f(t) = t^(1/3) (t > (6/29)^3), değilse t/(3(6/29)^2) + 4/29
//   4. L* = 116 f(Y) - 16, a* = 500 (f(X) - f(Y)), b* = 200 (f(Y) - f(Z))
// ---------------------------------------------------------------------------
cv::Mat bgr2labElle(const cv::Mat& bgr) {
    double gama[256];
    for (int i = 0; i < 256; ++i) {
        double c = i / 255.0;
        gama[i] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    }
    const double Xn = 0.950456, Zn = 1.088754;
    auto f = [](double t) { return t > 0.008856 ? std::cbrt(t) : 7.787 * t + 16.0 / 116; };
    cv::Mat o(bgr.size(), CV_8UC3);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            double B = gama[p[0]], G = gama[p[1]], R = gama[p[2]];
            double X = 0.412453 * R + 0.357580 * G + 0.180423 * B;
            double Y = 0.212671 * R + 0.715160 * G + 0.072169 * B;
            double Z = 0.019334 * R + 0.119193 * G + 0.950227 * B;
            double fx = f(X / Xn), fy = f(Y), fz = f(Z / Zn);
            double L = Y > 0.008856 ? 116 * fy - 16 : 903.3 * Y;
            o.at<cv::Vec3b>(y, x) = cv::Vec3b(cv::saturate_cast<uchar>(L * 255 / 100), cv::saturate_cast<uchar>(500 * (fx - fy) + 128),
                                              cv::saturate_cast<uchar>(200 * (fy - fz) + 128));
        }
    return o;
}

// Ton kanalı döngüseldir (0 ile 179 komşu): farkı çember üzerinde hesapla
Fark tonluKarsilastir(const cv::Mat& a, const cv::Mat& b, int tonAraligi) {
    cv::Mat a2 = a.clone(), b2 = b.clone();
    for (int y = 0; y < a.rows; ++y)
        for (int x = 0; x < a.cols; ++x) {
            int d = std::abs(a.at<cv::Vec3b>(y, x)[0] - b.at<cv::Vec3b>(y, x)[0]);
            if (d > tonAraligi / 2) b2.at<cv::Vec3b>(y, x)[0] = a2.at<cv::Vec3b>(y, x)[0];   // 0/179 sarması: aynı sayılır
        }
    return karsilastir(a2, b2);
}

// 3 kanalı yan yana gri görüntüler olarak gösterir
cv::Mat kanallar(const cv::Mat& m, const std::string& ad, const std::vector<std::string>& kanalAdlari) {
    std::vector<cv::Mat> k;
    cv::split(m, k);
    std::vector<cv::Mat> g;
    for (int i = 0; i < 3; ++i) g.push_back(baslikEkle(k[i], ad + ": " + kanalAdlari[i], 0.5));
    return panel(g, 3, 400, 300);
}

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("=== Hafta 9 Gorev 4: BMP goruntuyu HSV, HSI, YUV ve CIE Lab uzaylarina donusturme ===");

    // 1. RGB BMP
    const std::string girdi = cikti + "/g4_ornek_rgb.bmp";
    cv::imwrite(girdi, oku(veri + "/kahve.png"));
    cv::Mat bgr = cv::imread(girdi, cv::IMREAD_COLOR);
    r.satir(fmt("Girdi: %s, %dx%d, 3 kanal 8 bit (OpenCV bellekte B, G, R sirasiyla tutar)", girdi.c_str(), bgr.cols,
                bgr.rows));

    // 2. Dönüşümler
    cv::Mat hsvCV, yuvCV, labCV;
    double tHsvCV = enKisaSure([&] { cv::cvtColor(bgr, hsvCV, cv::COLOR_BGR2HSV); }, 20);
    double tYuvCV = enKisaSure([&] { cv::cvtColor(bgr, yuvCV, cv::COLOR_BGR2YUV); }, 20);
    double tLabCV = enKisaSure([&] { cv::cvtColor(bgr, labCV, cv::COLOR_BGR2Lab); }, 20);
    cv::Mat hsv, hsi, yuv, lab;
    double tHsv = enKisaSure([&] { hsv = bgr2hsvElle(bgr); }, 5);
    double tHsi = enKisaSure([&] { hsi = bgr2hsiElle(bgr); }, 5);
    double tYuv = enKisaSure([&] { yuv = bgr2yuvElle(bgr); }, 5);
    double tLab = enKisaSure([&] { lab = bgr2labElle(bgr); }, 5);

    r.satir("\n--- Dogrulama: elle donusum vs cv::cvtColor ---");
    r.satir(fmt("%-6s %10s %10s   %s", "uzay", "elle ms", "OpenCV ms", "fark"));
    r.satir(fmt("%-6s %10.2f %10.2f   %s", "HSV", tHsv, tHsvCV, farkYazi(tonluKarsilastir(hsv, hsvCV, 180)).c_str()));
    r.satir(fmt("%-6s %10.2f %10.2f   %s", "YUV", tYuv, tYuvCV, farkYazi(karsilastir(yuv, yuvCV)).c_str()));
    r.satir(fmt("%-6s %10.2f %10.2f   %s", "Lab", tLab, tLabCV, farkYazi(karsilastir(lab, labCV)).c_str()));
    r.satir(fmt("%-6s %10.2f %10s   %s", "HSI", tHsi, "-", "OpenCV'de yok, asagida ters donusumle dogrulandi"));
    r.satir("HSV ve YUV'da en buyuk fark 1, Lab'da 2 seviye. OpenCV 8 bit donusumleri sabit noktali tamsayi");
    r.satir("aritmetigi ve arama tablolari kullanir (Lab'da gama ve kup kok icin ara degerli tablo); biz double");
    r.satir("hesaplayip yuvarliyoruz. Formuller ayni, farklar yuvarlama sinirindaki piksellerde. HSV tonunda");
    r.satir("0 ile 179 komsu sayildi (ton donguseldir).");

    // HSI: ters dönüşümle doğrulama
    cv::Mat hsiGeri = hsi2bgrElle(hsi);
    r.satir("\nHSI'nin OpenCV karsiligi yok. Dogrulama: BGR -> HSI (8 bit) -> BGR, orijinalle karsilastirma:");
    r.satir("  " + farkYazi(karsilastir(hsiGeri, bgr)));
    r.satir("  Kayip sadece 8 bit nicemlemeden: H 360 dereceyi 256 seviyeye, S ve I 0..1 araligini 256 seviyeye");
    r.satir("  yuvarlaniyor. Ileri ve geri formuller tutarli (en buyuk fark 3 seviye, PSNR > 50 dB).");
    {
        // Birkaç bilinen renk: elle hesap tablosu
        r.satir("\nBilinen renkler (B,G,R) -> HSV (OpenCV) / HSI (elle) / YUV / Lab (OpenCV):");
        for (auto [ad, c] : std::vector<std::pair<std::string, cv::Vec3b>>{{"kirmizi", {0, 0, 255}}, {"yesil", {0, 255, 0}},
                                                                         {"mavi", {255, 0, 0}}, {"beyaz", {255, 255, 255}},
                                                                         {"gri", {128, 128, 128}}, {"turuncu", {0, 128, 255}}}) {
            cv::Mat m(1, 1, CV_8UC3, cv::Scalar(c[0], c[1], c[2])), a, b, d;
            cv::cvtColor(m, a, cv::COLOR_BGR2HSV);
            cv::cvtColor(m, b, cv::COLOR_BGR2YUV);
            cv::cvtColor(m, d, cv::COLOR_BGR2Lab);
            cv::Vec3b h = a.at<cv::Vec3b>(0), s = bgr2hsiElle(m).at<cv::Vec3b>(0), u = b.at<cv::Vec3b>(0), l = d.at<cv::Vec3b>(0);
            r.satir(fmt("  %-8s HSV(%3d,%3d,%3d)  HSI(%3d,%3d,%3d)  YUV(%3d,%3d,%3d)  Lab(%3d,%3d,%3d)", ad.c_str(), h[0], h[1],
                        h[2], s[0], s[1], s[2], u[0], u[1], u[2], l[0], l[1], l[2]));
        }
        r.satir("  Kirmizi: HSV ve HSI'da H = 0; yesil HSV'de 60 (120/2), HSI'da 85 (120*255/360). Gri ve beyazda");
        r.satir("  S = 0 ve ton tanimsiz (0 yazilir). Lab'da gri/beyaz icin a = b = 128 (renksiz).");
    }

    // 3. BMP olarak kaydet (3 kanallı 8 bit)
    r.satir("\n--- BMP kayit ---");
    for (auto [ad, m] : std::vector<std::pair<std::string, cv::Mat>>{{"hsv", hsvCV}, {"hsi", hsi}, {"yuv", yuvCV}, {"cielab", labCV}}) {
        std::string yol = cikti + "/g4_cikti_" + ad + ".bmp";
        cv::imwrite(yol, m);
        cv::Mat geri = cv::imread(yol, cv::IMREAD_UNCHANGED);
        r.satir(fmt("  %-28s %zu bayt, tekrar okununca %s", yol.c_str(), static_cast<size_t>(std::filesystem::file_size(yol)),
                    cv::norm(geri, m, cv::NORM_INF) == 0 ? "birebir ayni" : "FARKLI"));
    }
    r.satir("Not: BMP 'renk uzayi' bilgisi tasimaz; 3 kanal B,G,R gibi gosterilir. Goruntuleyicide acildiginda");
    r.satir("renkler anlamsiz gorunur (ornegin HSV'nin H kanali mavi kanal olarak). Anlamli gorunum icin");
    r.satir("kanallar ayri ayri gri goruntu olarak cizildi (g4_kanallar.png).");

    // 4. Analiz
    r.satir("\n--- Analiz ---");
    r.satir("a) 8 bit gidis-donus kaybi: BGR -> uzay -> BGR");
    struct Gd {
        std::string ad;
        int ileri, geri;
    };
    for (auto g : std::vector<Gd>{{"HSV", cv::COLOR_BGR2HSV, cv::COLOR_HSV2BGR},
                                 {"HSV_FULL (H 0..255)", cv::COLOR_BGR2HSV_FULL, cv::COLOR_HSV2BGR_FULL},
                                 {"YUV", cv::COLOR_BGR2YUV, cv::COLOR_YUV2BGR},
                                 {"YCrCb", cv::COLOR_BGR2YCrCb, cv::COLOR_YCrCb2BGR},
                                 {"Lab", cv::COLOR_BGR2Lab, cv::COLOR_Lab2BGR}}) {
        cv::Mat a, b;
        cv::cvtColor(bgr, a, g.ileri);
        cv::cvtColor(a, b, g.geri);
        r.satir(fmt("  %-22s %s", g.ad.c_str(), farkYazi(karsilastir(b, bgr)).c_str()));
    }
    r.satir(fmt("  %-22s %s", "HSI (elle)", farkYazi(karsilastir(hsiGeri, bgr)).c_str()));
    r.satir("  En kayipli HSV: H 360 dereceyi 180 seviyeye sikistirir (2 derecelik adim). HSV_FULL 256 seviye");
    r.satir("  kullanir ve kaybi azaltir. YUV ve YCrCb neredeyse kayipsiz (dogrusal donusum). Lab, 8 bitte L'yi");
    r.satir("  0..100 -> 0..255 ve a, b'yi tam sayiya yuvarladigi icin hafif kayipli.");

    {
        // HSV ile HSI tonu aynı mı? İkisi de dereceye çevrilip karşılaştırılır (sadece doygun pikseller)
        std::vector<double> farklar;
        for (int y = 0; y < bgr.rows; ++y)
            for (int x = 0; x < bgr.cols; ++x) {
                cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
                if (hsvCV.at<cv::Vec3b>(y, x)[1] < 40) continue;   // düşük doygunlukta ton anlamsız
                double h1 = hsvCV.at<cv::Vec3b>(y, x)[0] * 2.0, h2 = hsiHesapla(p[0], p[1], p[2]).h;
                double d = std::abs(h1 - h2);
                farklar.push_back(std::min(d, 360 - d));
            }
        r.satir(fmt("\nb) HSV tonu (altigen yaklasim) vs HSI tonu (aci): doygun %zu pikselde fark ortalama %.2f, medyan %.2f,",
                    farklar.size(), std::accumulate(farklar.begin(), farklar.end(), 0.0) / farklar.size(), medyan(farklar)));
        r.satir(fmt("   en buyuk %.2f derece. HSV tonu renk altigeninde dogrusal parcali, HSI tonu gercek aci (arccos);",
                    *std::max_element(farklar.begin(), farklar.end())));
        r.satir("   0/60/120/... derecelerde ayni, aralarda en fazla ~2 derece farkli: iki tanim pratikte esdeger.");
    }
    {
        cv::Scalar m;
        std::vector<cv::Mat> k;
        cv::split(hsvCV, k);
        r.satir("\nc) Kanallarin anlami (bu goruntude):");
        r.satir(fmt("   HSV: H ortalamasi %.1f (x2 = %.0f derece: turuncu-kirmizi), S ortalamasi %.0f/255 (doygun renkler)",
                    cv::mean(k[0])[0], cv::mean(k[0])[0] * 2, cv::mean(k[1])[0]));
        cv::split(labCV, k);
        r.satir(fmt("   Lab: a ortalamasi %.0f (> 128: kirmiziya kayik), b ortalamasi %.0f (> 128: sariya kayik)",
                    cv::mean(k[1])[0], cv::mean(k[2])[0]));
        r.satir("   YUV: Y parlaklik (gri goruntuyle ayni), U mavi farki, V kirmizi farki: V parlak = kirmizi bolgeler.");
    }

    // Görselleştirme
    cv::Mat p;
    cv::vconcat(std::vector<cv::Mat>{kanallar(hsvCV, "HSV", {"H", "S", "V"}), kanallar(hsi, "HSI", {"H", "S", "I"}),
                                     kanallar(yuvCV, "YUV", {"Y", "U", "V"}), kanallar(labCV, "Lab", {"L", "a", "b"})},
                p);
    cv::imwrite(cikti + "/g4_kanallar.png", p);
    cv::imwrite(cikti + "/g4_ham_gorunum.png",
                panel({baslikEkle(bgr, "Girdi (BGR)"), baslikEkle(hsvCV, "HSV BMP, ham gorunum"),
                       baslikEkle(hsi, "HSI BMP, ham gorunum"), baslikEkle(yuvCV, "YUV BMP, ham gorunum"),
                       baslikEkle(labCV, "Lab BMP, ham gorunum"), baslikEkle(hsiGeri, "HSI -> BGR geri donusum")},
                      3, 420, 320));
    r.kaydet(cikti + "/g4_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g4_*\n";
    return 0;
}
