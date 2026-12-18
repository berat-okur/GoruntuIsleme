// Hafta 9 - Görev 5: RGB uzayında insan tenini ayırt edip ten olmayan bölgeleri tam
// kırmızı gösterme; aynı işi daha uygun uzaylarda (YCbCr ve HSV) yapma.
//
// Yapılanlar:
//   1. Test görüntüsü: Monk Skin Tone (MST) ölçeğinin 10 ten tonu (Google, 2022,
//      CC-BY 4.0), üç aydınlatmada (loş 0.6, normal 1.0, parlak 1.25), hücre içinde
//      soldan sağa gölgelenme ve Gauss gürültüsü (sigma = 4). Altında ten olmayan
//      yamalar: kahve.png'den masa, kırmızı fincan, kahve köpüğü, tabak ve düz
//      renkler. Hangi pikselin ten olduğu bilindiği için doğruluk ölçülebilir.
//      İsteğe bağlı: komut satırından kendi fotoğrafınız verilebilir.
//   2. Üç kural (ten = kural sağlanıyor, değilse piksel tam kırmızı (0,0,255) yapılır):
//        RGB   : Kovac ve ark. (2003), gün ışığı kuralı
//                R > 95, G > 40, B > 20, max - min > 15, |R - G| > 15, R > G, R > B
//        YCbCr : Chai ve Ngan (1999): 133 <= Cr <= 173, 77 <= Cb <= 127
//        HSV   : Sobottka ve Pitas (1998): 0 <= H <= 50 derece, 0.23 <= S <= 0.68
//                (OpenCV 8 bit: H 0..25, S 59..173), ayrıca V >= 40 (çok karanlık değil)
//      YCbCr ve HSV dönüşümleri cv::cvtColor ile; kurallar elle piksel piksel uygulanır.
//      Doğrulama: aynı kurallar OpenCV ile maske olarak (cv::inRange) da hesaplanır.
//   3. Ölçüm: her ton ve aydınlatma için doğru tespit oranı (TPR), ten olmayan
//      yamalarda ve bütün kahve.png'de yanlış alarm oranı (FPR).
//   4. Parametre analizi: Cr alt sınırı, HSV S üst sınırı, kuralların birleşimi ve
//      morfolojik açma.
//
// Çalıştırma (hafta9 klasöründen): ./gorev_5/gorev_5 [veri] [sonuclar] [kendi_fotografiniz.jpg]
// Çıktılar: sonuclar/g5_*.png, g5_rapor.txt
#include "../ortak/h9_ortak.hpp"

using namespace h9;

namespace {

const cv::Vec3b KIRMIZI(0, 0, 255);

// Monk Skin Tone ölçeği (açıktan koyuya), https://skintone.google
const char* MST_HEX[10] = {"f6ede4", "f3e7db", "f7ead0", "eadaba", "d7bd96",
                           "a07e56", "825c43", "604134", "3a312a", "292420"};

cv::Vec3b hexBgr(const std::string& h) {
    int r = std::stoi(h.substr(0, 2), nullptr, 16), g = std::stoi(h.substr(2, 2), nullptr, 16),
        b = std::stoi(h.substr(4, 2), nullptr, 16);
    return cv::Vec3b(static_cast<uchar>(b), static_cast<uchar>(g), static_cast<uchar>(r));
}

// ---------------------------------------------------------------------------
// Kurallar: tek piksel
// ---------------------------------------------------------------------------
bool tenRgb(cv::Vec3b p) {
    int B = p[0], G = p[1], R = p[2];
    int mx = std::max({R, G, B}), mn = std::min({R, G, B});
    return R > 95 && G > 40 && B > 20 && (mx - mn) > 15 && std::abs(R - G) > 15 && R > G && R > B;
}

struct YcbcrSinir {
    int crAlt = 133, crUst = 173, cbAlt = 77, cbUst = 127;
};
// OpenCV YCrCb sırası: kanal 0 = Y, 1 = Cr, 2 = Cb
bool tenYcbcr(cv::Vec3b ycrcb, const YcbcrSinir& s = {}) {
    int Cr = ycrcb[1], Cb = ycrcb[2];
    return Cr >= s.crAlt && Cr <= s.crUst && Cb >= s.cbAlt && Cb <= s.cbUst;
}

struct HsvSinir {
    int hUst = 25, sAlt = 59, sUst = 173, vAlt = 40;
};
bool tenHsv(cv::Vec3b hsv, const HsvSinir& s = {}) {
    int H = hsv[0], S = hsv[1], V = hsv[2];
    return H <= s.hUst && S >= s.sAlt && S <= s.sUst && V >= s.vAlt;
}

// ---------------------------------------------------------------------------
// Görüntü düzeyi: maske (255 = ten) ve kırmızı boyalı sonuç
// ---------------------------------------------------------------------------
cv::Mat maskeRgb(const cv::Mat& bgr) {
    cv::Mat m(bgr.size(), CV_8U);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) m.at<uchar>(y, x) = tenRgb(bgr.at<cv::Vec3b>(y, x)) ? 255 : 0;
    return m;
}

cv::Mat maskeYcbcr(const cv::Mat& bgr, const YcbcrSinir& s = {}) {
    cv::Mat ycc, m(bgr.size(), CV_8U);
    cv::cvtColor(bgr, ycc, cv::COLOR_BGR2YCrCb);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) m.at<uchar>(y, x) = tenYcbcr(ycc.at<cv::Vec3b>(y, x), s) ? 255 : 0;
    return m;
}

cv::Mat maskeHsv(const cv::Mat& bgr, const HsvSinir& s = {}) {
    cv::Mat hsv, m(bgr.size(), CV_8U);
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) m.at<uchar>(y, x) = tenHsv(hsv.at<cv::Vec3b>(y, x), s) ? 255 : 0;
    return m;
}

// Ten olmayan her piksel tam kırmızı
cv::Mat kirmiziBoya(const cv::Mat& bgr, const cv::Mat& maske) {
    cv::Mat o = bgr.clone();
    o.setTo(cv::Scalar(KIRMIZI[0], KIRMIZI[1], KIRMIZI[2]), maske == 0);
    return o;
}

// ---------------------------------------------------------------------------
// Test görüntüsü
// ---------------------------------------------------------------------------
struct TestGoruntu {
    cv::Mat bgr, tenMaske;                       // tenMaske: 255 = gerçekten ten
    std::vector<std::vector<cv::Rect>> hucre;    // [aydınlatma][ton]
    std::vector<std::pair<std::string, cv::Rect>> tenDegil;
};

const double ISIK[3] = {0.6, 1.0, 1.25};
const char* ISIK_AD[3] = {"los (x0.6)", "normal (x1.0)", "parlak (x1.25)"};

TestGoruntu testGoruntusu(const cv::Mat& kahve) {
    const int H = 80, A = 10, sol = 10, ust = 10;
    TestGoruntu t;
    t.bgr = cv::Mat(ust + 4 * (H + A) + 10, sol + 10 * (H + A) + 10, CV_8UC3, cv::Scalar(150, 140, 120));   // gri-mavi zemin
    t.tenMaske = cv::Mat::zeros(t.bgr.size(), CV_8U);
    t.hucre.assign(3, {});
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 10; ++k) {
            cv::Rect r(sol + k * (H + A), ust + a * (H + A), H, H);
            cv::Vec3b c = hexBgr(MST_HEX[k]);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < H; ++x) {
                    double golge = 0.85 + 0.25 * x / (H - 1.0);   // soldan sağa 0.85 -> 1.10: yuvarlak yüzey gibi
                    for (int ch = 0; ch < 3; ++ch)
                        t.bgr.at<cv::Vec3b>(r.y + y, r.x + x)[ch] = cv::saturate_cast<uchar>(c[ch] * ISIK[a] * golge);
                }
            t.tenMaske(r).setTo(255);
            t.hucre[a].push_back(r);
        }
    // Ten olmayan yamalar (4. satır): kahve.png'den gerçek dokular ve düz renkler
    int y4 = ust + 3 * (H + A);
    std::vector<std::pair<std::string, cv::Rect>> kaynak = {{"masa (ahsap)", {500, 250, H, H}},
                                                           {"kirmizi fincan", {190, 200, H, H}},
                                                           {"kahve kopugu", {250, 110, H, H}},
                                                           {"kirmizi tabak", {100, 280, H, H}}};
    int k = 0;
    for (auto& [ad, kr] : kaynak) {
        cv::Rect r(sol + k * (H + A), y4, H, H);
        kahve(kr).copyTo(t.bgr(r));
        t.tenDegil.push_back({ad, r});
        ++k;
    }
    for (auto& [ad, renk] : std::vector<std::pair<std::string, cv::Scalar>>{{"gok mavisi", {235, 206, 135}},
                                                                            {"yesil", {60, 160, 60}},
                                                                            {"sari", {40, 220, 240}},
                                                                            {"beyaz", {245, 245, 245}},
                                                                            {"gri", {128, 128, 128}},
                                                                            {"siyah", {20, 20, 20}}}) {
        cv::Rect r(sol + k * (H + A), y4, H, H);
        t.bgr(r).setTo(renk);
        t.tenDegil.push_back({ad, r});
        ++k;
    }
    // Kamera gürültüsü
    cv::Mat g(t.bgr.size(), CV_32FC3), f;
    cv::RNG rng(5);
    rng.fill(g, cv::RNG::NORMAL, 0, 4);
    t.bgr.convertTo(f, CV_32FC3);
    cv::Mat(f + g).convertTo(t.bgr, CV_8UC3);
    return t;
}

double oran(const cv::Mat& maske, const cv::Rect& r) { return 100.0 * cv::countNonZero(maske(r)) / r.area(); }

struct Basari {
    double tpr, fprYama, fprKahve;
};

Basari basari(const cv::Mat& maskeTest, const TestGoruntu& t, const cv::Mat& maskeKahve) {
    cv::Mat tp = maskeTest & t.tenMaske;
    double tpr = 100.0 * cv::countNonZero(tp) / cv::countNonZero(t.tenMaske);
    double fp = 0, n = 0;
    for (auto& [ad, r] : t.tenDegil) {
        fp += cv::countNonZero(maskeTest(r));
        n += r.area();
    }
    return {tpr, 100.0 * fp / n, 100.0 * cv::countNonZero(maskeKahve) / maskeKahve.total()};
}

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    std::string kendi = argVeya(argc, argv, 3, "");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("=== Hafta 9 Gorev 5: ten tespiti (RGB, YCbCr, HSV), ten olmayan bolgeler tam kirmizi ===");

    cv::Mat kahve = oku(veri + "/kahve.png");
    TestGoruntu t = testGoruntusu(kahve);
    cv::imwrite(cikti + "/g5_test_goruntusu.png", t.bgr);
    r.satir(fmt("Test goruntusu %dx%d: 10 MST ten tonu x 3 aydinlatma (%d ten pikseli) + 10 ten olmayan yama.",
                t.bgr.cols, t.bgr.rows, cv::countNonZero(t.tenMaske)));
    r.satir("Ten tonlari: Monk Skin Tone olcegi (Google 2022, CC-BY 4.0), acik (1) -> koyu (10).");
    r.satir("Ikinci goruntu kahve.png: hic insan teni yok, her tespit yanlis alarm (ahsap ve kahve tene cok benzer).");

    // ---------------------------------------------------------------------
    // 1. Üç kural, kırmızı boyama
    // ---------------------------------------------------------------------
    struct Kural {
        std::string ad;
        std::function<cv::Mat(const cv::Mat&)> maske;
    };
    std::vector<Kural> kurallar = {{"RGB (Kovac)", [](const cv::Mat& m) { return maskeRgb(m); }},
                                   {"YCbCr (Chai-Ngan)", [](const cv::Mat& m) { return maskeYcbcr(m); }},
                                   {"HSV (Sobottka-Pitas)", [](const cv::Mat& m) { return maskeHsv(m); }}};
    std::vector<cv::Mat> testSonuc, kahveSonuc;
    std::vector<cv::Mat> maskelerTest, maskelerKahve;
    for (auto& k : kurallar) {
        maskelerTest.push_back(k.maske(t.bgr));
        maskelerKahve.push_back(k.maske(kahve));
        testSonuc.push_back(kirmiziBoya(t.bgr, maskelerTest.back()));
        kahveSonuc.push_back(kirmiziBoya(kahve, maskelerKahve.back()));
    }

    // Doğrulama: aynı kurallar OpenCV fonksiyonlarıyla (inRange / karşılaştırma) maske olarak
    {
        cv::Mat ycc, hsv, mY, mH;
        cv::cvtColor(t.bgr, ycc, cv::COLOR_BGR2YCrCb);
        cv::inRange(ycc, cv::Scalar(0, 133, 77), cv::Scalar(255, 173, 127), mY);
        cv::cvtColor(t.bgr, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, cv::Scalar(0, 59, 40), cv::Scalar(25, 173, 255), mH);
        std::vector<cv::Mat> c;
        cv::split(t.bgr, c);
        cv::Mat B, G, R, mx, mn, dRG;
        c[0].convertTo(B, CV_16S);
        c[1].convertTo(G, CV_16S);
        c[2].convertTo(R, CV_16S);
        cv::max(R, cv::max(G, B), mx);
        cv::min(R, cv::min(G, B), mn);
        dRG = cv::abs(R - G);
        cv::Mat mR = (R > 95) & (G > 40) & (B > 20) & ((mx - mn) > 15) & (dRG > 15) & (R > G) & (R > B);
        r.satir("\nDogrulama: piksel dongusuyle uygulanan kurallar vs OpenCV maske islemleri (cv::inRange, Mat karsilastirma):");
        r.satir(fmt("  RGB   farkli piksel: %d", cv::countNonZero(mR != maskelerTest[0])));
        r.satir(fmt("  YCbCr farkli piksel: %d", cv::countNonZero(mY != maskelerTest[1])));
        r.satir(fmt("  HSV   farkli piksel: %d", cv::countNonZero(mH != maskelerTest[2])));
    }

    // ---------------------------------------------------------------------
    // 2. Ölçüm
    // ---------------------------------------------------------------------
    r.satir("\n--- Ton ve aydinlatmaya gore dogru tespit orani (%) ---");
    std::string bas = fmt("%-22s %-15s", "kural", "aydinlatma");
    for (int k = 0; k < 10; ++k) bas += fmt(" %5s", fmt("MST%d", k + 1).c_str());
    r.satir(bas);
    std::vector<Vektor> tonSeri(3, Vektor(10, 0));
    for (size_t i = 0; i < kurallar.size(); ++i)
        for (int a = 0; a < 3; ++a) {
            std::string s = fmt("%-22s %-15s", kurallar[i].ad.c_str(), ISIK_AD[a]);
            for (int k = 0; k < 10; ++k) {
                double v = oran(maskelerTest[i], t.hucre[a][k]);
                s += fmt(" %5.0f", v);
                tonSeri[i][k] += v / 3;
            }
            r.satir(s);
        }
    r.satir("\nTon olmayan yamalarda yanlis alarm orani (%):");
    bas = fmt("%-22s", "kural");
    for (auto& [ad, rr] : t.tenDegil) bas += fmt(" %9.9s", ad.c_str());
    r.satir(bas);
    for (size_t i = 0; i < kurallar.size(); ++i) {
        std::string s = fmt("%-22s", kurallar[i].ad.c_str());
        for (auto& [ad, rr] : t.tenDegil) s += fmt(" %9.0f", oran(maskelerTest[i], rr));
        r.satir(s);
    }
    r.satir(fmt("\n%-22s %10s %16s %18s", "OZET", "TPR (%)", "FPR yamalar (%)", "FPR kahve.png (%)"));
    for (size_t i = 0; i < kurallar.size(); ++i) {
        Basari b = basari(maskelerTest[i], t, maskelerKahve[i]);
        r.satir(fmt("%-22s %10.1f %16.1f %18.1f", kurallar[i].ad.c_str(), b.tpr, b.fprYama, b.fprKahve));
    }
    {
        std::vector<std::string> kat;
        for (int k = 0; k < 10; ++k) kat.push_back(fmt("MST%d", k + 1));
        cv::imwrite(cikti + "/g5_ton_grafigi.png",
                    cubukGrafik(kat, tonSeri, {"RGB", "YCbCr", "HSV"},
                                "Ten tonuna gore dogru tespit orani (%), 3 aydinlatmanin ortalamasi", 0, 100, {1000, 420}));
    }
    // Tonların YCbCr ve HSV değerleri: neden bazıları kaçıyor?
    {
        r.satir("\nTonlarin renk uzayi degerleri (normal isik, golgesiz):");
        r.satir(fmt("%-6s %-15s %5s %8s %6s %6s %5s %5s %5s", "ton", "R,G,B", "R-G", "max-min", "Cr", "Cb", "H", "S", "V"));
        for (int k = 0; k < 10; ++k) {
            cv::Vec3b c = hexBgr(MST_HEX[k]);
            cv::Mat m(1, 1, CV_8UC3, cv::Scalar(c[0], c[1], c[2])), ycc, hsv;
            cv::cvtColor(m, ycc, cv::COLOR_BGR2YCrCb);
            cv::cvtColor(m, hsv, cv::COLOR_BGR2HSV);
            cv::Vec3b y = ycc.at<cv::Vec3b>(0), h = hsv.at<cv::Vec3b>(0);
            int mx = std::max({c[0], c[1], c[2]}), mn = std::min({c[0], c[1], c[2]});
            r.satir(fmt("MST%-3d %3d,%3d,%3d     %5d %8d %6d %6d %5d %5d %5d", k + 1, c[2], c[1], c[0], c[2] - c[1], mx - mn,
                        y[1], y[2], h[0], h[1], h[2]));
        }
    }
    r.satir("\nYorum:");
    r.satir("- RGB kurali R > 95 sarti yuzunden en koyu tonlari (MST 9-10) hic, MST 8'i normal isikta kismen");
    r.satir("  buluyor; los isikta orta tonlar da (MST 5-7) R > 95 altina dusup kaciyor. Cok acik tonlarda (MST 1-3)");
    r.satir("  |R - G| > 15 sarti saglanmiyor (R - G = 9..13). Isik degisimine en hassas kural, TPR %30.8.");
    r.satir("- YCbCr parlakligi (Y) ayri kanalda tuttugu icin orta tonlari (MST 5-8) los, normal ve parlak isikta");
    r.satir("  esit iyi buluyor; en yuksek TPR (%63.4). Parlak isikta acik tonlar 255'te kirpilir, renk farki");
    r.satir("  (Cr) kaybolur ve kacar: kirpilma her renk uzayinda bilgiyi yok eder.");
    r.satir("- HSV doygunluk araligi (0.23-0.68) cok acik tonlari (S < 59) ve doygun kirmizilari disarida birakir.");
    r.satir("- Hicbir sabit esik butun tonlari kapsamiyor: en acik ve en koyu tonlar her kuralda zayif. Bu,");
    r.satir("  sabit esikli ten tespitinin bilinen bir sinirlamasidir (adil olmayan sonuc verebilir).");
    r.satir("- Ahsap masa ve kahve tene cok benzer renktedir: her kural kahve.png'de yanlis alarm veriyor.");
    r.satir("  Renk tek basina 'ten' ile 'ten rengi nesne'yi ayiramaz; sekil veya hareket bilgisi gerekir");
    r.satir("  (Hafta9_Odev gorev 1: hareketli ROI icinde ten tespiti).");

    // ---------------------------------------------------------------------
    // 3. Parametre analizi
    // ---------------------------------------------------------------------
    r.satir("\n--- Parametre analizi ---");
    r.satir("a) YCbCr Cr alt siniri (Cr ust 173, Cb 77..127):");
    r.satir(fmt("%10s %10s %16s %18s", "Cr alt", "TPR", "FPR yamalar", "FPR kahve.png"));
    for (int c = 125; c <= 145; c += 4) {
        YcbcrSinir s;
        s.crAlt = c;
        Basari b = basari(maskeYcbcr(t.bgr, s), t, maskeYcbcr(kahve, s));
        r.satir(fmt("%10d %10.1f %16.1f %18.1f%s", c, b.tpr, b.fprYama, b.fprKahve, c == 133 ? "   <- Chai-Ngan" : ""));
    }
    r.satir("   Alt sinir dusunce acik tonlar yakalanir ama ahsap/kahve yanlis alarmlari artar: TPR ile FPR arasinda");
    r.satir("   denge. 133 bu dengenin ortasinda.");

    r.satir("\nb) HSV doygunluk ust siniri (H 0..25, S alt 59, V >= 40):");
    r.satir(fmt("%10s %10s %16s %18s %16s", "S ust", "TPR", "FPR yamalar", "FPR kahve.png", "kirmizi fincan"));
    for (int su : {150, 173, 200, 255}) {
        HsvSinir s;
        s.sUst = su;
        cv::Mat mt = maskeHsv(t.bgr, s);
        Basari b = basari(mt, t, maskeHsv(kahve, s));
        r.satir(fmt("%10d %10.1f %16.1f %18.1f %15.0f%%%s", su, b.tpr, b.fprYama, b.fprKahve, oran(mt, t.tenDegil[1].second),
                    su == 173 ? "   <- 0.68" : ""));
    }
    r.satir("   S ust siniri kaldirilinca (255) doygun kirmizi fincan ve tabak ten sayilir: ten hicbir zaman cok");
    r.satir("   doygun degildir. Ilk surumumuzdeki HSV kurali (S 40..255) bu yuzden fincani ten buluyordu.");

    r.satir("\nc) Kurallarin birlesimi ve morfolojik acma (5x5 elips):");
    r.satir(fmt("%-28s %10s %16s %18s", "yontem", "TPR", "FPR yamalar", "FPR kahve.png"));
    {
        cv::Mat ker = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
        auto ac = [&](const cv::Mat& m) {
            cv::Mat o;
            cv::morphologyEx(m, o, cv::MORPH_OPEN, ker);
            return o;
        };
        cv::Mat yT = maskelerTest[1], hT = maskelerTest[2], yK = maskelerKahve[1], hK = maskelerKahve[2];
        for (auto [ad, mt, mk] : std::vector<std::tuple<std::string, cv::Mat, cv::Mat>>{
                 {"YCbCr", yT, yK}, {"YCbCr VE HSV", yT & hT, yK & hK}, {"YCbCr VEYA HSV", yT | hT, yK | hK},
                 {"YCbCr + acma", ac(yT), ac(yK)}, {"YCbCr VE HSV + acma", ac(yT & hT), ac(yK & hK)}}) {
            Basari b = basari(mt, t, mk);
            r.satir(fmt("%-28s %10.1f %16.1f %18.1f", ad.c_str(), b.tpr, b.fprYama, b.fprKahve));
        }
    }
    r.satir("   VE: yanlis alarmlar azalir ama iki kuralin da kacirdigi tonlar kaybolur. VEYA tersini yapar.");
    r.satir("   Acma (asinma + genisleme) tek tuk pikselleri siler: yamalardaki yanlis alarm 16.8 -> 9.3. Ama esige");
    r.satir("   yakin tonlarda dogru tespit de gurultu yuzunden benek benek oldugu icin TPR de duser (63.4 -> 44.9).");
    r.satir("   En temiz sonuc YCbCr VE HSV + acma (yamalarda %0.1 yanlis alarm), bedeli dusuk TPR.");

    // ---------------------------------------------------------------------
    // 4. Görseller
    // ---------------------------------------------------------------------
    cv::Mat gercek = kirmiziBoya(t.bgr, t.tenMaske);
    cv::imwrite(cikti + "/g5_test_sonuclari.png",
                panel({baslikEkle(t.bgr, "Test goruntusu (ust 3 satir: 10 ten tonu x 3 isik)", 0.5),
                       baslikEkle(gercek, "Beklenen (gercek ten maskesi)", 0.5), baslikEkle(testSonuc[0], "RGB kurali", 0.5),
                       baslikEkle(testSonuc[1], "YCbCr kurali", 0.5), baslikEkle(testSonuc[2], "HSV kurali", 0.5)},
                      1, 940, 420));
    cv::imwrite(cikti + "/g5_kahve_sonuclari.png",
                panel({baslikEkle(kahve, "kahve.png (insan teni yok)"), baslikEkle(kahveSonuc[0], "RGB"),
                       baslikEkle(kahveSonuc[1], "YCbCr"), baslikEkle(kahveSonuc[2], "HSV")},
                      2, 620, 440));
    if (!kendi.empty()) {
        cv::Mat k = cv::imread(kendi, cv::IMREAD_COLOR);
        if (k.empty()) {
            r.satir("\nVerilen fotograf okunamadi: " + kendi);
        } else {
            std::vector<cv::Mat> g = {baslikEkle(k, "Girdi")};
            for (auto& kr : kurallar) g.push_back(baslikEkle(kirmiziBoya(k, kr.maske(k)), kr.ad));
            cv::imwrite(cikti + "/g5_kendi_fotograf.png", panel(g, 2, 620, 480));
            r.satir("\nKendi fotografiniz islendi: " + cikti + "/g5_kendi_fotograf.png");
        }
    }
    r.kaydet(cikti + "/g5_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g5_*\n";
    return 0;
}
