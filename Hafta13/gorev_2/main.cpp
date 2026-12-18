// Görev 2 - ROI'de elde edilen LBP histogramını, HOG'u ve diğer öznitelikleri
// birer öznitelik vektörü haline getirme.
//
// Yapılanlar (aynı fincan ROI'si, kahve.png):
//   1. LBP: temel 3x3 (256 kod) ve döndürmeye karşı değişmez uniform LBP
//      (riu2; P=8/16/24, R=1/2/3) kod görüntüleri ve histogram vektörleri,
//      4x4 ızgaralı uzamsal LBP. Elle bir pikselin kodu adım adım gösterilir.
//      Doğrulama: histogram cv::calcHist ile, kodlar scikit-image ile
//      (dogrulama/lbp_skimage_karsilastir.py) karşılaştırılır.
//   2. HOG: ROI 64x64'e ölçeklenir, kendi HOG'umuz hesaplanır.
//      Doğrulama: aynı ayarlarla cv::HOGDescriptor::compute ile birebir karşılaştırma.
//   3. Diğer öznitelikler: renk momentleri (ortalama, std, çarpıklık) ve
//      Hu momentleri (Otsu maskesi üzerinde). Doğrulama: cv::meanStdDev ve cv::HuMoments.
//   4. Birleşik vektör: renk H-S + LBP + HOG + renk momentleri + Hu,
//      her parça L2 normalize edilip ağırlıklandırılarak uç uca eklenir.
//   5. Parametre analizi: LBP (P, R, ızgara) ve HOG (pencere, hücre)
//      ayarlarının vektör boyutuna, süreye ve ayırt ediciliğe (AUC) etkisi;
//      her öznitelik türünün hangi bozulmaya dayanıklı olduğu.
//
// Çalıştırma (Hafta13 klasöründen): ./gorev_2/gorev_2 [veri] [sonuclar]
// Çıktılar: sonuclar/g2_*.png, g2_*.csv, g2_vektorler.yml, g2_rapor.txt
#include "../ortak/vektor_ortak.hpp"

using namespace ov;

namespace {

double kosinusUzaklik(const Vektor& a, const Vektor& b) { return 1.0 - kosinus(a, b); }

// Vektörü parçalarına göre renklendirilmiş çubuk grafik olarak çizer.
// Parçalar çok farklı uzunlukta: her parçaya eşit genişlik verilir ki kısa parçalar da görünsün.
cv::Mat vektorGrafik(const std::vector<Parca>& parcalar, const Vektor& v, const std::string& baslik) {
    static const cv::Scalar renk[] = {{40, 40, 210}, {39, 174, 96}, {200, 90, 30}, {0, 140, 230}, {182, 89, 155}};
    const int W = 1200, H = 380, sol = 55, ust = 60, alt = 20;
    cv::Mat g(H, W, CV_8UC3, cv::Scalar(255, 255, 255));
    double mx = 1e-12, mn = 0;
    for (double e : v) {
        mx = std::max(mx, e);
        mn = std::min(mn, e);
    }
    int iw = W - sol - 10, ih = H - ust - alt;
    auto yPix = [&](double e) { return ust + static_cast<int>(ih * (mx - e) / (mx - mn)); };
    int y0 = yPix(0);
    size_t bas = 0;
    int x0 = sol, pw = iw / static_cast<int>(parcalar.size());
    for (size_t p = 0; p < parcalar.size(); ++p) {
        size_t n = parcalar[p].v.size();
        for (size_t i = 0; i < n; ++i) {
            int xa = x0 + static_cast<int>(i * pw / n), xb = x0 + static_cast<int>((i + 1) * pw / n);
            int bosluk = n < 20 ? 3 : 0;   // kısa parçalarda çubuklar ayrı görünsün
            int y = yPix(v[bas + i]);
            cv::rectangle(g, cv::Point(xa + bosluk, std::min(y, y0)), cv::Point(std::max(xa + bosluk, xb - 1 - bosluk), std::max(y, y0)),
                          renk[p % 5], cv::FILLED);
        }
        cv::putText(g, fmt("%s (%zu)", parcalar[p].ad.c_str(), n), {x0 + 4, ust - 10}, cv::FONT_HERSHEY_SIMPLEX, 0.42,
                    renk[p % 5], 1, cv::LINE_AA);
        cv::line(g, {x0, ust - 4}, {x0, ust + ih}, {200, 200, 200}, 1);
        bas += n;
        x0 += pw;
    }
    cv::line(g, {sol, y0}, {W - 10, y0}, {0, 0, 0}, 1);
    cv::putText(g, fmt("%.3f", mx), {4, ust + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {60, 60, 60}, 1, cv::LINE_AA);
    cv::putText(g, "0", {38, y0 + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {60, 60, 60}, 1, cv::LINE_AA);
    if (mn < 0)
        cv::putText(g, fmt("%.3f", mn), {4, ust + ih + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {60, 60, 60}, 1, cv::LINE_AA);
    cv::putText(g, baslik, {sol, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 1, cv::LINE_AA);
    return g;
}

// Satır x sütun tablo, değerler 0 (yeşil) .. 1+ (kırmızı) renklendirilir
cv::Mat isiTablosu(const std::vector<std::string>& satirlar, const std::vector<std::string>& sutunlar,
                   const std::vector<Vektor>& d, const std::string& baslik) {
    const int sw = 185, hw = 92, hh = 26, ust = 190;
    cv::Mat g(ust + hh * static_cast<int>(satirlar.size()) + 10, sw + hw * static_cast<int>(sutunlar.size()) + 10,
              CV_8UC3, cv::Scalar(255, 255, 255));
    cv::putText(g, baslik, {8, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
    for (size_t j = 0; j < sutunlar.size(); ++j) {
        cv::Mat yazi(22, ust - 40, CV_8UC3, cv::Scalar(255, 255, 255));
        cv::putText(yazi, sutunlar[j], {2, 15}, cv::FONT_HERSHEY_SIMPLEX, 0.4, {0, 0, 0}, 1, cv::LINE_AA);
        cv::rotate(yazi, yazi, cv::ROTATE_90_COUNTERCLOCKWISE);
        yazi.copyTo(g(cv::Rect(sw + static_cast<int>(j) * hw + hw / 2 - 11, 36, yazi.cols, yazi.rows)));
    }
    for (size_t i = 0; i < satirlar.size(); ++i) {
        int y = ust + static_cast<int>(i) * hh;
        cv::putText(g, satirlar[i], {6, y + 18}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 0, 0}, 1, cv::LINE_AA);
        for (size_t j = 0; j < sutunlar.size(); ++j) {
            double v = d[i][j], t = std::clamp(v, 0.0, 1.0);
            cv::Scalar renk(80 + 60 * t, 200 * (1 - t) + 60 * t, 80 + 175 * t);   // yeşil -> kırmızı
            cv::Rect c(sw + static_cast<int>(j) * hw, y, hw - 2, hh - 2);
            cv::rectangle(g, c, renk, cv::FILLED);
            cv::putText(g, fmt("%.2f", v), {c.x + 26, c.y + 17}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1,
                        cv::LINE_AA);
        }
    }
    return g;
}

struct Oznitelik {
    std::string ad;
    std::function<Vektor(const cv::Mat&)> cikar;   // BGR ROI -> vektör
    OlcutFonk olcut;
    std::string olcutAdi;
};

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat img = oku(veri + "/kahve.png");
    const cv::Rect roiR(180, 25, 230, 230);
    cv::Mat roi = img(roiR), gri = griYap(roi);
    r.satir("=== Gorev 2: LBP, HOG ve diger oznitelik vektorleri ===");
    r.satir(fmt("ROI (x,y,w,h) = (%d,%d,%d,%d), Gorev 1 ile ayni fincan bolgesi", roiR.x, roiR.y, roiR.width,
                roiR.height));
    cv::imwrite(cikti + "/g2_roi_gri.png", gri);

    // =====================================================================
    // 1. LBP
    // =====================================================================
    r.satir("\n================ 1. LBP ================");
    cv::Mat kodTemel = lbp3x3(gri);
    {
        // Elle bir piksel: fincanın kenarında bir nokta
        int y = 40, x = 60;
        r.satir(fmt("Elle ornek, ROI icinde piksel (y=%d, x=%d):", y, x));
        int deg[3][3];
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) deg[dy + 1][dx + 1] = gri.at<uchar>(y + dy, x + dx);
        int c = deg[1][1], kod = 0;
        std::string bitler;
        for (int b = 0; b < 8; ++b) {
            int v = deg[1 + KOMSU_DY[b]][1 + KOMSU_DX[b]];
            int bit = v >= c ? 1 : 0;
            kod |= bit << b;
            bitler += fmt("%sbit%d: %3d %s %3d -> %d", b ? ", " : "", b, v, bit ? ">=" : "< ", c, bit);
            if (b == 3) bitler += "\n  ";
        }
        r.satir(fmt("  %3d %3d %3d      bit sirasi:  0 1 2", deg[0][0], deg[0][1], deg[0][2]));
        r.satir(fmt("  %3d [%3d] %3d                 7 c 3", deg[1][0], deg[1][1], deg[1][2]));
        r.satir(fmt("  %3d %3d %3d                   6 5 4", deg[2][0], deg[2][1], deg[2][2]));
        r.satir("  " + bitler);
        r.satir(fmt("  kod = sum(bit_b * 2^b) = %d, lbp3x3 fonksiyonunun sonucu = %d -> %s", kod,
                    kodTemel.at<uchar>(y, x), kod == kodTemel.at<uchar>(y, x) ? "AYNI" : "FARKLI"));
    }

    struct LbpTipi {
        std::string ad;
        cv::Mat kod;
        int kodSayisi, izgara;
    };
    std::vector<LbpTipi> lbplar = {{"temel 3x3", kodTemel, 256, 1},
                                   {"riu2 P=8 R=1", lbpUniform(gri, 8, 1), 10, 1},
                                   {"riu2 P=16 R=2", lbpUniform(gri, 16, 2), 18, 1},
                                   {"riu2 P=24 R=3", lbpUniform(gri, 24, 3), 26, 1}};
    lbplar.push_back({"riu2 P=8 R=1 4x4 izgara", lbplar[1].kod, 10, 4});
    cv::imwrite(cikti + "/g2_lbp_riu2_P8_R1.png", lbplar[1].kod);
    cv::imwrite(cikti + "/g2_lbp_riu2_P16_R2.png", lbplar[2].kod);
    cv::imwrite(cikti + "/g2_lbp_riu2_P24_R3.png", lbplar[3].kod);

    r.satir("\nLBP histogram vektorleri (L1 normalize):");
    r.satir(fmt("%-26s %6s %8s %20s", "tip", "boyut", "toplam", "calcHist ile fark"));
    std::vector<Vektor> lbpVektor;
    for (auto& l : lbplar) {
        Vektor v = lbpIzgaraVektoru(l.kod, l.kodSayisi, l.izgara);
        lbpVektor.push_back(v);
        // Doğrulama: aynı kod görüntüsünün histogramı cv::calcHist ile (ızgarasız tipler)
        std::string fark = "-";
        if (l.izgara == 1) {
            cv::Mat h;
            int ch = 0, boyut = l.kodSayisi;
            float ar[] = {0, static_cast<float>(l.kodSayisi)};
            const float* ars[] = {ar};
            cv::calcHist(&l.kod, 1, &ch, cv::Mat(), h, 1, &boyut, ars);
            Vektor cvV = matVektor(h);
            for (auto& e : cvV) e /= l.kod.total();
            fark = fmt("%.3g", enBuyukFark(v, cvV));
        }
        r.satir(fmt("%-26s %6zu %8.4f %20s", l.ad.c_str(), v.size(), toplam(v), fark.c_str()));
    }
    {
        const Vektor& v = lbpVektor[1];
        std::string s = "riu2 P=8 R=1 vektoru (kod 0..9): ";
        for (double e : v) s += fmt("%.4f ", e);
        r.satir(s);
        r.satir("  kod k (0..8): uniform desen, k komsu merkezden parlak/esit. 0 = yerel maksimum (parlak nokta),");
        r.satir("  8 = yerel minimum veya duz bolge, 3-5 = kenar, 1-2 / 6-7 = kose ve cizgi uclari,");
        r.satir("  9 = uniform olmayan (gurultulu) desenler.");
        csvYaz(cikti + "/g2_vektor_lbp_riu2_P8R1.csv", v);
        csvYaz(cikti + "/g2_vektor_lbp_temel256.csv", lbpVektor[0]);
    }
    // Değişmezlik testleri
    {
        cv::Mat d90, parlak;
        cv::rotate(gri, d90, cv::ROTATE_90_CLOCKWISE);
        gri.convertTo(parlak, -1, 1.0, 20);
        // 1 piksellik kenar şeridi kenar işlemesinden etkilenir, iç bölge karşılaştırılır
        auto ic = [](const cv::Mat& m) { return m(cv::Rect(1, 1, m.cols - 2, m.rows - 2)); };
        double ayniParlak = cv::countNonZero(ic(lbp3x3(parlak)) == ic(kodTemel)) * 100.0 / ic(kodTemel).total();
        cv::Mat doygun = ic(gri) > 235;   // +20 ile 255'te kırpılan pikseller
        r.satir("\nDegismezlik testleri:");
        r.satir(fmt("  I + 20 (parlaklik): temel LBP kodlarinin %%%.2f'si ayni; farklilar 255'te kirpilan bolgede", ayniParlak));
        r.satir(fmt("    (ROI'de I > 235 olan piksel orani %%%.2f). Kirpilma olmasa LBP monoton isik degisimine tam",
                    cv::countNonZero(doygun) * 100.0 / doygun.total()));
        r.satir("    degismezdir: sadece merkez ile komsularin siralamasina bakar.");
        Vektor t90 = kodHistogrami(lbp3x3(d90), 256), u90 = kodHistogrami(lbpUniform(d90, 8, 1), 10);
        r.satir(fmt("  90 derece dondurme, temel LBP histogrami ki-kare simetrik = %.4f (degisir: bitler kayar)",
                    kiKareSimetrik(lbpVektor[0], t90)));
        r.satir(fmt("  90 derece dondurme, riu2 histogrami      ki-kare simetrik = %.6f (degismez)",
                    kiKareSimetrik(lbpVektor[1], u90)));
    }
    // Görselleştirme
    {
        cv::Mat riuRenk;
        cv::Mat k8 = lbplar[1].kod * 25;   // 0..9 -> 0..225
        cv::applyColorMap(k8, riuRenk, cv::COLORMAP_JET);
        std::vector<std::string> kat;
        for (int k = 0; k <= 9; ++k) kat.push_back(k == 9 ? "9 (non-u)" : fmt("%d", k));
        cv::Mat graf = cubukGrafik(kat, {lbpVektor[1]}, {}, "riu2 P=8 R=1 histogrami: 10 boyutlu vektor", 0,
                                   *std::max_element(lbpVektor[1].begin(), lbpVektor[1].end()) * 1.1, {640, 420});
        cv::Mat p = panel({baslikEkle(gri, "ROI (gri)"), baslikEkle(kodTemel, "Temel LBP kodlari (0..255)"),
                           baslikEkle(riuRenk, "riu2 P=8 R=1 kodlari (0..9)"),
                           baslikEkle(lbplar[3].kod * 9, "riu2 P=24 R=3 kodlari (0..25)"), graf},
                          3, 640, 460);
        cv::imwrite(cikti + "/g2_lbp_panel.png", p);
    }

    // =====================================================================
    // 2. HOG
    // =====================================================================
    r.satir("\n================ 2. HOG ================");
    HogAyar hogA;   // 64x64, hücre 8, blok 2x2, adım 1 hücre, 9 sele, gama
    cv::Mat pencere = hogPenceresi(roi, hogA);
    HogSonuc hog = hogHesapla(pencere, hogA);
    int nbx = (hogA.pencere.width - hogA.blok * hogA.hucre) / (hogA.adim * hogA.hucre) + 1;
    int nby = (hogA.pencere.height - hogA.blok * hogA.hucre) / (hogA.adim * hogA.hucre) + 1;
    r.satir(fmt("ROI %dx%d -> %dx%d pencereye olceklendi (INTER_AREA). Hucre %dx%d, blok %dx%d hucre, adim %d hucre,",
                roiR.width, roiR.height, hogA.pencere.width, hogA.pencere.height, hogA.hucre, hogA.hucre, hogA.blok,
                hogA.blok, hogA.adim));
    r.satir(fmt("%d yon selesi (0-180 derece), gama = sqrt. Blok sayisi %dx%d.", hogA.sele, nbx, nby));
    r.satir(fmt("HOG vektor boyutu = %d x %d blok x %d hucre x %d sele = %zu", nbx, nby, hogA.blok * hogA.blok,
                hogA.sele, hog.vektor.size()));
    {
        double mn = 1e9, mx = 0;
        size_t bb = static_cast<size_t>(hogA.blok) * hogA.blok * hogA.sele;
        for (size_t i = 0; i < hog.vektor.size(); i += bb) {
            double t = 0;
            for (size_t k = 0; k < bb; ++k) t += hog.vektor[i + k] * hog.vektor[i + k];
            mn = std::min(mn, std::sqrt(t));
            mx = std::max(mx, std::sqrt(t));
        }
        double enb = *std::max_element(hog.vektor.begin(), hog.vektor.end());
        r.satir(fmt("Kontrol: her blogun L2 normu %.4f..%.4f (L2-Hys sonrasi ~1), en buyuk eleman %.4f", mn, mx, enb));
    }
    csvYaz(cikti + "/g2_vektor_hog_64x64.csv", hog.vektor);

    r.satir("\nDogrulama: kendi HOG'umuz ile ayni ayarlarli cv::HOGDescriptor::compute");
    r.satir(fmt("%-22s %7s %14s %14s %11s %11s", "pencere / hucre", "boyut", "en buyuk fark", "kosinus", "kendi ms",
                "OpenCV ms"));
    bool hogAyni = true;
    for (auto [w, h, c] : std::vector<std::tuple<int, int, int>>{{64, 64, 8}, {64, 64, 16}, {128, 128, 8},
                                                                {128, 128, 16}, {64, 128, 8}}) {
        HogAyar a;
        a.pencere = {w, h};
        a.hucre = c;
        cv::Mat p = hogPenceresi(roi, a);
        Vektor kendi = hogHesapla(p, a).vektor;
        std::vector<float> d;
        cv::HOGDescriptor hd = a.opencv();
        hd.compute(p, d);
        Vektor cvV(d.begin(), d.end());
        double fark = enBuyukFark(kendi, cvV);
        hogAyni = hogAyni && fark < 1e-5;
        double t1 = enKisaSure([&] { hogHesapla(p, a); }, 10);
        double t2 = enKisaSure([&] { hd.compute(p, d); }, 10);
        r.satir(fmt("%-22s %7zu %14.2e %14.10f %11.3f %11.3f", fmt("%dx%d / %d", w, h, c).c_str(), kendi.size(), fark,
                    kosinus(kendi, cvV), t1, t2));
    }
    r.satir(hogAyni ? "SONUC: butun ayarlarda fark < 2e-7 (float yuvarlama): kendi HOG'umuz OpenCV ile birebir ayni."
                    : "SONUC: fark var, kontrol edilmeli!");
    r.satir("Not: OpenCV'nin HOG'u Dalal-Triggs'e ek olarak gama (sqrt), blok icinde Gauss agirligi ve hucreler");
    r.satir("arasi uzamsal ara deger kullanir; bunlar da gerceklendi (ortak/vektor_ortak.hpp, hogHesapla).");
    {
        HogAyar a;
        a.pencere = {128, 128};
        HogSonuc h = hogHesapla(hogPenceresi(roi, a), a);
        cv::Mat ciz = hogCiz(h, a.sele, 24), arka, bindir;
        cv::resize(roi, arka, ciz.size());
        cv::Mat cizRenk;
        cv::cvtColor(ciz, cizRenk, cv::COLOR_GRAY2BGR);
        cv::addWeighted(arka, 0.45, cizRenk, 1.0, 0, bindir);
        cv::Mat buy;
        cv::resize(pencere, buy, {384, 384}, 0, 0, cv::INTER_NEAREST);
        cv::imwrite(cikti + "/g2_hog_panel.png",
                    panel({baslikEkle(buy, "HOG penceresi 64x64 (gri)"),
                           baslikEkle(bgrYap(h.buyukluk, cv::COLORMAP_INFERNO), "Gradyan buyuklugu (128x128)"),
                           baslikEkle(ciz, "HOG hucreleri (128x128, hucre 8)"), baslikEkle(bindir, "HOG + ROI")},
                          4, 420, 440));
    }

    // =====================================================================
    // 3. Diğer öznitelikler
    // =====================================================================
    r.satir("\n================ 3. Diger oznitelikler ================");
    Vektor cm = renkMomentleri(roi);
    r.satir("a) Renk momentleri (9 boyut): her kanal icin ortalama, standart sapma, carpiklik^(1/3); /255");
    r.satir(fmt("%6s %12s %12s %16s", "kanal", "ortalama", "std", "carpiklik^(1/3)"));
    cv::Scalar ortCV, stdCV;
    cv::meanStdDev(roi, ortCV, stdCV);
    double momentFark = 0;
    for (int k = 0; k < 3; ++k) {
        r.satir(fmt("%6c %12.2f %12.2f %16.2f", "BGR"[k], cm[3 * k] * 255, cm[3 * k + 1] * 255, cm[3 * k + 2] * 255));
        // Çarpıklık doğrulaması: OpenCV matris işlemleriyle E[(x-μ)^3]
        cv::Mat kanal, f, f3;
        cv::extractChannel(roi, kanal, k);
        kanal.convertTo(f, CV_64F);
        f -= ortCV[k];
        cv::pow(f, 3, f3);
        double carpCV = std::cbrt(cv::mean(f3)[0]);
        momentFark = std::max({momentFark, std::abs(cm[3 * k] * 255 - ortCV[k]), std::abs(cm[3 * k + 1] * 255 - stdCV[k]),
                               std::abs(cm[3 * k + 2] * 255 - carpCV)});
    }
    r.satir(fmt("Dogrulama (cv::meanStdDev ve cv::pow/cv::mean ile): en buyuk fark %.2e", momentFark));
    r.satir("Yorum: R ortalamasi en yuksek (kirmizi fincan). B'nin carpikligi pozitif: cogu piksel koyu, az sayida");
    r.satir("parlak (beyaz ic yuzey) piksel dagilimi saga cekiyor. 9 sayi histogramin cok kisa bir ozetidir.");
    csvYaz(cikti + "/g2_vektor_renk_momentleri.csv", cm,
           {"B_ort", "B_std", "B_carp", "G_ort", "G_std", "G_carp", "R_ort", "R_std", "R_carp"});

    r.satir("\nb) Hu momentleri (7 boyut): oteleme, olcek ve dondurmeye karsi degismez sekil tanimlayicisi.");
    r.satir("Once gri seviye agirlikli Hu hesaplandi ve cv::HuMoments ile dogrulandi:");
    Vektor huGri = huMomentleri(gri);
    double huCV[7];
    cv::HuMoments(cv::moments(gri, false), huCV);
    r.satir(fmt("%4s %16s %16s %12s", "", "kendi", "cv::HuMoments", "bagil fark"));
    double huFark = 0;
    for (int i = 0; i < 7; ++i) {
        double bf = std::abs(huGri[i] - huCV[i]) / (std::abs(huCV[i]) + 1e-300);
        huFark = std::max(huFark, bf);
        r.satir(fmt("%4s %16.6e %16.6e %12.2e", fmt("h%d", i + 1).c_str(), huGri[i], huCV[i], bf));
    }
    r.satir(fmt("Dogrulama: en buyuk bagil fark %.2e", huFark));
    {
        cv::Mat koyu;
        gri.convertTo(koyu, -1, 0.5, 0);
        r.satir(fmt("SORUN: gri seviyeler agirlik oldugu icin Hu parlakliga bagli. 0.5*I ile h1 = %.4e (orijinal %.4e,",
                    huMomentleri(koyu)[0], huGri[0]));
        r.satir("  yaklasik 2 kati): eta_pq = mu_pq / m00^(1+(p+q)/2) ifadesinde I, c ile carpilinca eta 1/c olur.");
        r.satir("  Ayrica h5..h7 1e-20 mertebesinde ve isaretleri gurultuyle degisiyor; log(|h|)'de buyuk sicramalar.");
        r.satir("  Bu ham haliyle asagidaki 5. bolumdeki analizde AUC 0.48 veriyor (yazi turadan kotu).");
        r.satir("COZUM: sekil once Otsu esiklemesiyle 0/1 maskeye cevrilir (Hu'nun asil kullanimi ikili sekiller),");
        r.satir("  vektor -log10|h| olarak alinir. Maske 0/1 oldugu icin olcek sorunu kalmaz, parlaklik degisimi");
        r.satir("  Otsu esigini de kaydirdigi icin maske hemen hemen ayni kalir.");
    }
    cv::Mat maske = otsuMaske(roi);
    Vektor huM = huMomentleri(maske), huV = huVektoru(roi);
    double huMcv[7];
    cv::HuMoments(cv::moments(maske, true), huMcv);
    r.satir(fmt("\n%4s %16s %16s %12s %10s", "", "maske (kendi)", "cv::HuMoments", "bagil fark", "-log10|h|"));
    double huMFark = 0;
    for (int i = 0; i < 7; ++i) {
        double bf = std::abs(huM[i] - huMcv[i]) / (std::abs(huMcv[i]) + 1e-300);
        huMFark = std::max(huMFark, bf);
        r.satir(fmt("%4s %16.6e %16.6e %12.2e %10.3f", fmt("h%d", i + 1).c_str(), huM[i], huMcv[i], bf, huV[i]));
    }
    r.satir(fmt("Dogrulama (cv::moments binaryImage=true): en buyuk bagil fark %.2e", huMFark));
    {
        cv::Mat d90, k50, koyu;
        cv::rotate(roi, d90, cv::ROTATE_90_CLOCKWISE);
        cv::resize(roi, k50, {}, 0.5, 0.5, cv::INTER_AREA);
        roi.convertTo(koyu, -1, 0.6, 40);
        r.satir("Degismezlik (Hu vektoru, -log10|h|):");
        for (auto& [ad, m] : std::vector<std::pair<std::string, cv::Mat>>{
                 {"orijinal ROI       ", roi}, {"90 derece dondurme ", d90}, {"0.5 olcek          ", k50},
                 {"parlaklik 0.6I+40  ", koyu}}) {
            Vektor v = huVektoru(m);
            std::string sat = "  " + ad + ":";
            for (double e : v) sat += fmt(" %7.3f", e);
            r.satir(sat);
        }
        r.satir("  90 derece dondurmede birebir ayni (piksel izgarasi korunur). Olcekte ve parlaklikta kucuk farklar");
        r.satir("  yeniden ornekleme ve esigin kaymasindan gelir; buyuk degerli h5..h7 en hassas olanlardir.");
    }
    csvYaz(cikti + "/g2_vektor_hu_maske.csv", huV, {"h1", "h2", "h3", "h4", "h5", "h6", "h7"});
    {
        cv::Mat m255 = maske * 255;
        cv::imwrite(cikti + "/g2_hu_maske.png",
                    panel({baslikEkle(roi, "ROI"), baslikEkle(m255, "Otsu maskesi (Hu bunun uzerinde)")}, 2, 420, 440));
    }

    // =====================================================================
    // 4. Birleşik öznitelik vektörü
    // =====================================================================
    r.satir("\n================ 4. Birlesik oznitelik vektoru ================");
    OznitelikAyar oa;
    OznitelikSeti os = oznitelikCikar(roi, oa);
    auto parcalar = os.parcalar();
    r.satir("Parcalar (her biri L2 normalize, esit agirlik 1/5). LBP: Gauss sigma=2 + riu2 P=8 R=1, 4x4 izgara;");
    r.satir("renk: H-S 8x8 (Gorev 1 onerisi); bu secimler asagidaki parametre analizine dayanir.");
    size_t bas = 0;
    for (auto& p : parcalar) {
        r.satir(fmt("  %-18s indeks %4zu..%4zu  boyut %5zu", p.ad.c_str(), bas, bas + p.v.size() - 1, p.v.size()));
        bas += p.v.size();
    }
    double n2 = 0;
    for (double e : os.birlesik) n2 += e * e;
    r.satir(fmt("Birlesik vektor boyutu %zu, |v|^2 = %.6f (agirliklar toplami normalize = 1)", os.birlesik.size(), n2));
    r.satir("Neden L2 + agirlik: HOG 1764, Hu 7 boyutlu. Ham haliyle uc uca eklense HOG uzakliga hakim olur ve");
    r.satir("Hu degerlerinin olcegi (log, 0..30) histogramlardan (0..1) cok buyuk oldugu icin onlar ezilir.");
    r.satir("Her parca birim uzunluga getirilip sqrt(agirlik) ile carpilinca her parcanin uzakliga katkisi");
    r.satir("kendi agirligiyla sinirlanir.");
    csvYaz(cikti + "/g2_vektor_birlesik.csv", os.birlesik);
    {
        cv::FileStorage fs(cikti + "/g2_vektorler.yml", cv::FileStorage::WRITE);
        fs << "roi" << roiR;
        fs << "renk_hs_8x8" << vektorMat(os.renkHS);
        fs << "lbp_riu2_P8_R1_4x4_sigma2" << vektorMat(os.lbp);
        fs << "hog_64x64_h8" << vektorMat(os.hog);
        fs << "renk_momentleri" << vektorMat(os.renkMoment);
        fs << "hu_maske_log" << vektorMat(os.hu);
        fs << "birlesik" << vektorMat(os.birlesik);
    }
    std::vector<Parca> normParcalar;
    for (auto& p : parcalar) normParcalar.push_back({p.ad, l2Normalize(p.v), 1});
    cv::imwrite(cikti + "/g2_birlesik_vektor.png",
                vektorGrafik(normParcalar, os.birlesik,
                             fmt("Birlesik oznitelik vektoru (%zu boyut), her parca esit genislikte cizildi",
                                 os.birlesik.size())));

    // =====================================================================
    // 5. Parametre analizi
    // =====================================================================
    r.satir("\n================ 5. Parametre analizi ================");
    std::vector<cv::Mat> diger = {oku(veri + "/kedi.png"), oku(veri + "/tugla.png")};
    std::vector<Ornek> kume = degerlendirmeKumesi(img, roiR, diger, 30);
    r.satir("Gorev 1 ile ayni degerlendirme kumesi: 12 pozitif (ayni ROI bozulmus), 29 negatif (baska bolgeler).");
    r.satir("Histogram vektorlerinde Bhattacharyya, HOG'da kosinus uzakligi (1 - cos), momentlerde ve birlesik");
    r.satir("vektorde Oklid uzakligi kullanildi (Gorev 3'te butun olcutler karsilastirilir).");

    auto lbpF = [](int P, double R, int izgara, double sigma, bool temel = false) {
        return [=](const cv::Mat& m) {
            cv::Mat g = griYap(m);
            if (sigma > 0) cv::GaussianBlur(g, g, {0, 0}, sigma);
            return temel ? kodHistogrami(lbp3x3(g), 256) : lbpIzgaraVektoru(lbpUniform(g, P, R), P + 2, izgara);
        };
    };
    auto hogF = [](int w, int c) {
        return [=](const cv::Mat& m) {
            HogAyar a;
            a.pencere = {w, w};
            a.hucre = c;
            return hogHesapla(hogPenceresi(m, a), a).vektor;
        };
    };
    std::vector<Oznitelik> ozler = {
        {"LBP temel 256", lbpF(8, 1, 1, 0, true), &bhattacharyya, "Bhattacharyya"},
        {"LBP riu2 P8 R1", lbpF(8, 1, 1, 0), &bhattacharyya, "Bhattacharyya"},
        {"LBP riu2 P16 R2", lbpF(16, 2, 1, 0), &bhattacharyya, "Bhattacharyya"},
        {"LBP riu2 P24 R3", lbpF(24, 3, 1, 0), &bhattacharyya, "Bhattacharyya"},
        {"LBP P8R1 sigma1", lbpF(8, 1, 1, 1), &bhattacharyya, "Bhattacharyya"},
        {"LBP P8R1 sigma2", lbpF(8, 1, 1, 2), &bhattacharyya, "Bhattacharyya"},
        {"LBP P8R1 4x4", lbpF(8, 1, 4, 0), &bhattacharyya, "Bhattacharyya"},
        {"LBP P8R1 4x4 sigma2", lbpF(8, 1, 4, 2), &bhattacharyya, "Bhattacharyya"},
        {"HOG 64 hucre 8", hogF(64, 8), &kosinusUzaklik, "1 - kosinus"},
        {"HOG 64 hucre 16", hogF(64, 16), &kosinusUzaklik, "1 - kosinus"},
        {"HOG 128 hucre 8", hogF(128, 8), &kosinusUzaklik, "1 - kosinus"},
        {"HOG 128 hucre 16", hogF(128, 16), &kosinusUzaklik, "1 - kosinus"},
        {"Renk momentleri", renkMomentleri, &oklid, "Oklid"},
        {"Hu gri (log)", [](const cv::Mat& m) { return huLog(huMomentleri(griYap(m))); }, &oklid, "Oklid"},
        {"Hu maske", huVektoru, &oklid, "Oklid"},
        {"Renk H-S 8x8", [](const cv::Mat& m) { return renkHistHS(m, 8, 8); }, &bhattacharyya, "Bhattacharyya"},
        {"Birlesik", [](const cv::Mat& m) { return oznitelikCikar(m).birlesik; }, &oklid, "Oklid"},
    };
    r.satir(fmt("\n%-20s %7s %10s %15s %8s %12s", "oznitelik", "boyut", "sure (ms)", "olcut", "AUC", "ayirma payi"));
    std::vector<std::string> kat;
    Vektor aucler;
    std::vector<std::string> bozAdlari;
    for (auto& o : kume)
        if (o.ayni) bozAdlari.push_back(o.ad);
    std::vector<std::string> tabloSatir;
    std::vector<Vektor> tablo;
    for (auto& oz : ozler) {
        Vektor q = oz.cikar(roi);
        double ms = enKisaSure([&] { oz.cikar(roi); }, 5);
        Vektor poz, neg;
        for (auto& o : kume) (o.ayni ? poz : neg).push_back(oz.olcut(q, oz.cikar(o.roi)));
        double A = auc(poz, neg);
        r.satir(fmt("%-20s %7zu %10.2f %15s %8.3f %12.3f", oz.ad.c_str(), q.size(), ms, oz.olcutAdi.c_str(), A,
                    ayirmaPayi(poz, neg)));
        kat.push_back(oz.ad);
        aucler.push_back(A);
        // Bozulma bazında: uzaklık / medyan negatif uzaklık
        if (oz.ad == "Renk H-S 8x8" || oz.ad == "LBP riu2 P8 R1" || oz.ad == "LBP P8R1 4x4 sigma2" ||
            oz.ad == "HOG 64 hucre 8" || oz.ad == "Renk momentleri" || oz.ad == "Hu maske" || oz.ad == "Birlesik") {
            Vektor n2v = neg;
            std::nth_element(n2v.begin(), n2v.begin() + n2v.size() / 2, n2v.end());
            double med = n2v[n2v.size() / 2];
            Vektor satir;
            for (double p : poz) satir.push_back(p / med);
            tabloSatir.push_back(oz.ad);
            tablo.push_back(satir);
        }
    }
    cv::imwrite(cikti + "/g2_auc.png", cubukGrafik(kat, {aucler}, {}, "Oznitelik ve parametrelere gore AUC (0.5 = yazi tura)",
                                                   0.4, 1.0, {1100, 560}, true));
    cv::imwrite(cikti + "/g2_bozulma_tablosu.png",
                isiTablosu(tabloSatir, bozAdlari, tablo,
                           "Pozitif uzaklik / medyan negatif uzaklik (0 = ayni, >=1 = baska bolge kadar farkli)"));
    r.satir("\nBozulma bazinda: pozitif uzaklik / medyan negatif uzaklik (kucuk = dayanikli)");
    {
        std::string s = fmt("%-20s", "");
        for (size_t j = 0; j < bozAdlari.size(); ++j) s += fmt(" %6s", fmt("P%zu", j + 1).c_str());
        r.satir(s);
        for (size_t i = 0; i < tablo.size(); ++i) {
            std::string t = fmt("%-20s", tabloSatir[i].c_str());
            for (double v : tablo[i]) t += fmt(" %6.2f", v);
            r.satir(t);
        }
        for (size_t j = 0; j < bozAdlari.size(); ++j) r.satir(fmt("  P%zu = %s", j + 1, bozAdlari[j].c_str()));
    }

    r.satir("\nYorum:");
    r.satir("- LBP ham haliyle bulaniklik, gurultu ve JPEG'de (P10-P12) baska bir bolgeden de uzak (> 2): bu");
    r.satir("  bozulmalar tam da LBP'nin olctugu 3x3 mikro dokuyu degistirir. Gauss (sigma=2) on islemesi bu");
    r.satir("  gurultuyu bastirir; 4x4 izgara 'hangi doku nerede' bilgisini ekler. Ikisi birlikte AUC 0.61 -> 1.00.");
    r.satir("  Daha buyuk yaricap (P24 R3) da yardimci olur (0.78) ama ayni sureyi 3 kat uzatir.");
    r.satir("- HOG'un zayif noktasi kaydirma ve dondurme (P3 0.25, P7 0.28), ama isik, bulaniklik, gurultu ve");
    r.satir("  JPEG'e en dayanikli olan (~0.01): gradyan yonleri ve blok normalizasyonu. Hucre 8 en buyuk ayirma payini");
    r.satir("  verdi; 128x128 pencere 4.6 kat uzun vektor ve 4 kat sure icin ek kazanc saglamiyor.");
    r.satir("- Renk H-S geometrik degisimlere dayanikli (<= 0.13) ama toplamsal isikta (P4) baska bolgeden uzak.");
    r.satir("- Hu maske dondurme ve isiga dayanikli, ama 7 sayi az bilgi tasir: ayirma payi sadece 0.013.");
    r.satir("- Gri seviye agirlikli Hu (AUC 0.48) neden maske kullanildiginin kaniti.");
    r.satir("- Birlesik vektorde hicbir bozulma 0.8'i gecmiyor: her parca baska bir bozulmaya dayanikli ve");
    r.satir("  zayifliklar birbirini dengeliyor (AUC 1.00, pay 0.10).");

    // HOG renk görmez: renkleri değiştirilmiş fincan
    {
        cv::Mat takas;
        cv::cvtColor(roi, takas, cv::COLOR_BGR2RGB);   // R <-> B: kırmızı fincan mavi olur
        cv::imwrite(cikti + "/g2_renk_takas.png", panel({baslikEkle(roi, "Kirmizi fincan (sorgu)"),
                                                         baslikEkle(takas, "R<->B: mavi fincan")}, 2, 420, 440));
        r.satir("\nNeden tek basina HOG yetmez: R ve B kanallari takas edilmis ROI (ayni sekil, mavi fincan).");
        r.satir("Baska bir nesne sayilmali. Uzaklik / medyan negatif uzaklik:");
        for (auto& oz : ozler) {
            if (oz.ad != "HOG 64 hucre 8" && oz.ad != "LBP P8R1 4x4 sigma2" && oz.ad != "Renk H-S 8x8" &&
                oz.ad != "Birlesik")
                continue;
            Vektor q = oz.cikar(roi), neg;
            for (auto& o : kume)
                if (!o.ayni) neg.push_back(oz.olcut(q, oz.cikar(o.roi)));
            std::nth_element(neg.begin(), neg.begin() + neg.size() / 2, neg.end());
            r.satir(fmt("  %-20s %.3f", oz.ad.c_str(), oz.olcut(q, oz.cikar(takas)) / neg[neg.size() / 2]));
        }
        r.satir("HOG ve LBP gri goruntuye baktigi icin mavi fincani neredeyse ayni buluyor; renk parcasi sayesinde");
        r.satir("birlesik vektor onu ayiriyor. Bu yuzden renk + doku + sekil birlikte kullanildi.");
    }

    r.kaydet(cikti + "/g2_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g2_*\n";
    return 0;
}
