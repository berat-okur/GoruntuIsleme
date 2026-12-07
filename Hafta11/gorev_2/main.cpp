// Görev 2 - LBP (Local Binary Patterns) öznitelikleri.
//
// lbp3x3 (ortak/oz_ortak.hpp):
//   Her pikselin 8 komşusu merkezle karşılaştırılır: komşu >= merkez ise 1.
//   Bitler sol üstten başlayıp saat yönünde dizilir:
//       0 1 2
//       7 c 3      (bit numaraları; 2^k ile çarpılıp toplanır)
//       6 5 4
//   Sonuç 0..255 arası bir kod. Öznitelik vektörü = 256 selelik kod histogramı.
//
// lbpUniform (ortak/oz_ortak.hpp, Ojala 2002 "riu2"):
//   P komşu R yarıçaplı çemberden ara değerle örneklenir. 0->1 / 1->0 geçişi
//   <= 2 olan desenler (düz bölge, kenar, köşe, nokta) 1 olan bit sayısıyla
//   (0..P) kodlanır, diğerleri P+1. P = 8 için 10 kod, döndürmeye karşı değişmez.
//
// Çıktılar: sonuclar/g2_lbp_kahve.png, g2_lbp_tugla.png, g2_lbp_panel.png, g2_rapor.txt
#include "../ortak/oz_ortak.hpp"

using namespace oz;

// Uniform kodları renk haritasıyla gösterir (0..maks aralığı sabit)
cv::Mat kodRenk(const cv::Mat& kod, int maks) {
    cv::Mat u8;
    kod.convertTo(u8, CV_8U, 255.0 / maks);
    cv::Mat bgr;
    cv::applyColorMap(u8, bgr, cv::COLORMAP_JET);
    return bgr;
}

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat kahve = okuGri(veri + "/kahve.png");
    cv::Mat tugla = okuGri(veri + "/tugla.png");

    // Tek piksel örneği: kenar üzerindeki bir piksel
    int py = 244, px = 6;
    int c = kahve.at<uchar>(py, px);
    r.satir(fmt("Ornek piksel (y=%d, x=%d), kenar uzerinde. 3x3 komsuluk:", py, px));
    for (int dy = -1; dy <= 1; ++dy)
        r.satir(fmt("  %4d %4d %4d", kahve.at<uchar>(py + dy, px - 1), kahve.at<uchar>(py + dy, px),
                    kahve.at<uchar>(py + dy, px + 1)));
    std::string bitler;
    int kod = 0;
    for (int b = 0; b < 8; ++b) {
        int bit = kahve.at<uchar>(py + KOMSU_DY[b], px + KOMSU_DX[b]) >= c;
        bitler += fmt("%d ", bit);
        kod |= bit << b;
    }
    r.satir(fmt("merkez = %d, bitler 0..7 (sol ustten saat yonunde) = %s", c, bitler.c_str()));
    r.satir(fmt("LBP kodu = %d, lbp3x3 sonucu = %d", kod, lbp3x3(kahve).at<uchar>(py, px)));

    std::vector<cv::Mat> paneller;
    std::vector<double> hUniKahve, hUniTugla;
    for (auto [ad, gri] : {std::pair<std::string, cv::Mat>{"kahve", kahve}, {"tugla", tugla}}) {
        Sure t;
        cv::Mat k = lbp3x3(gri);
        double ms = t.ms();
        Sure t2;
        cv::Mat u1 = lbpUniform(gri, 8, 1);
        double ms2 = t2.ms();
        cv::Mat u3 = lbpUniform(gri, 24, 3);
        cv::imwrite(cikti + "/g2_lbp_" + ad + ".png", k);

        auto h = histogram(k, 256);
        std::vector<int> sira(256);
        for (int i = 0; i < 256; ++i) sira[i] = i;
        std::sort(sira.begin(), sira.end(), [&](int a, int b) { return h[a] > h[b]; });
        std::string ilk5;
        for (int i = 0; i < 5; ++i) ilk5 += fmt("%d (%.1f%%) ", sira[i], 100 * h[sira[i]]);
        auto hu = histogram(u1, 10);
        std::string hus;
        for (double v : hu) hus += fmt("%.1f ", 100 * v);
        r.satir(fmt("\n%s: lbp3x3 %.1f ms, uniform (P=8,R=1) %.1f ms", ad.c_str(), ms, ms2));
        r.satir(fmt("%s: temel LBP vektoru 256 boyut, en sik 5 kod: %s", ad.c_str(), ilk5.c_str()));
        r.satir(fmt("%s: uniform LBP vektoru 10 boyut (%%): %s, uniform desen orani %.1f %%", ad.c_str(),
                    hus.c_str(), 100 * (1 - hu[9])));
        (ad == "kahve" ? hUniKahve : hUniTugla) = hu;

        std::vector<std::string> etiket = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "U.d."};
        std::vector<double> yuzde;
        for (double v : hu) yuzde.push_back(100 * v);
        paneller.push_back(baslikEkle(gri, ad + ": giris"));
        paneller.push_back(baslikEkle(k, "kendi LBP (8 komsu, R=1), kod 0..255"));
        paneller.push_back(baslikEkle(kodRenk(u1, 9), "uniform LBP P=8 R=1 (10 kod)"));
        paneller.push_back(baslikEkle(kodRenk(u3, 25), "uniform LBP P=24 R=3 (26 kod)"));
        paneller.push_back(cubukGrafik(etiket, {yuzde}, {}, "uniform LBP histogrami (%) = oznitelik", 0, 25,
                                       {600, 420}));
    }
    cv::Mat p = panel(paneller, 5, 520, 400);
    cv::Mat aciklama(40, p.cols, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::putText(aciklama, "Gorev 2 - LBP. Uniform kodlar: 0 = parlak nokta (yerel maks.), 4 = kenar, "
                          "8 = duz bolge / koyu nokta, U.d. = uniform degil",
                {10, 27}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 0}, 1, cv::LINE_AA);
    cv::vconcat(aciklama, p, p);
    cv::imwrite(cikti + "/g2_lbp_panel.png", p);

    // Döndürmeye ve parlaklığa karşı değişmezlik
    cv::Mat don;
    cv::rotate(tugla, don, cv::ROTATE_90_CLOCKWISE);
    r.satir("\nHistogram uzakligi (ki-kare, kucuk = benzer):");
    r.satir(fmt("  tugla vs 90 derece dondurulmus tugla, temel LBP   : %.4f",
                kiKare(histogram(lbp3x3(tugla), 256), histogram(lbp3x3(don), 256))));
    r.satir(fmt("  tugla vs 90 derece dondurulmus tugla, uniform LBP : %.4f",
                kiKare(hUniTugla, histogram(lbpUniform(don, 8, 1), 10))));
    r.satir(fmt("  tugla vs kahve (farkli doku), uniform LBP          : %.4f", kiKare(hUniTugla, hUniKahve)));

    double mn, mx;
    cv::minMaxLoc(tugla, &mn, &mx);
    cv::Mat kayik = tugla + 40;   // tugla 63..207 araliginda, tasma yok
    bool ayni = cv::countNonZero(lbp3x3(tugla) != lbp3x3(kayik)) == 0;
    r.satir(fmt("  tugla (%g..%g) vs I + 40: LBP kodlari birebir ayni mi? %s", mn, mx, ayni ? "evet" : "hayir"));
    cv::Mat parlak;
    tugla.convertTo(parlak, CV_8U, 0.6, 50);
    double oran = 100.0 * cv::countNonZero(lbp3x3(tugla) == lbp3x3(parlak)) / tugla.total();
    r.satir(fmt("  tugla vs 0.6*I + 50: ayni kalan LBP kodu orani %.1f %% "
                "(farklar yuvarlamadan dogan esitliklerden)", oran));

    r.kaydet(cikti + "/g2_rapor.txt");
    return 0;
}
