// Görev 1 - n x n komşulukta 8 selelik parlaklık histogramının en yüksek selesi.
//
// Her piksel için:
//   1. n x n komşuluktaki parlaklıklar 8 seleye ayrılır: sele = I / 32
//      (0-31 -> 0, 32-63 -> 1, ..., 224-255 -> 7)
//   2. Her selede kaç piksel olduğu sayılır.
//   3. Çıktı piksel = en çok piksel içeren selenin id'si (0..7).
// Çıktı resim 32 ile çarpılarak kaydedilir.
//
// İki gerçekleme:
//   seleModuDongu : tanımın birebir hali (her piksel için histogram, yavaş)
//   seleModu      : her sele için 0/1 maske + boxFilter (kutu toplamı) -> 8 sayım
//                   haritası, piksel başına en büyüğü. Süre n'den bağımsızdır.
//
// Çıktılar: sonuclar/g1_kahve_n{1,3,7,15,31}_x32.png, g1_panel.png,
//           g1_ortalama_ile_karsilastirma.png, g1_rapor.txt
#include "../ortak/oz_ortak.hpp"

using namespace oz;

const int SELE = 8;
const int GENISLIK = 256 / SELE;   // 32

// sele = floor(I / 32). Dikkat: OpenCV'de "gri / 32" en yakına yuvarlar
// (31 / 32 -> 1). Bu yüzden tamsayı bölmesi LUT ile yapılır.
cv::Mat nicemle(const cv::Mat& gri) {
    cv::Mat lut(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) lut.at<uchar>(i) = static_cast<uchar>(i / GENISLIK);
    cv::Mat s;
    cv::LUT(gri, lut, s);
    return s;
}

cv::Mat seleModu(const cv::Mat& gri, int n) {
    cv::Mat seleler = nicemle(gri);
    cv::Mat enIyiSayi(gri.size(), CV_32F, cv::Scalar(-1));
    cv::Mat enIyiSele(gri.size(), CV_8U, cv::Scalar(0));
    for (int b = 0; b < SELE; ++b) {
        cv::Mat maske, sayim;
        cv::Mat(seleler == b).convertTo(maske, CV_32F, 1.0 / 255);
        cv::boxFilter(maske, sayim, CV_32F, cv::Size(n, n), {-1, -1}, false, cv::BORDER_REFLECT_101);
        // Eşitlikte küçük id'li sele kalır (sıkı büyüktür)
        cv::Mat dahaIyi = sayim > enIyiSayi;
        sayim.copyTo(enIyiSayi, dahaIyi);
        enIyiSele.setTo(b, dahaIyi);
    }
    return enIyiSele;
}

cv::Mat seleModuDongu(const cv::Mat& gri, int n) {
    int r = n / 2;
    cv::Mat pad;
    // Tanımdaki gibi piksel piksel tamsayı bölmesi
    cv::Mat seleler(gri.size(), CV_8U);
    for (int y = 0; y < gri.rows; ++y)
        for (int x = 0; x < gri.cols; ++x) seleler.at<uchar>(y, x) = gri.at<uchar>(y, x) / GENISLIK;
    cv::copyMakeBorder(seleler, pad, r, r, r, r, cv::BORDER_REFLECT_101);
    cv::Mat cikti(gri.size(), CV_8U);
    for (int y = 0; y < gri.rows; ++y)
        for (int x = 0; x < gri.cols; ++x) {
            int hist[SELE] = {0};
            for (int dy = 0; dy < n; ++dy)
                for (int dx = 0; dx < n; ++dx) ++hist[pad.at<uchar>(y + dy, x + dx)];
            cikti.at<uchar>(y, x) = static_cast<uchar>(std::max_element(hist, hist + SELE) - hist);
        }
    return cikti;
}

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat gri = okuGri(veri + "/kahve.png");
    r.satir(fmt("Goruntu: kahve.png %dx%d, 8 sele (genislik 32)\n", gri.cols, gri.rows));

    // Doğrulama: iki gerçekleme aynı sonucu veriyor mu?
    for (int n : {3, 7, 15}) {
        bool ayni = cv::countNonZero(seleModu(gri, n) != seleModuDongu(gri, n)) == 0;
        r.satir(fmt("dogrulama n=%d: boxFilter surumu ve dongulu surum %s", n, ayni ? "AYNI" : "FARKLI"));
    }

    cv::Mat seleler = nicemle(gri);
    cv::imwrite(cikti + "/g1_kahve_n1_x32.png", seleler * 32);

    r.satir(fmt("\n%3s %10s %12s %32s  %s", "n", "hizli (ms)", "dongu (ms)", "giris selesinden farkli piksel",
                "sele dagilimi 0..7 (%)"));
    std::vector<cv::Mat> paneller = {baslikEkle(gri, "giris (gri)"),
                                     baslikEkle(seleler * 32, "sadece 8 seleye nicemleme (n=1) x32")};
    cv::Mat n15;
    for (int n : {3, 7, 15, 31}) {
        Sure t;
        cv::Mat s = seleModu(gri, n);
        double ms = t.ms();
        Sure t2;
        seleModuDongu(gri, n);
        double msDongu = t2.ms();
        cv::imwrite(cikti + fmt("/g1_kahve_n%d_x32.png", n), s * 32);
        double fark = 100.0 * cv::countNonZero(s != seleler) / s.total();
        std::string dag;
        for (int b = 0; b < SELE; ++b) dag += fmt("%5.1f", 100.0 * cv::countNonZero(s == b) / s.total());
        r.satir(fmt("%3d %10.1f %12.1f %31.1f%%  %s", n, ms, msDongu, fark, dag.c_str()));
        paneller.push_back(baslikEkle(s * 32, fmt("n = %d: en yuksek sele id x32", n)));
        if (n == 15) n15 = s;
    }
    cv::imwrite(cikti + "/g1_panel.png", panel(paneller, 3, 610, 445));

    // Kenar korunumu: aynı boyutta ortalama filtre ile yakın plan
    cv::Rect yakin(150, 60, 300, 200);
    cv::Mat ort;
    cv::blur(gri, ort, {15, 15});
    cv::Mat n15x32 = n15 * 32;
    cv::imwrite(cikti + "/g1_ortalama_ile_karsilastirma.png",
                panel({baslikEkle(gri(yakin), "giris (yakin plan)"),
                       baslikEkle(ort(yakin), "ortalama filtre 15x15"),
                       baslikEkle(n15x32(yakin), "sele modu 15x15 (x32)")},
                      3, 460, 340));

    r.kaydet(cikti + "/g1_rapor.txt");
    return 0;
}
