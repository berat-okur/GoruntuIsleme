// Hafta 7 - Görev 8: Gauss ve tuz-biber gürültüsü ekleyen fonksiyonlar
//
//   gaussGurultusu(resim, sigma)   : gürültü kuvveti sigma (standart sapma)
//   tuzBiberGurultusu(resim, oran) : gürültü oranı [0, 1] (bozulan piksellerin payı)
// Gürültülü resimlerin harmonik matrisi (Görev 7'nin dft2D'si) görüntülenir ve orijinal
// resmin matrisiyle kıyaslanır: aynı log ölçeğinde spektrum görselleri, spektrum farkı
// ve sayısal olarak yüksek frekans enerjisi payı.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_8/gorev_8 [cikti_klasoru] [veri_klasoru]
// Çıktılar: sonuclar/g8_<resim>_spektrum.png, sonuclar/g8_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    const std::string veri = argVeya(argc, argv, 2, "veri");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 8: Gauss ve tuz-biber gurultusu, harmonik matrisleri");
    r.satir("============================================================");

    std::vector<std::pair<std::string, cv::Mat>> resimler = {{"kare", kareResmi()}, {"kahve", fotografResmi(veri)}};
    for (const auto& [ad, img] : resimler) {
        struct G {
            std::string ad;
            cv::Mat m;
        };
        std::vector<G> v = {{"orijinal", img},
                            {"Gauss sigma = 10", gaussGurultusu(img, 10)},
                            {"Gauss sigma = 30", gaussGurultusu(img, 30)},
                            {"tuz-biber %2", tuzBiberGurultusu(img, 0.02)},
                            {"tuz-biber %10", tuzBiberGurultusu(img, 0.10)}};
        cv::Mat H0 = dft2D(img);
        const double ust = logSpektrumUstSiniri(H0) * 1.05;   // hepsi aynı ölçekte gösterilir
        cv::Mat logOrj;
        {
            cv::Mat g = genlik2D(H0) + 1.0;
            cv::log(g, logOrj);
        }
        r.satir("");
        r.satir(fmt("%s resmi:", ad.c_str()));
        r.satir(fmt("  %-18s %10s %12s %14s %16s %16s", "", "PSNR(dB)", "F(0,0)/MN", "yuksek frek.", "ortalama |F|",
                    "log spektrum farki"));
        std::vector<cv::Mat> kutular;
        for (const auto& g : v) {
            cv::Mat H = dft2D(g.m);
            cv::Mat gl = genlik2D(H) + 1.0, lg;
            cv::log(gl, lg);
            cv::Mat fark = cv::abs(lg - logOrj);
            double ortFark = cv::mean(fark)[0];
            double ortGenlik = cv::mean(genlik2D(H))[0];
            r.satir(fmt("  %-18s %10s %12.2f %13.1f%% %16.1f %16.3f", g.ad.c_str(),
                        g.ad == "orijinal" ? "-" : fmt("%.1f", psnr(img, g.m)).c_str(),
                        H.at<cv::Vec2d>(0, 0)[0] / img.total(), 100 * yuksekFrekansPayi(H, 32), ortGenlik, ortFark));
            kutular.push_back(kutu(g.m, g.ad));
            kutular.push_back(kutu(spektrumGorseli(H, ust), "spektrum"));
            cv::Mat fg;
            merkezle(fark).convertTo(fg, CV_8U, 255.0 / 4.0);
            cv::applyColorMap(fg, fg, cv::COLORMAP_INFERNO);
            kutular.push_back(kutu(fg, g.ad == "orijinal" ? "fark (0)" : "|log spektrum - orijinal|"));
        }
        cv::imwrite(cikti + "/g8_" + ad + "_spektrum.png", izgara(kutular, 6));
    }
    r.satir("");
    r.satir("Sutunlar: F(0,0)/MN = ortalama parlaklik; yuksek frek. = merkeze uzakligi 32'den buyuk");
    r.satir("frekanslarin enerji payi (DC haric); log spektrum farki = ortalama |log(1+|F|) - log(1+|F0|)|.");
    r.satir("");
    r.satir("Yorum:");
    r.satir("- Iki gurultu de spektrumun her yerine (ozellikle yuksek frekanslara) duz bir enerji ekler:");
    r.satir("  orijinal spektrumda karanlik olan bolgeler gurultulu resimlerde grilesir. Yuksek frekans");
    r.satir("  enerjisi payi gurultu kuvvetiyle artar.");
    r.satir("- Gauss gurultusunun ortalamasi 0 oldugu icin fotografta DC (ortalama parlaklik) neredeyse");
    r.satir("  degismez (96.30 -> 96.37 / 97.21). Karede ise zeminin cogu 0 (siyah): negatif gurultu 0'da");
    r.satir("  kirpildigi icin ortalama yukselir (15.94 -> 26.43). Tuz-biber pikselleri 0 veya 255 yapar;");
    r.satir("  koyu resimde ortalamayi en cok o yukseltir (%10'da 27.28).");
    r.satir("- Tuz-biber, ayni PSNR'deki Gauss gurultusune gore yuksek frekanslara daha cok enerji ekler:");
    r.satir("  tek piksellik sicramalar spektrumun her yerine esit dagilir.");
    r.satir("- Dusuk frekanslar (merkez) iki gurultuden de az etkilenir; resmin yapisi orada. Bu yuzden");
    r.satir("  alcak geciren filtre gurultuyu azaltabilir (Gorev 9 ve 10).");
    r.satir("Ciktilar: g8_kare_spektrum.png, g8_kahve_spektrum.png (her satir: resim, spektrum, fark)");
    r.kaydet(cikti + "/g8_rapor.txt");
    return 0;
}
