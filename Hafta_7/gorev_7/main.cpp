// Hafta 7 - Görev 7: 2 boyutlu DFT fonksiyonu
//
// dft2D(resim): tek kanallı bir resmi girdi alır ve harmonik matrisini döndürür
// (CV_64FC2: her eleman F(u, v)'nin gerçek ve sanal kısmı). Hazır cv::dft kullanılmaz:
// 2B DFT ayrışabilir olduğu için önce her satıra, sonra her sütuna kendi yazdığımız
// 1B radix-2 FFT (Görev 4'teki dft1D ile aynı sonucu verir) uygulanır:
//   F(u, v) = sum_x sum_y f(x, y) e^{-j 2 pi (u x / M + v y / N)}
// Sonuç cv::dft ile karşılaştırılarak doğrulanır, ters dönüşümle resim geri elde edilir.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_7/gorev_7 [cikti_klasoru] [veri_klasoru]
// Çıktılar: sonuclar/g7_spektrum.png, sonuclar/g7_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    const std::string veri = argVeya(argc, argv, 2, "veri");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 7: 2 boyutlu DFT fonksiyonu");
    r.satir("============================================================");

    std::vector<std::pair<std::string, cv::Mat>> resimler = {{"kare (sentetik)", kareResmi()},
                                                             {"kahve (fotograf)", fotografResmi(veri)}};
    std::vector<cv::Mat> kutular;
    for (const auto& [ad, img] : resimler) {
        auto t0 = std::chrono::steady_clock::now();
        cv::Mat H = dft2D(img);   // harmonik matrisi
        double msBiz = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // Doğrulama: cv::dft ile aynı mı?
        cv::Mat f, C;
        img.convertTo(f, CV_64F);
        auto t1 = std::chrono::steady_clock::now();
        cv::dft(f, C, cv::DFT_COMPLEX_OUTPUT);
        double msCv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        double fark = cv::norm(H, C, cv::NORM_INF), olcek = cv::norm(C, cv::NORM_INF);
        // Ters dönüşüm resmi geri vermeli
        cv::Mat geri = idft2D(H);
        double geriFark = cv::norm(geri, f, cv::NORM_INF);

        cv::Vec2d dc = H.at<cv::Vec2d>(0, 0);
        r.satir("");
        r.satir(fmt("%s: %d x %d", ad.c_str(), img.cols, img.rows));
        r.satir(fmt("  harmonik matrisi: %d x %d, tur CV_64FC2 (gercek, sanal)", H.cols, H.rows));
        r.satir(fmt("  F(0,0) = %.0f = piksel toplami (%.0f), ortalama parlaklik = F(0,0) / MN = %.2f", dc[0],
                    cv::sum(f)[0], dc[0] / img.total()));
        r.satir(fmt("  cv::dft ile en buyuk fark: %.2e (en buyuk |F| = %.2e, bagil %.1e)", fark, olcek, fark / olcek));
        r.satir(fmt("  ters 2B DFT ile resim arasindaki en buyuk fark: %.2e", geriFark));
        r.satir(fmt("  sure: dft2D %.1f ms, cv::dft %.1f ms", msBiz, msCv));
        r.satir(fmt("  yuksek frekans enerjisi payi (merkeze uzaklik > 32): %%%.1f", 100 * yuksekFrekansPayi(H, 32)));

        kutular.push_back(kutu(img, ad));
        kutular.push_back(kutu(spektrumGorseli(H), "log(1+|F|), merkezlenmis"));
    }
    cv::imwrite(cikti + "/g7_spektrum.png", izgara(kutular, 2));

    r.satir("");
    r.satir("Yorum:");
    r.satir("- Spektrumun merkezi (DC) resmin ortalama parlakligidir; merkezden uzaklastikca frekans artar.");
    r.satir("- Kare: keskin yatay ve dikey kenarlari oldugu icin spektrumda yatay ve dikey eksenler uzerinde");
    r.satir("  sinc (sin x / x) seklinde azalan cizgiler var. Kare 64 piksel genisliginde, sinc'in sifirlari");
    r.satir("  256 / 64 = 4 frekans aralikla tekrarlaniyor.");
    r.satir("- Fotograf: enerji merkezde (dusuk frekanslarda) toplaniyor, yuksek frekanslara dogru hizla azaliyor;");
    r.satir("  dogal resimlerin cogu yavas degisen bolgelerden olusur. Fincan ve tabaginin kenarlari");
    r.satir("  spektrumda merkezden gecen egik cizgiler olarak goruluyor (kenara dik yonde).");
    r.satir("Cikti: g7_spektrum.png");
    r.kaydet(cikti + "/g7_rapor.txt");
    return 0;
}
