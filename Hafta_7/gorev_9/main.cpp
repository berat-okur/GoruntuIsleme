// Hafta 7 - Görev 9: Gürültülü resimlerden ters DFT ile orijinale dönme ve ölçütler
//
// Gürültülü resmin harmonik matrisi (dft2D) değiştirilmeden ters çevrilirse yine aynı
// gürültülü resim çıkar (DFT kayıpsızdır). Orijinale yaklaşmak için ters dönüşümden önce
// gürültünün yoğun olduğu harmonikler bastırılır:
//   a) filtresiz ters DFT            : karşılaştırma için
//   b) Gauss alçak geçiren (D0)      : yüksek frekanslar yumuşakça bastırılır
//   c) harmonik eşikleme (%p)        : en büyük genlikli harmoniklerin %p'si tutulur (Görev 6'nın 2B hali)
// Orijinal ile yeniden üretilen resim arasındaki fark ZMNCC ile ölçülür; ayrıca MSE, PSNR,
// MAE ve SSIM hesaplanıp karşılaştırılır.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_9/gorev_9 [cikti_klasoru] [veri_klasoru]
// Çıktılar: sonuclar/g9_geri_donus.png, sonuclar/g9_metrikler.csv, sonuclar/g9_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

// En büyük genlikli harmoniklerin 'pay' kadarını tutar, kalanları sıfırlar
static cv::Mat harmonikEsikle(const cv::Mat& H, double pay) {
    cv::Mat g = genlik2D(H);
    std::vector<double> v(g.begin<double>(), g.end<double>());
    size_t k = static_cast<size_t>((1 - pay) * v.size());
    std::nth_element(v.begin(), v.begin() + k, v.end());
    double esik = v[k];
    cv::Mat maske;
    cv::compare(g, esik, maske, cv::CMP_GE);
    maske.convertTo(maske, CV_64F, 1.0 / 255);
    return maskeUygula(H, maske);
}

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    const std::string veri = argVeya(argc, argv, 2, "veri");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 9: ters DFT ile orijinale donme ve benzerlik olcutleri");
    r.satir("============================================================");

    cv::Mat orj = fotografResmi(veri);
    std::vector<std::pair<std::string, cv::Mat>> gurultulu = {{"Gauss sigma = 25", gaussGurultusu(orj, 25)},
                                                              {"tuz-biber %5", tuzBiberGurultusu(orj, 0.05)}};
    std::ofstream csv(cikti + "/g9_metrikler.csv");
    csv << "gurultu,yontem,ZMNCC,MSE,PSNR,MAE,SSIM\n";
    std::vector<cv::Mat> kutular;

    auto satir = [&](const std::string& g, const std::string& y, const cv::Mat& m) {
        double z = zmncc(orj, m), e = mse(orj, m), p = psnr(orj, m), a = mae(orj, m), s = ssim(orj, m);
        r.satir(fmt("  %-36s %7.4f %9.1f %8.2f %7.2f %7.4f", y.c_str(), z, e, p, a, s));
        csv << g << "," << y << "," << z << "," << e << "," << p << "," << a << "," << s << "\n";
        return z;
    };

    for (const auto& [gad, g] : gurultulu) {
        cv::Mat H = dft2D(g);
        r.satir("");
        r.satir("Gurultu: " + gad + " (kahve, 256 x 256)");
        r.satir(fmt("  %-36s %7s %9s %8s %7s %7s", "yontem", "ZMNCC", "MSE", "PSNR", "MAE", "SSIM"));
        satir(gad, "gurultulu resim (islem yok)", g);
        cv::Mat duz = sekizBit(idft2D(H));
        satir(gad, "a) filtresiz ters DFT", duz);
        cv::Mat enIyi;
        std::string enIyiAd;
        double enIyiZ = -2;
        for (double d0 : {20.0, 35.0, 50.0, 80.0}) {
            cv::Mat y = sekizBit(idft2D(maskeUygula(H, filtreMaskesi(H.size(), "alcak", false, d0))));
            double z = satir(gad, fmt("b) Gauss alcak geciren D0 = %.0f", d0), y);
            if (z > enIyiZ) enIyiZ = z, enIyi = y, enIyiAd = fmt("Gauss AG D0=%.0f", d0);
        }
        for (double p : {0.02, 0.05, 0.10}) {
            cv::Mat y = sekizBit(idft2D(harmonikEsikle(H, p)));
            double z = satir(gad, fmt("c) en buyuk %%%.0f harmonik", 100 * p), y);
            if (z > enIyiZ) enIyiZ = z, enIyi = y, enIyiAd = fmt("en buyuk %%%.0f harmonik", 100 * p);
        }
        // Karşılaştırma için uzaysal medyan (frekans yöntemi değil)
        cv::Mat med;
        cv::medianBlur(g, med, 3);
        satir(gad, "(karsilastirma) uzaysal medyan 3x3", med);

        kutular.push_back(kutu(orj, "orijinal"));
        kutular.push_back(kutu(g, gad));
        kutular.push_back(kutu(duz, "filtresiz ters DFT"));
        kutular.push_back(kutu(enIyi, "en iyi: " + enIyiAd));
    }
    cv::imwrite(cikti + "/g9_geri_donus.png", izgara(kutular, 4));

    // ZMNCC'nin parlaklık / kontrast değişimine duyarsızlığı
    r.satir("");
    r.satir("Olcutlerin parlaklik ve kontrast degisimine tepkisi (orijinal ile 0.6 * I + 60 arasinda):");
    r.satir(fmt("  %-36s %7s %9s %8s %7s %7s", "", "ZMNCC", "MSE", "PSNR", "MAE", "SSIM"));
    cv::Mat pk;
    orj.convertTo(pk, CV_8U, 0.6, 60);
    satir("parlaklik", "0.6 * I + 60", pk);
    cv::Mat kay;
    cv::Mat T = (cv::Mat_<double>(2, 3) << 1, 0, 2, 0, 1, 0);
    cv::warpAffine(orj, kay, T, orj.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    satir("kayma", "2 piksel saga kayma", kay);

    r.satir("");
    r.satir("Yorum:");
    r.satir("- Filtresiz ters DFT gurultulu resmi aynen geri verir (DFT kayipsiz): gurultu harmoniklerde");
    r.satir("  saklanmaya devam eder. Orijinale yaklasmak icin ters donusumden once gurultunun yogun oldugu");
    r.satir("  yuksek frekanslar bastirilmalidir.");
    r.satir("- Gauss gurultusunde Gauss alcak geciren filtre ZMNCC'yi ve PSNR'yi belirgin artirir; D0 cok");
    r.satir("  kucukse resim bulaniklasir (kenarlar kaybolur), cok buyukse gurultu kalir.");
    r.satir("- En iyi D0 olcute gore degisiyor: ZMNCC ve PSNR D0 = 35-50'yi, SSIM D0 = 20-35'i seciyor.");
    r.satir("- Harmonik esikleme (en buyuk %p'yi tutmak) Gauss alcak geciren kadar iyi degil: gurultu");
    r.satir("  harmonikleri de buyuk olabildigi icin tutulanlarin arasina karisiyor.");
    r.satir("- Tuz-biber gurultusunde alcak geciren filtre de iyilestiriyor (PSNR 17.9 -> 25.9) ama tek");
    r.satir("  piksellik 0/255 darbelerini silmiyor, cevresine yayip lekeye ceviriyor: MAE 6.4'ten 8.3'e");
    r.satir("  cikiyor (daha cok piksel biraz bozuluyor). Uzaysal medyan bu gurultude cok daha iyi");
    r.satir("  (PSNR 32.1, SSIM 0.94); frekans uzayi bu gurultu tipi icin uygun degil.");
    r.satir("");
    r.satir("Olcutlerin avantaj ve dezavantajlari:");
    r.satir("  ZMNCC : + ortalama cikarilip normalize edildigi icin parlaklik ve kontrast degisimine duyarsiz");
    r.satir("            (0.6 I + 60 icin 1.0000); yapisal benzerligi olcer, -1..1 araligi yorumu kolay.");
    r.satir("          - Ayni sebeple parlaklik hatasini goremez; yerel bozulmalari tek sayida ortalar.");
    r.satir("  MSE   : + basit, hizli, turevlenebilir; piksel piksel hata.");
    r.satir("          - Olcegi resme bagli; parlaklik kaymasina ve 2 piksellik kaymaya bile cok duyarli,");
    r.satir("            insan algisiyla iliskisi zayif.");
    r.satir("  PSNR  : + MSE'nin dB cinsinden hali, farkli resimler arasinda karsilastirmasi kolay.");
    r.satir("          - MSE'nin butun zayifliklarini tasir.");
    r.satir("  MAE   : + ortalama mutlak hata, buyuk hatalara MSE kadar duyarli degil (aykiri degere dayanikli).");
    r.satir("            Tuz-biber orneginde MSE iyilesme gosterirken MAE kotulesme gosteriyor: olcutler ayni");
    r.satir("            sonucu farkli yorumlayabilir, tek olcute bakmak yaniltici olabilir.");
    r.satir("          - Yine piksel bazli, yapiyi gormez.");
    r.satir("  SSIM  : + parlaklik, kontrast ve yapiyi ayri ayri olcer; insan algisina en yakin olcut.");
    r.satir("          - Hesabi daha agir, pencere boyutuna bagli; kaymaya karsi yine duyarli.");
    r.satir("Ciktilar: g9_geri_donus.png, g9_metrikler.csv");
    r.kaydet(cikti + "/g9_rapor.txt");
    return 0;
}
