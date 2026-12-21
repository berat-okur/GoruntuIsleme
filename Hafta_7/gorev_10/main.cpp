// Hafta 7 - Görev 10: Alçak, yüksek, bant geçiren ve bant durduran filtreler
//
// Frekans uzayında dört filtre (ideal ve Gauss tipleri):
//   alçak geçiren (AG)  : D <= D0 geçer
//   yüksek geçiren (YG) : D >  D0 geçer
//   bant geçiren (BG)   : D0 < D < D1 geçer
//   bant durduran (BD)  : D0 < D < D1 durdurulur
// (D: merkezlenmiş spektrumda merkeze uzaklık). Görüntü ve gürültülü halleri
// (Gauss sigma = 25, tuz-biber %5) üzerinde uygulanır. Sonuçların etkisi ölçülür:
//   gürültü   : sonucun orijinale MSE'si (gürültülü girdide)
//   kenarlar  : Sobel gradyan büyüklüğünün ortalaması (kenar gücü)
//   parlaklık : ortalama gri değer
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_10/gorev_10 [cikti_klasoru] [veri_klasoru]
// Çıktılar: sonuclar/g10_filtreler_<ideal|gauss>.png, g10_maskeler.png, g10_olcumler.csv, g10_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    const std::string veri = argVeya(argc, argv, 2, "veri");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 10: alcak, yuksek, bant geciren ve bant durduran filtreler");
    r.satir("============================================================");

    const double D0 = 30, D1 = 70;   // AG/YG kesim: D0; bant: D0..D1
    cv::Mat orj = fotografResmi(veri);
    std::vector<std::pair<std::string, cv::Mat>> girdiler = {
        {"orijinal", orj}, {"Gauss s=25", gaussGurultusu(orj, 25)}, {"tuz-biber %5", tuzBiberGurultusu(orj, 0.05)}};
    struct F {
        std::string tip, kisa;
    };
    std::vector<F> filtreler = {{"alcak", "AG"}, {"yuksek", "YG"}, {"bant_geciren", "BG"}, {"bant_durduran", "BD"}};

    r.satir(fmt("Kesim: D0 = %.0f, bant D0..D1 = %.0f..%.0f (256 x 256 spektrumda, en buyuk D = 181)", D0, D0, D1));
    r.satir("Yuksek ve bant geciren filtre DC'yi (ortalama parlakligi) sildigi icin sonuc ortalamasi ~0 olur;");
    r.satir("gostermek icin bu ikisinin ciktisina +128 eklenir (olcumler eklemeden once yapilir).");

    std::ofstream csv(cikti + "/g10_olcumler.csv");
    csv << "tip,girdi,filtre,mse_orijinale,kenar_gucu,ortalama_parlaklik\n";
    for (bool ideal : {true, false}) {
        const std::string tipAd = ideal ? "ideal" : "gauss";
        r.satir("");
        r.satir(fmt("--- %s filtreler ---", ideal ? "Ideal (keskin kesim)" : "Gauss (yumusak kesim)"));
        r.satir(fmt("  %-14s %-8s %14s %12s %12s", "girdi", "filtre", "MSE(orijinal)", "kenar gucu", "ortalama"));
        std::vector<cv::Mat> kutular;
        for (const auto& [gad, g] : girdiler) {
            cv::Mat H = dft2D(g);
            r.satir(fmt("  %-14s %-8s %14.1f %12.1f %12.1f", gad.c_str(), "yok", mse(orj, g), kenarGucu(g), cv::mean(g)[0]));
            csv << tipAd << "," << gad << ",yok," << mse(orj, g) << "," << kenarGucu(g) << "," << cv::mean(g)[0] << "\n";
            kutular.push_back(kutu(g, gad));
            for (const auto& f : filtreler) {
                cv::Mat y = idft2D(maskeUygula(H, filtreMaskesi(H.size(), f.tip, ideal, D0, D1)));
                double ort = cv::mean(y)[0], kg = kenarGucu(y), m = mse(orj, y);
                r.satir(fmt("  %-14s %-8s %14.1f %12.1f %12.1f", "", f.kisa.c_str(), m, kg, ort));
                csv << tipAd << "," << gad << "," << f.kisa << "," << m << "," << kg << "," << ort << "\n";
                bool kaydir = f.tip == "yuksek" || f.tip == "bant_geciren";
                kutular.push_back(kutu(sekizBit(y, kaydir ? 128 : 0), f.kisa + (kaydir ? " (+128)" : "")));
            }
        }
        cv::imwrite(cikti + "/g10_filtreler_" + tipAd + ".png", izgara(kutular, 5));
    }

    // Maskeler
    std::vector<cv::Mat> mk;
    for (bool ideal : {true, false})
        for (const auto& f : filtreler) {
            cv::Mat m = merkezle(filtreMaskesi({256, 256}, f.tip, ideal, D0, D1)), u8;
            m.convertTo(u8, CV_8U, 255);
            mk.push_back(kutu(u8, std::string(ideal ? "ideal " : "Gauss ") + f.kisa, 160));
        }
    cv::imwrite(cikti + "/g10_maskeler.png", izgara(mk, 4));

    r.satir("");
    r.satir("Yorum (olcumler yukaridaki tablolardan):");
    r.satir("- Gurultu: alcak geciren (AG) filtre gurultulu resimde MSE'yi en cok dusuren filtre (Gauss");
    r.satir("  gurultusunde 567 -> 198 ideal / 145 Gauss; tuz-biberde 1050 -> 225 / 177). Gurultu enerjisi");
    r.satir("  yuksek frekanslarda. Bant durduran (BD) 30..70 bandini siler ama D > 70'teki gurultuyu");
    r.satir("  gecirdigi icin az etkili: ideal BD'de MSE neredeyse ayni, Gauss BD'de biraz dusuyor.");
    r.satir("  Yuksek ve bant geciren filtreler resmin yapisini (dusuk frekanslar) attigi icin MSE cok buyuk;");
    r.satir("  gurultuyu temizlemezler, ciktilari gurultu ve kenar deseni agirlikli.");
    r.satir("- Kenar gecisleri: AG kenarlari yumusatir, kenar gucunu azaltir (resim bulaniklasir). YG sadece");
    r.satir("  kenarlari ve ince ayrintilari birakir; gurultulu resimde YG'nin kenar gucu gurultuden sisiyor.");
    r.satir("  BG orta frekanslari (orta boy yapilar, kalin kenarlar) birakir; BD bu bandi silip yumusak");
    r.satir("  gecisleri ve ince ayrintilari tutar.");
    r.satir("- Genel parlaklik: DC (ortalama) AG ve BD'de korunur, ortalama degismez. YG ve BG DC'yi sildigi");
    r.satir("  icin ortalama 0'a iner: resim tamamen kararir, sadece degisimler kalir.");
    r.satir("- Ideal ve Gauss: ideal filtre keskin kesimi yuzunden kenarlarin cevresinde halkalanma (ringing)");
    r.satir("  yapar; Gauss filtre yumusak kesimli oldugu icin halkalanma yoktur. Ayni D0'da Gauss AG daha");
    r.satir("  az ayrinti tutar (kesimi daha erken baslar).");
    r.satir("Ciktilar: g10_filtreler_ideal.png, g10_filtreler_gauss.png, g10_maskeler.png, g10_olcumler.csv");
    r.kaydet(cikti + "/g10_rapor.txt");
    return 0;
}
