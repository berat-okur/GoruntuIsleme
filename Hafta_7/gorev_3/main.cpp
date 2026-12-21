// Hafta 7 - Görev 3: Gürültülü veriyi Gauss ve medyan filtreleriyle temizleme
//
// Görev 2'nin gurultuEkle fonksiyonuyla bozulan sinyal Gauss ve medyan filtrelerinden
// geçirilir: her biri ayrı ayrı ve sırasıyla arka arkaya (önce Gauss, sonra medyan; ve ters sıra).
// Sonuçlar temiz sinyalle karşılaştırılır (MSE, SNR). Medyan filtrenin
// asıl üstünlüğünü göstermek için ek olarak dürtü (ani sıçrama) gürültüsü de denenir.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_3/gorev_3 [cikti_klasoru]
// Çıktılar: sonuclar/g3_filtreler.png, sonuclar/g3_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 3: Gauss ve medyan filtreleri");
    r.satir("============================================================");

    const size_t N = 256;
    const double fs = 256.0;
    Sinyal temiz(N);
    sinusDoldur(temiz, 0.0, 10.0, 5.0, fs);
    Sinyal gurultulu = gurultuEkle(temiz, 0.3);   // Görev 2

    // Dürtü gürültüsü: elemanların %6'sı +-20'ye sıçrar (sabit tohum)
    Sinyal durtulu = temiz;
    {
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> d(0, 1);
        for (auto& e : durtulu)
            if (d(rng) < 0.06) e = d(rng) < 0.5 ? 20.0 : -20.0;
    }

    struct Filtre {
        std::string ad;
        Sinyal (*f)(const Sinyal&, int, double);
        int k;
        double s;
    };
    auto gauss = [](const Sinyal& x, int k, double s) { return gaussFiltre1D(x, k, s); };
    auto medyan = [](const Sinyal& x, int k, double) { return medyanFiltre1D(x, k); };
    std::vector<Filtre> filtreler = {{"Gauss k=5, sigma=1", gauss, 5, 1.0}, {"Gauss k=9, sigma=2", gauss, 9, 2.0},
                                     {"medyan k=5", medyan, 5, 0}, {"medyan k=9", medyan, 9, 0}};

    std::vector<cv::Mat> grafikler;
    for (int durum = 0; durum < 2; ++durum) {
        const Sinyal& x = durum == 0 ? gurultulu : durtulu;
        r.satir("");
        r.satir(durum == 0 ? "a) gurultuEkle(v, 0.3): duzgun dagilimli surekli gurultu"
                           : "b) durtu gurultusu: orneklerin %6'si +-20'ye sicriyor");
        r.satir(fmt("  %-34s %10s %10s", "", "MSE", "SNR (dB)"));
        r.satir(fmt("  %-34s %10.3f %10.1f", "filtresiz", mse1D(x, temiz), snrDb(temiz, x)));
        Sinyal enIyiGauss, enIyiMedyan;
        double eg = 1e9, em = 1e9;
        for (const auto& f : filtreler) {
            Sinyal y = f.f(x, f.k, f.s);
            double m = mse1D(y, temiz);
            r.satir(fmt("  %-34s %10.3f %10.1f", f.ad.c_str(), m, snrDb(temiz, y)));
            if (f.ad[0] == 'G' && m < eg) eg = m, enIyiGauss = y;
            if (f.ad[0] == 'm' && m < em) em = m, enIyiMedyan = y;
        }
        // Sırasıyla: önce Gauss, sonra medyan (ve ters sıra)
        Sinyal gm = medyanFiltre1D(gaussFiltre1D(x, 5, 1.0), 5);
        Sinyal mg = gaussFiltre1D(medyanFiltre1D(x, 5), 5, 1.0);
        r.satir(fmt("  %-34s %10.3f %10.1f", "sirasiyla Gauss(5,1) -> medyan 5", mse1D(gm, temiz), snrDb(temiz, gm)));
        r.satir(fmt("  %-34s %10.3f %10.1f", "sirasiyla medyan 5 -> Gauss(5,1)", mse1D(mg, temiz), snrDb(temiz, mg)));
        grafikler.push_back(cizgiGrafik({{x, {190, 190, 255}, durum == 0 ? "gurultulu (oran 0.3)" : "durtu gurultulu", 1},
                                         {temiz, {150, 150, 150}, "temiz", 2},
                                         {enIyiGauss, {0, 150, 0}, "en iyi Gauss", 2},
                                         {enIyiMedyan, {200, 60, 0}, "en iyi medyan", 2}},
                                        durum == 0 ? "Gorev 3 - surekli gurultu" : "Gorev 3 - durtu gurultusu", "zaman (s)",
                                        "genlik", 0, 1 / fs, {900, 300}));
    }
    cv::imwrite(cikti + "/g3_filtreler.png", altAlta(grafikler));

    r.satir("");
    r.satir("Yorum:");
    r.satir("- Surekli (duzgun dagilimli) gurultude Gauss filtresi daha iyi: her ornegi komsularinin");
    r.satir("  agirlikli ortalamasiyla degistirir, rastgele sapmalar birbirini goturur. Medyan da");
    r.satir("  gurultuyu azaltir ama ortalama kadar etkili degildir.");
    r.satir("- Durtu gurultusunde medyan cok daha iyi: pencerede sicrayan ornek siralamada uca duser,");
    r.satir("  ortadaki deger temiz kalir. Gauss ise sicramayi komsularina yayar (tepecikler kalir).");
    r.satir("- Sirasiyla uygulama (Gauss -> medyan): surekli gurultude ayni pencereli Gauss'tan (0.745) biraz iyi (0.650),");
    r.satir("  durtu gurultusunde once medyan uygulanmali: medyan -> Gauss en iyi sonuc (1.072); Gauss once");
    r.satir("  uygulanirsa sicramayi komsularina yayar ve medyan onu artik aykiri deger olarak goremez (4.219).");
    r.satir("- Pencere buyudukce gurultu daha cok bastirilir ama sinusun tepeleri de basiklasir;");
    r.satir("  5 Hz'lik sinyalde bir periyot 51 ornek, k = 9 hala sinyali bozmuyor.");
    r.satir("Cikti: g3_filtreler.png");
    r.kaydet(cikti + "/g3_rapor.txt");
    return 0;
}
