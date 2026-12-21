// Hafta 7 - Görev 2: Gürültü ekleyen fonksiyon
//
// gurultuEkle(v, oran): girdi vektöründeki her elemana
//   u * oran * genlik(v),   u ~ Duzgun[-1, 1]
// eklenir. genlik(v) vektörün en büyük mutlak değeridir; böylece gürültü sinyalin
// genliğiyle orantılıdır. oran [0, 1] dışındaysa fonksiyon hata fırlatır.
// Rastgele sayı üreteci sabit tohumludur: sonuç her çalıştırmada aynıdır.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_2/gorev_2 [cikti_klasoru]
// Çıktılar: sonuclar/g2_gurultu.png, sonuclar/g2_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 2: gurultu ekleyen fonksiyon");
    r.satir("============================================================");

    const size_t N = 256;
    const double fs = 256.0;
    Sinyal temiz(N);
    sinusDoldur(temiz, 0.0, 10.0, 5.0, fs);   // Görev 1'in fonksiyonu
    r.satir("Girdi: 10 * sin(2*pi*5*t), N = 256, genlik = 10");
    r.satir("");
    r.satir(fmt("  %-8s %18s %16s %12s", "oran", "en buyuk |gurultu|", "gurultu std", "SNR (dB)"));

    std::vector<cv::Mat> grafikler;
    for (double oran : {0.0, 0.1, 0.3, 0.6, 1.0}) {
        Sinyal g = gurultuEkle(temiz, oran);
        double mx = 0, s2 = 0;
        for (size_t i = 0; i < N; ++i) {
            double e = g[i] - temiz[i];
            mx = std::max(mx, std::abs(e));
            s2 += e * e;
        }
        r.satir(fmt("  %-8.1f %18.3f %16.3f %12.1f", oran, mx, std::sqrt(s2 / N), snrDb(temiz, g)));
        if (oran == 0.1 || oran == 0.3 || oran == 0.6)
            grafikler.push_back(cizgiGrafik({{temiz, {170, 170, 170}, "temiz", 2}, {g, {0, 0, 210}, fmt("gurultulu, oran = %.1f", oran), 1}},
                                            fmt("Gorev 2 - gurultuEkle(v, %.1f)", oran), "zaman (s)", "genlik", 0, 1 / fs,
                                            {900, 260}));
    }
    cv::imwrite(cikti + "/g2_gurultu.png", altAlta(grafikler));

    r.satir("");
    r.satir("Gurultu duzgun dagilimli oldugu icin en buyuk |gurultu| <= oran * genlik ve");
    r.satir("standart sapma ~ oran * genlik / sqrt(3) (oran 0.3 icin 3 / 1.73 = 1.73).");
    r.satir("Oran iki katina cikinca SNR yaklasik 6 dB duser (gurultu gucu 4 kat).");

    r.satir("");
    for (double yanlis : {-0.2, 1.5}) {
        try {
            gurultuEkle(temiz, yanlis);
            r.satir(fmt("HATA: oran %.1f kabul edildi", yanlis));
        } catch (const std::invalid_argument& e) {
            r.satir(fmt("oran %.1f reddedildi: \"%s\"", yanlis, e.what()));
        }
    }
    r.satir("Cikti: g2_gurultu.png");
    r.kaydet(cikti + "/g2_rapor.txt");
    return 0;
}
