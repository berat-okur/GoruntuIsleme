// Hafta 7 - Görev 1: Sinüs sinyali üreten fonksiyon
//
// sinusDoldur(v, faz, genlik, frekans, ornekleme): verilen vektörü
//   x[n] = genlik * sin(2*pi*frekans*n/ornekleme + faz)
// değerleriyle doldurur. sinusDoldurPeriyot aynı işi periyotla yapar (frekans = 1/periyot).
// Vektörün boyutu 2'nin kuvveti olmalıdır; değilse fonksiyon hata fırlatır.
// Fonksiyonlar ortak/fft_ortak.hpp içindedir (sonraki görevler de kullanır).
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_1/gorev_1 [cikti_klasoru]
// Çıktılar: sonuclar/g1_sinus.png, g1_vektor_ve_dalga.png, g1_vektor.csv, g1_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 1: sinus sinyali ureten fonksiyon");
    r.satir("============================================================");

    const size_t N = 256;          // 2^8 ornek
    const double fs = 256.0;       // ornekleme frekansi (Hz): sinyal 1 saniye
    r.satir(fmt("N = %zu (2^8), ornekleme = %.0f Hz, sure = %.2f s", N, fs, N / fs));

    // Üç farklı parametre seti
    struct Ornek {
        double faz, genlik, frekans;
        bool periyotla;
        cv::Scalar renk;
    };
    std::vector<Ornek> ornekler = {{0.0, 10.0, 5.0, false, {200, 80, 0}},
                                   {PI / 2, 6.0, 3.0, false, {0, 140, 0}},
                                   {PI, 3.0, 0.1, true, {0, 0, 210}}};   // periyot 0.1 s = 10 Hz
    std::vector<Seri> seriler;
    r.satir("");
    r.satir(fmt("  %-34s %8s %8s %10s %14s", "parametreler", "en buyuk", "en kucuk", "x[0]", "sifir gecisi"));
    for (const auto& o : ornekler) {
        Sinyal v(N);
        std::string ad;
        double f = o.frekans;
        if (o.periyotla) {
            sinusDoldurPeriyot(v, o.faz, o.genlik, o.frekans, fs);
            ad = fmt("faz=%.2f, A=%.0f, T=%.1f s (f=%.0f Hz)", o.faz, o.genlik, o.frekans, 1 / o.frekans);
            f = 1 / o.frekans;
        } else {
            sinusDoldur(v, o.faz, o.genlik, o.frekans, fs);
            ad = fmt("faz=%.2f, A=%.0f, f=%.0f Hz", o.faz, o.genlik, o.frekans);
        }
        // Doğrulama: en büyük değer = genlik, x[0] = A sin(faz), 1 sn'de 2f sıfır geçişi
        int gecis = 0;
        for (size_t i = 1; i < N; ++i) gecis += (v[i - 1] < 0) != (v[i] < 0);
        r.satir(fmt("  %-34s %8.3f %8.3f %10.3f %8d (2f=%.0f)", ad.c_str(), *std::max_element(v.begin(), v.end()),
                    *std::min_element(v.begin(), v.end()), v[0], gecis, 2 * f));
        seriler.push_back({v, o.renk, ad});
    }
    cv::imwrite(cikti + "/g1_sinus.png",
                cizgiGrafik(seriler, "Gorev 1 - sinusDoldur ile uretilen sinyaller (N = 256)", "zaman (s)", "genlik", 0, 1 / fs));

    // Vektörün kendisi ve sürekli sinüs dalgası: ilk sinyalin ilk 64 örneği (0.25 s) nokta olarak,
    // aynı aralıkta 16 kat sık örneklenmiş sürekli dalga çizgi olarak. Vektör, dalganın örnekleridir.
    {
        Sinyal v(N);
        sinusDoldur(v, 0.0, 10.0, 5.0, fs);
        const int goster = 64, sik = 16;
        Sinyal dalga(goster * sik);
        for (int i = 0; i < goster * sik; ++i) dalga[i] = 10.0 * std::sin(2.0 * PI * 5.0 * (i / (fs * sik)));
        Sinyal noktalar(goster * sik, std::nan(""));   // vektör elemanları dalganın örnek anlarında
        for (int n = 0; n < goster; ++n) noktalar[n * sik] = v[n];
        cv::Mat g = cizgiGrafik({{dalga, {200, 200, 200}, "surekli dalga: 10 sin(2 pi 5 t)", 2},
                                 {noktalar, {200, 80, 0}, "vektor elemanlari v[n] (sinusDoldur)", 2, true}},
                                "Gorev 1 - olusturulan vektor (noktalar) ve sinuzoidal dalga (cizgi), ilk 64 ornek",
                                "zaman (s)", "genlik", 0, 1 / (fs * sik), {900, 330});
        cv::imwrite(cikti + "/g1_vektor_ve_dalga.png", g);
        std::ofstream f(cikti + "/g1_vektor.csv");
        f << "n,t_s,v_n\n";
        for (size_t n = 0; n < N; ++n) f << n << "," << n / fs << "," << v[n] << "\n";
        std::string ilk = "Vektorun ilk 8 elemani (faz=0, A=10, f=5 Hz):";
        for (int n = 0; n < 8; ++n) ilk += fmt(" %.3f", v[n]);
        r.satir("");
        r.satir(ilk);
        r.satir("Vektorun 256 elemaninin tamami g1_vektor.csv dosyasinda.");
    }

    // 2'nin kuvveti olmayan boyut reddedilir
    r.satir("");
    try {
        Sinyal yanlis(300);
        sinusDoldur(yanlis, 0, 1, 5, fs);
        r.satir("HATA: 300 elemanli vektor kabul edildi");
    } catch (const std::invalid_argument& e) {
        r.satir(fmt("300 elemanli vektor reddedildi: \"%s\"", e.what()));
    }
    r.satir("");
    r.satir("Kontrol: her sinyalin en buyuk degeri genligine esit, x[0] = A*sin(faz) (faz=pi/2 icin A),");
    r.satir("1 saniyede 2f sifir gecisi var (faz=0'da baslangic sifiri sayilmadigi icin bir eksik olabilir).");
    r.satir("Ciktilar: g1_sinus.png, g1_vektor_ve_dalga.png, g1_vektor.csv");
    r.kaydet(cikti + "/g1_rapor.txt");
    return 0;
}
