// Hafta 7 - Görev 6: Eşik tabanlı frekans filtresi
//
// frekansFiltresi(X, esik): harmonik vektöründe genliği |X_k| eşiğin altında kalan
// bütün harmonikleri sıfırlar ve ters DFT ile sinyali yeniden üretir.
// Görev 5'teki sinyallerle (s1, s2) ve birleşimleriyle (s1 + s2) test edilir.
// Eşik, en büyük harmoniğin belli bir oranı olarak seçilir; farklı oranlar denenir.
// Başarı ölçüsü: yeniden üretilen sinyalin gürültüsüz orijinale uzaklığı (MSE, SNR).
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_6/gorev_6 [cikti_klasoru]
// Çıktılar: sonuclar/g6_filtre.png, sonuclar/g6_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 6: esik tabanli frekans filtresi");
    r.satir("============================================================");

    const size_t N = 256;
    const double fs = 256.0;
    // Görev 5 ile aynı sinyaller (aynı tohumlar)
    Sinyal t1(N), t2(N);
    sinusDoldur(t1, 0.0, 12.0, 50.0, fs);
    sinusDoldur(t2, 0.0, 5.0, 30.0, fs);
    Sinyal s1 = gurultuEkle(t1, 0.2, 21), s2 = gurultuEkle(t2, 0.2, 22);
    Sinyal top(N), ttop(N);
    for (size_t i = 0; i < N; ++i) top[i] = s1[i] + s2[i], ttop[i] = t1[i] + t2[i];

    struct Durum {
        std::string ad;
        Sinyal gurultulu, temiz;
    };
    std::vector<Durum> durumlar = {{"s1 (50 Hz, A = 12)", s1, t1}, {"s2 (30 Hz, A = 5)", s2, t2}, {"s1 + s2", top, ttop}};
    const std::vector<double> oranlar = {0.005, 0.01, 0.02, 0.05, 0.2, 0.4, 0.6};

    r.satir("Esik = oran * max|X_k|. Her durumda: kalan harmonik sayisi ve yeniden uretilen sinyalin");
    r.satir("gurultusuz orijinale gore MSE'si / SNR'si. 'filtresiz' satiri gurultulu sinyalin kendisi.");
    std::vector<cv::Mat> grafikler;
    for (const auto& d : durumlar) {
        Harmonik X = dft1D(d.gurultulu);
        double mx = 0;
        for (const auto& h : X) mx = std::max(mx, std::abs(h));
        r.satir("");
        r.satir(d.ad);
        r.satir(fmt("  %-12s %10s %8s %10s %10s", "oran", "esik", "kalan", "MSE", "SNR (dB)"));
        r.satir(fmt("  %-12s %10s %8zu %10.3f %10.1f", "filtresiz", "-", N, mse1D(d.gurultulu, d.temiz), snrDb(d.temiz, d.gurultulu)));
        Sinyal secilen;
        for (double o : oranlar) {
            int kalan;
            Sinyal y = frekansFiltresi(X, o * mx, &kalan);
            r.satir(fmt("  %-12.3f %10.1f %8d %10.3f %10.1f", o, o * mx, kalan, mse1D(y, d.temiz), snrDb(d.temiz, y)));
            if (o == 0.2) secilen = y;
        }
        grafikler.push_back(cizgiGrafik({{d.gurultulu, {190, 190, 255}, "gurultulu", 1},
                                         {d.temiz, {160, 160, 160}, "gurultusuz orijinal", 3},
                                         {secilen, {0, 120, 0}, "filtre (esik = 0.2 max)", 1}},
                                        "Gorev 6 - " + d.ad, "zaman (s)", "genlik", 0, 1 / fs, {900, 260}));
    }
    cv::imwrite(cikti + "/g6_filtre.png", altAlta(grafikler));

    r.satir("");
    r.satir("Yorum:");
    r.satir("- Gurultu butun frekanslara kucuk genliklerle dagildigi, sinyal ise 1-2 buyuk harmonikte");
    r.satir("  toplandigi icin esik filtresi gurultunun buyuk kismini siler. Esik 0.05-0.4 * max arasinda");
    r.satir("  tek sinyalde sadece 2 harmonik (f ve N-f), toplamda 4 harmonik kalir; SNR 15-16 dB'den");
    r.satir("  31-36 dB'ye cikar. Kalan hata, sinyalin kendi frekansindaki gurultu payidir (silinemez).");
    r.satir("- Esik cok kucuk secilirse (0.005-0.02 * max) gurultu harmoniklerinin bir kismi esigi gecer,");
    r.satir("  kalan harmonik sayisi artar ve iyilesme azalir. En buyuk gurultu harmonigi max'in ~%4'u.");
    r.satir("- s1 + s2'de esik cok buyuk secilirse (0.6 * max) kucuk genlikli 30 Hz bileseni de silinir");
    r.satir("  (genlik orani 5 / 12 = 0.42 < 0.6) ve MSE 0.06'dan 12.5'e cikar. Esik, korunacak en kucuk");
    r.satir("  bilesenin genliginin altinda, gurultu tabaninin ustunde secilmelidir.");
    r.satir("Cikti: g6_filtre.png");
    r.kaydet(cikti + "/g6_rapor.txt");
    return 0;
}
