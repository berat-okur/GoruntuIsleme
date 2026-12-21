// Hafta 7 - Görev 4: DFT ile harmonik vektörü
//
// dft1D(x): 2'nin kuvveti uzunluktaki vektörü frekans uzayına çevirir ve harmonik
// vektörünü döndürür. Tanımdan (O(N^2)) yazılmıştır:
//   X[k] = sum_{n=0}^{N-1} x[n] e^{-j 2 pi k n / N}
// Aynı sonucu O(N log N)'de veren radix-2 FFT (fft1D) ve cv::dft ile doğrulanır.
// Fonksiyona gürültüsüz ve gürültülü vektör ayrı ayrı gönderilir, harmonik vektörleri
// karşılaştırılır.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_4/gorev_4 [cikti_klasoru]
// Çıktılar: sonuclar/g4_harmonikler.png, sonuclar/g4_harmonik_vektorleri.csv, sonuclar/g4_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 4: DFT ile harmonik vektoru");
    r.satir("============================================================");

    const size_t N = 256;
    const double fs = 256.0;   // frekans cozunurlugu fs / N = 1 Hz: X[k] tam k Hz'e karsilik gelir
    Sinyal temiz(N);
    sinusDoldur(temiz, 0.0, 10.0, 5.0, fs);
    Sinyal gurultulu = gurultuEkle(temiz, 0.3);

    auto t0 = std::chrono::steady_clock::now();
    Harmonik Xt = dft1D(temiz);
    double msDft = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    Harmonik Xg = dft1D(gurultulu);

    // ---------------- Doğrulama ----------------
    auto t1 = std::chrono::steady_clock::now();
    Harmonik F = fft1D(gurultulu);
    double msFft = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    cv::Mat cvX;
    cv::dft(cv::Mat(gurultulu).reshape(1, 1), cvX, cv::DFT_COMPLEX_OUTPUT);
    Harmonik C(N);
    for (size_t k = 0; k < N; ++k) C[k] = {cvX.at<cv::Vec2d>(0, k)[0], cvX.at<cv::Vec2d>(0, k)[1]};
    Harmonik geri = idft1D(Xg);
    double geriHata = 0;
    for (size_t n = 0; n < N; ++n) geriHata = std::max(geriHata, std::abs(geri[n].real() - gurultulu[n]));
    r.satir("Dogrulama (gurultulu vektor):");
    r.satir(fmt("  dft1D (tanim, O(N^2))  ile fft1D (radix-2): en buyuk fark %.2e   (%.2f ms'ye karsi %.3f ms)",
                enBuyukFark(Xg, F), msDft, msFft));
    r.satir(fmt("  dft1D ile cv::dft                         : en buyuk fark %.2e", enBuyukFark(Xg, C)));
    r.satir(fmt("  idft1D(dft1D(x)) ile x                    : en buyuk fark %.2e (geri donus kayipsiz)", geriHata));

    // ---------------- Harmonik vektörleri ----------------
    r.satir("");
    r.satir(fmt("Harmonik vektoru: %zu kompleks sayi. Gercek sinyalde X[N-k] = X[k]* (simetrik), bu yuzden", N));
    r.satir("k = 0..N/2 yeterli. Tek tarafli genlik A_k = 2|X_k| / N, frekans = k * fs / N = k Hz.");
    for (int d = 0; d < 2; ++d) {
        const Harmonik& X = d == 0 ? Xt : Xg;
        r.satir("");
        r.satir(d == 0 ? "Gurultusuz: 10 sin(2 pi 5 t)" : "Gurultulu: gurultuEkle(v, 0.3)");
        r.satir(fmt("  |X[5]| = %.2f (beklenen A*N/2 = %.0f), |X[251]| = %.2f (simetrik esi), X[0] = %.3f", std::abs(X[5]),
                    10.0 * N / 2, std::abs(X[251]), X[0].real()));
        auto tepe = enBuyukTepeler(X, fs, 4);
        std::string s = "  en buyuk 4 harmonik (Hz: genlik):";
        for (const auto& t : tepe) s += fmt("  %.0f: %.3f", t.frekansHz, t.genlik);
        r.satir(s);
        Sinyal A = genlikSpektrumu(X);
        double taban = 0;
        int say = 0;
        for (size_t k = 1; k < A.size(); ++k)
            if (k != 5) taban += A[k], ++say;
        r.satir(fmt("  5 Hz disindaki harmoniklerin ortalama genligi (gurultu tabani): %.4f", taban / say));
    }

    // CSV ve grafik
    {
        std::ofstream f(cikti + "/g4_harmonik_vektorleri.csv");
        f << "k,frekans_hz,temiz_re,temiz_im,temiz_genlik,gurultulu_re,gurultulu_im,gurultulu_genlik\n";
        Sinyal At = genlikSpektrumu(Xt), Ag = genlikSpektrumu(Xg);
        for (size_t k = 0; k <= N / 2; ++k)
            f << k << "," << k * fs / N << "," << Xt[k].real() << "," << Xt[k].imag() << "," << At[k] << ","
              << Xg[k].real() << "," << Xg[k].imag() << "," << Ag[k] << "\n";
    }
    cv::Mat g1 = cizgiGrafik({{temiz, {150, 150, 150}, "gurultusuz", 2}, {gurultulu, {0, 0, 210}, "gurultulu (oran 0.3)", 1}},
                             "Gorev 4 - girdi vektorleri", "zaman (s)", "genlik", 0, 1 / fs, {900, 260});
    cv::Mat g2 = cizgiGrafik({{genlikSpektrumu(Xt), {200, 80, 0}, "gurultusuz: 2|X_k|/N", 2}}, "Gurultusuz sinyalin harmonikleri",
                             "frekans (Hz)", "genlik", 0, fs / N, {900, 260}, true);
    cv::Mat g3 = cizgiGrafik({{genlikSpektrumu(Xg), {0, 0, 210}, "gurultulu: 2|X_k|/N", 2}}, "Gurultulu sinyalin harmonikleri",
                             "frekans (Hz)", "genlik", 0, fs / N, {900, 260}, true);
    cv::imwrite(cikti + "/g4_harmonikler.png", altAlta({g1, g2, g3}));

    r.satir("");
    r.satir("Yorum:");
    r.satir("- Gurultusuz sinyalde enerjinin tamami k = 5 (ve simetrik esi k = 251) harmoniginde: genlik tam 10,");
    r.satir("  diger harmonikler hesaplama hassasiyeti duzeyinde (~1e-14). Tek frekansli sinus tek cizgi verir.");
    r.satir("- Gurultulu sinyalde 5 Hz tepesi hala yaklasik 10 (gurultu sinyalin frekansini ve genligini");
    r.satir("  degistirmiyor), ama gurultu butun frekanslara yayiliyor: diger harmonikler sifir degil,");
    r.satir("  rastgele kucuk degerler (gurultu tabani). Duzgun dagilimli gurultunun spektrumu duzdur.");
    r.satir("- Tepe ile taban arasindaki fark buyuk oldugu icin, Gorev 6'daki gibi esikle kucuk harmonikleri");
    r.satir("  silerek sinyali gurultuden temizlemek mumkun.");
    r.satir("Ciktilar: g4_harmonikler.png, g4_harmonik_vektorleri.csv");
    r.kaydet(cikti + "/g4_rapor.txt");
    return 0;
}
