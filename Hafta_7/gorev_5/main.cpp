// Hafta 7 - Görev 5: İki gürültülü sinyalin DFT analizi ve toplamı
//
//   s1: frekans 50 Hz, genlik 12, gürültülü
//   s2: frekans 30 Hz, genlik 5,  gürültülü
// Önce s1 ve s2'nin DFT'leri ayrı ayrı hesaplanır, sonra toplam sinyal s1 + s2'nin
// DFT'si. Toplam sinyal ve harmonik vektörleri görselleştirilir. DFT doğrusal olduğu
// için DFT(s1 + s2) = DFT(s1) + DFT(s2) olmalıdır; bu da sayısal olarak kontrol edilir.
//
// Çalıştırma (Hafta_7 klasöründen): ./gorev_5/gorev_5 [cikti_klasoru]
// Çıktılar: sonuclar/g5_sinyaller.png, sonuclar/g5_harmonikler.png, sonuclar/g5_rapor.txt

#include "../ortak/fft_ortak.hpp"

using namespace fo;

int main(int argc, char** argv) {
    const std::string cikti = argVeya(argc, argv, 1, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;
    r.satir("Hafta 7 - Gorev 5: iki gurultulu sinyalin DFT analizi ve toplami");
    r.satir("============================================================");

    const size_t N = 256;
    const double fs = 256.0;   // 50 Hz < fs/2 = 128 Hz (Nyquist), cozunurluk 1 Hz
    Sinyal t1(N), t2(N);
    sinusDoldur(t1, 0.0, 12.0, 50.0, fs);
    sinusDoldur(t2, 0.0, 5.0, 30.0, fs);
    Sinyal s1 = gurultuEkle(t1, 0.2, 21), s2 = gurultuEkle(t2, 0.2, 22);   // farklı tohum: bağımsız gürültü
    Sinyal top(N);
    for (size_t i = 0; i < N; ++i) top[i] = s1[i] + s2[i];
    r.satir(fmt("N = %zu, ornekleme = %.0f Hz, Nyquist = %.0f Hz, cozunurluk = %.0f Hz", N, fs, fs / 2, fs / N));
    r.satir("s1 = gurultuEkle(12 sin(2 pi 50 t), 0.2), s2 = gurultuEkle(5 sin(2 pi 30 t), 0.2), toplam = s1 + s2");

    Harmonik X1 = dft1D(s1), X2 = dft1D(s2), Xt = dft1D(top);

    r.satir("");
    auto yaz = [&](const std::string& ad, const Harmonik& X) {
        auto t = enBuyukTepeler(X, fs, 3);
        std::string s = fmt("  %-8s en buyuk harmonikler (Hz: genlik):", ad.c_str());
        for (const auto& e : t) s += fmt("  %.0f: %.2f", e.frekansHz, e.genlik);
        r.satir(s);
    };
    yaz("s1", X1);
    yaz("s2", X2);
    yaz("toplam", Xt);

    Harmonik X12(N);
    for (size_t k = 0; k < N; ++k) X12[k] = X1[k] + X2[k];
    r.satir("");
    r.satir(fmt("Dogrusallik: max |DFT(s1 + s2) - (DFT(s1) + DFT(s2))| = %.2e", enBuyukFark(Xt, X12)));

    const double dt = 1 / fs;
    cv::imwrite(cikti + "/g5_sinyaller.png",
                altAlta({cizgiGrafik({{s1, {200, 80, 0}, "s1: 50 Hz, A = 12, gurultulu", 1}}, "s1", "zaman (s)", "genlik", 0, dt, {900, 220}),
                         cizgiGrafik({{s2, {0, 140, 0}, "s2: 30 Hz, A = 5, gurultulu", 1}}, "s2", "zaman (s)", "genlik", 0, dt, {900, 220}),
                         cizgiGrafik({{top, {0, 0, 200}, "s1 + s2", 1}}, "Toplam sinyal", "zaman (s)", "genlik", 0, dt, {900, 220})}));
    cv::imwrite(cikti + "/g5_harmonikler.png",
                altAlta({cizgiGrafik({{genlikSpektrumu(X1), {200, 80, 0}, "s1", 2}}, "DFT(s1): tek tarafli genlik", "frekans (Hz)", "genlik", 0, fs / N, {900, 220}, true),
                         cizgiGrafik({{genlikSpektrumu(X2), {0, 140, 0}, "s2", 2}}, "DFT(s2)", "frekans (Hz)", "genlik", 0, fs / N, {900, 220}, true),
                         cizgiGrafik({{genlikSpektrumu(Xt), {0, 0, 200}, "s1 + s2", 2}}, "DFT(s1 + s2): toplam sinyalin harmonik vektoru", "frekans (Hz)", "genlik", 0, fs / N, {900, 220}, true)}));

    r.satir("");
    r.satir("Yorum:");
    r.satir("- s1'in spektrumunda tek tepe 50 Hz'te (~12), s2'ninkinde 30 Hz'te (~5). Gurultu iki spektrumda da");
    r.satir("  butun frekanslara yayilmis kucuk degerler olarak gorunuyor.");
    r.satir("- Zaman uzayinda toplam sinyalden iki sinusu ayirt etmek zor; frekans uzayinda ise 30 ve 50 Hz'te");
    r.satir("  iki ayri tepe olarak, kendi genlikleriyle aciklca gorunuyorlar.");
    r.satir("- DFT dogrusal oldugu icin toplamin DFT'si, DFT'lerin toplamina esit (fark hesaplama hassasiyetinde).");
    r.satir("  Toplamin gurultu tabani iki gurultunun toplamidir.");
    r.satir("Ciktilar: g5_sinyaller.png, g5_harmonikler.png");
    r.kaydet(cikti + "/g5_rapor.txt");
    return 0;
}
